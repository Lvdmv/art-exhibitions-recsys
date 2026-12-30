import re
import time
from datetime import date, datetime
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from sqlalchemy import text

from galleries_config import GALLERIES
from src.database.db import insert_event, engine

# Заголовки, чтобы нас не блокировали как бота
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

_DATE_TOKEN_RE = re.compile(
    r"(?<!\d)(?:\d{1,2}\.\d{1,2}\.\d{2,4}|\d{4}-\d{2}-\d{2})(?!\d)"
)
_RU_MONTH_PATTERN = (
    r"января|январь|февраля|февраль|марта|март|апреля|апрель|"
    r"мая|май|июня|июнь|июля|июль|августа|август|"
    r"сентября|сентябрь|октября|октябрь|ноября|ноябрь|"
    r"декабря|декабрь"
)
_RU_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s+("
    + _RU_MONTH_PATTERN
    + r")(?:\s+(\d{4}))?"
)
_RU_SAME_MONTH_RANGE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*[-–—]\s*(\d{1,2})\s+("
    + _RU_MONTH_PATTERN
    + r")(?:\s+(\d{4}))?"
)
_RU_CROSS_MONTH_RANGE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s+("
    + _RU_MONTH_PATTERN
    + r")\s*[-–—]\s*(\d{1,2})\s+("
    + _RU_MONTH_PATTERN
    + r")(?:\s+(\d{4}))?"
)
_RU_MONTHS = {
    "января": 1,
    "январь": 1,
    "февраля": 2,
    "февраль": 2,
    "марта": 3,
    "март": 3,
    "апреля": 4,
    "апрель": 4,
    "мая": 5,
    "май": 5,
    "июня": 6,
    "июнь": 6,
    "июля": 7,
    "июль": 7,
    "августа": 8,
    "август": 8,
    "сентября": 9,
    "сентябрь": 9,
    "октября": 10,
    "октябрь": 10,
    "ноября": 11,
    "ноябрь": 11,
    "декабря": 12,
    "декабрь": 12,
}


def is_url_exists(url: str) -> bool:
    """Проверяет, есть ли уже такая ссылка в базе."""
    with engine.begin() as conn:
        result = conn.execute(
            text("SELECT 1 FROM events WHERE source_id = :url LIMIT 1"),
            {"url": url},
        ).scalar()
    return result is not None


def _node_text(node) -> str:
    if node is None:
        return ""
    return " ".join(node.get_text(" ", strip=True).split())


def _parse_date_token(token: str):
    if token.count("-") == 2:
        fmt = "%Y-%m-%d"
    else:
        last_part = token.rsplit(".", 1)[-1]
        fmt = "%d.%m.%y" if len(last_part) == 2 else "%d.%m.%Y"
    try:
        return datetime.strptime(token, fmt)
    except ValueError:
        return None


def _parse_ru_date_tokens(value: str):
    tokens = []
    for match in _RU_DATE_RE.finditer(value.lower()):
        day = int(match.group(1))
        month = _RU_MONTHS[match.group(2)]
        year = int(match.group(3)) if match.group(3) else None
        tokens.append((day, month, year))
    return tokens


def _safe_date(year, month, day):
    try:
        return datetime(year, month, day)
    except ValueError:
        return None


def _resolve_ru_date_range(tokens, infer_missing_years, previous_start):
    day1, month1, year1 = tokens[0]
    day2, month2, year2 = tokens[1] if len(tokens) > 1 else (None, None, None)

    if year1 is not None:
        start_year = year1
    elif year2 is not None:
        start_year = year2
        if (month1, day1) > (month2, day2):
            start_year -= 1
    elif infer_missing_years:
        if previous_start is not None:
            start_year = previous_start.year
            if (month1, day1) > (
                previous_start.month,
                previous_start.day,
            ):
                start_year -= 1
        else:
            start_year = datetime.now().year
    else:
        return None, None

    start = _safe_date(start_year, month1, day1)
    if start is None:
        return None, None
    if day2 is None:
        return start, None

    if year2 is not None:
        end_year = year2
    else:
        end_year = start_year
        if (month2, day2) < (month1, day1):
            end_year += 1

    end = _safe_date(end_year, month2, day2)
    if end is None or end < start:
        return start, None
    return start, end


def parse_date_range(
    value: str,
    infer_missing_years: bool = False,
    previous_start=None,
):
    """Разбирает диапазон вида '20.12.26-24.01.27' в start/end."""
    if not value:
        return None, None

    lower_value = value.lower()
    same_month = _RU_SAME_MONTH_RANGE_RE.search(lower_value)
    if same_month:
        day1 = int(same_month.group(1))
        day2 = int(same_month.group(2))
        month = _RU_MONTHS[same_month.group(3)]
        year = int(same_month.group(4)) if same_month.group(4) else None
        return _resolve_ru_date_range(
            [(day1, month, year), (day2, month, year)],
            infer_missing_years,
            previous_start,
        )

    cross_month = _RU_CROSS_MONTH_RANGE_RE.search(lower_value)
    if cross_month:
        day1 = int(cross_month.group(1))
        month1 = _RU_MONTHS[cross_month.group(2)]
        day2 = int(cross_month.group(3))
        month2 = _RU_MONTHS[cross_month.group(4)]
        year = int(cross_month.group(5)) if cross_month.group(5) else None
        return _resolve_ru_date_range(
            [(day1, month1, year), (day2, month2, year)],
            infer_missing_years,
            previous_start,
        )

    ru_tokens = _parse_ru_date_tokens(value)
    if ru_tokens:
        return _resolve_ru_date_range(
            ru_tokens,
            infer_missing_years,
            previous_start,
        )

    tokens = _DATE_TOKEN_RE.findall(value)
    if not tokens:
        return None, None

    start = _parse_date_token(tokens[0])
    end = _parse_date_token(tokens[1]) if len(tokens) > 1 else None
    if start and end and end < start:
        end = None
    return start, end


def parse_gallery(gallery_config):
    name = gallery_config["name"]
    base_url = gallery_config["base_url"].rstrip("/") + "/"
    start_url = urljoin(
        base_url,
        gallery_config.get("exhibitions_path", "/").lstrip("/") or "/",
    )
    city = gallery_config.get("city")
    max_pages = max(1, int(gallery_config.get("max_pages", 1)))
    card_selector = gallery_config.get("card_selector")
    title_selector = gallery_config.get("title_selector")
    date_selector = gallery_config.get("date_selector")
    description_selector = gallery_config.get("description_selector")
    image_selector = gallery_config.get("image_selector", "img")
    image_previous_selector = gallery_config.get("image_previous_selector")
    image_previous_attr = gallery_config.get(
        "image_previous_attr", "data-content-cover-bg"
    )
    image_next_selector = gallery_config.get("image_next_selector")
    image_next_attr = gallery_config.get("image_next_attr", "data-original")
    source_id_attr = gallery_config.get("source_id_attr")
    single_event = bool(gallery_config.get("single_event"))
    verify_ssl = gallery_config.get("verify_ssl", True)
    follow_detail = bool(gallery_config.get("follow_detail"))
    detail_date_selector = gallery_config.get("detail_date_selector")
    detail_description_selector = gallery_config.get(
        "detail_description_selector"
    )
    detail_image_selector = gallery_config.get("detail_image_selector")
    skip_past = bool(gallery_config.get("skip_past"))
    stop_on_past = bool(gallery_config.get("stop_on_past"))
    infer_missing_years = bool(gallery_config.get("infer_missing_years"))
    address = gallery_config.get("address")
    only_exhibitions = bool(gallery_config.get("only_exhibitions"))
    pagination_selector = gallery_config.get(
        "pagination_selector", "link[rel='next']"
    )

    print(f"\nНачинаем парсинг: {name} ({start_url})")

    current_url = start_url
    visited = set()
    total_saved = 0
    last_start_date = None
    today_start = datetime.combine(date.today(), datetime.min.time())

    for page_number in range(1, max_pages + 1):
        if not current_url or current_url in visited:
            break
        visited.add(current_url)

        try:
            response = requests.get(
                current_url,
                headers=HEADERS,
                timeout=20,
                verify=verify_ssl,
            )
            response.raise_for_status()
        except Exception as e:
            print(f"Ошибка запроса к {name} ({current_url}): {e}")
            break

        soup = BeautifulSoup(response.text, "html.parser")
        base_tag = soup.find("base", href=True)
        page_base = (
            urljoin(current_url, base_tag["href"])
            if base_tag and base_tag.get("href")
            else current_url
        )

        # Ищем карточки по селектору из конфига
        if single_event:
            single_card = soup.select_one(card_selector) if card_selector else soup.body
            cards = [single_card] if single_card is not None else []
        else:
            cards = soup.select(card_selector) if card_selector else []

        if not cards and not single_event:
            print(
                f"Не найдено карточек по селектору '{card_selector}'. "
                "Пробуем найти ссылки..."
            )
            cards = soup.find_all("a", href=True)
            cards = [
                c
                for c in cards
                if "/exhibitions/" in c["href"] or "/event/" in c["href"]
            ]

        print(
            f"{name}: страница {page_number}, найдено {len(cards)} карточек."
        )

        for card in cards:
            try:
                # Если селектор заголовка не задан, берем текст самой ссылки/карточки
                if title_selector is None:
                    title = _node_text(card)
                else:
                    title_tag = card.select_one(title_selector)
                    if not title_tag:
                        continue
                    title = _node_text(title_tag)

                # Защита от пустых или слишком коротких заголовков
                if not title or len(title) < 5:
                    continue

                # Ищем ссылку
                if single_event:
                    link = current_url
                    source_id = current_url
                elif source_id_attr:
                    card_anchor = card.get(source_id_attr)
                    page_url = current_url.split("#", 1)[0]
                    link = (
                        f"{page_url}#{card_anchor}" if card_anchor else page_url
                    )
                    source_id = link
                else:
                    link_tag = card if card.name == "a" else card.find(
                        "a", href=True
                    )
                    if not link_tag or not link_tag.get("href"):
                        link = page_base
                    else:
                        link = urljoin(page_base, link_tag["href"])
                    source_id = link

                if is_url_exists(source_id):
                    continue

                # Фильтр only_exhibitions: оставляем только выставки
                if only_exhibitions:
                    if not (
                        "выставк" in title.lower() or title.startswith("«")
                    ):
                        continue

                # Ищем картинку внутри карточки
                image_url = None
                img_tag = (
                    card.select_one(image_selector)
                    if image_selector
                    else card.find("img")
                )
                if img_tag:
                    for attr in ("data-src", "data-original", "src"):
                        val = img_tag.get(attr)
                        if val and not val.startswith("data:image"):
                            image_url = urljoin(page_base, val)
                            break

                if not image_url and image_previous_selector:
                    prev_sibling = card.find_previous_sibling()
                    if prev_sibling is not None:
                        prev_img = prev_sibling.select_one(
                            image_previous_selector
                        )
                        if prev_img:
                            val = prev_img.get(image_previous_attr)
                            if val:
                                image_url = urljoin(page_base, val)

                if not image_url and image_next_selector:
                    for next_sibling in card.find_next_siblings(limit=5):
                        next_img = next_sibling.select_one(
                            image_next_selector
                        )
                        if next_img:
                            val = next_img.get(image_next_attr)
                            if val:
                                image_url = urljoin(page_base, val)
                                break

                # Даты и описание берём из карточки, если заданы селекторы
                date_text = ""
                start_date, end_date = None, None
                if date_selector:
                    date_text = _node_text(card.select_one(date_selector))
                    start_date, end_date = parse_date_range(
                        date_text,
                        infer_missing_years=infer_missing_years,
                        previous_start=last_start_date,
                    )
                    if start_date is not None:
                        last_start_date = start_date

                description = None
                if description_selector:
                    description_text = _node_text(
                        card.select_one(description_selector)
                    )
                    if description_text:
                        description = description_text

                if follow_detail and link:
                    time.sleep(0.3)
                    try:
                        detail_response = requests.get(
                            link,
                            headers=HEADERS,
                            timeout=20,
                            verify=verify_ssl,
                        )
                        detail_response.raise_for_status()
                        detail_soup = BeautifulSoup(
                            detail_response.text, "html.parser"
                        )
                    except Exception as e:
                        print(
                            f"Ошибка детальной страницы {name} ({link}): {e}"
                        )
                        continue

                    if detail_date_selector:
                        detail_date_text = _node_text(
                            detail_soup.select_one(detail_date_selector)
                        )
                        if detail_date_text:
                            date_text = detail_date_text
                            start_date, end_date = parse_date_range(
                                date_text,
                                infer_missing_years=infer_missing_years,
                                previous_start=last_start_date,
                            )
                            if start_date is not None:
                                last_start_date = start_date

                    if detail_image_selector:
                        detail_img = detail_soup.select_one(
                            detail_image_selector
                        )
                        if detail_img:
                            for attr in ("src", "data-src", "data-original"):
                                val = detail_img.get(attr)
                                if val and not val.startswith("data:image"):
                                    image_url = urljoin(link, val)
                                    break

                    if detail_description_selector:
                        detail_description = _node_text(
                            detail_soup.select_one(
                                detail_description_selector
                            )
                        )
                        if detail_description:
                            description = detail_description

                if skip_past:
                    actual_until = end_date or start_date
                    if actual_until is None:
                        continue
                    if actual_until < today_start:
                        if stop_on_past:
                            break
                        continue

                raw_parts = [title]
                if description:
                    raw_parts.append(description)
                if date_text:
                    raw_parts.append(date_text)

                # Сохраняем в базу
                insert_event(
                    {
                        "source": name,
                        "source_id": source_id,
                        "title": title[:500],
                        "description": description,
                        "start_date": start_date,
                        "end_date": end_date,
                        "city": city,
                        "address": address,
                        "url": link,
                        "raw_text": "\n".join(raw_parts),
                        "image_url": image_url,
                    }
                )
                total_saved += 1
            except Exception:
                # Если одна карточка сломалась, идем дальше
                continue

        next_tag = soup.select_one(pagination_selector) if pagination_selector else None
        next_url = (
            urljoin(current_url, next_tag["href"])
            if next_tag and next_tag.get("href")
            else None
        )
        if not next_url or next_url in visited:
            break
        current_url = next_url
        time.sleep(0.5)

    print(f"{name}: сохранено {total_saved} выставок.")
    return total_saved


def parse_all():
    total = 0
    for gallery in GALLERIES:
        count = parse_gallery(gallery)
        total += count
        time.sleep(1)  # Пауза, чтобы не забанили

    print(f"\nВсего сохранено: {total} выставок со всех галерей.")


if __name__ == "__main__":
    parse_all()
