import re
import time
from datetime import datetime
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


def parse_date_range(value: str):
    """Разбирает диапазон вида '20.12.26-24.01.27' в start/end."""
    if not value:
        return None, None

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
    pagination_selector = gallery_config.get(
        "pagination_selector", "link[rel='next']"
    )

    print(f"\nНачинаем парсинг: {name} ({start_url})")

    current_url = start_url
    visited = set()
    total_saved = 0

    for page_number in range(1, max_pages + 1):
        if not current_url or current_url in visited:
            break
        visited.add(current_url)

        try:
            response = requests.get(current_url, headers=HEADERS, timeout=20)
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
        cards = soup.select(card_selector) if card_selector else []

        if not cards:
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
                link_tag = card if card.name == "a" else card.find("a", href=True)
                if not link_tag or not link_tag.get("href"):
                    link = page_base
                else:
                    link = urljoin(page_base, link_tag["href"])

                # Фильтр для Gallery S: оставляем только выставки
                if name == "gallery_7":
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

                # Даты и описание берём из карточки, если заданы селекторы
                date_text = ""
                start_date, end_date = None, None
                if date_selector:
                    date_text = _node_text(card.select_one(date_selector))
                    start_date, end_date = parse_date_range(date_text)

                description = None
                raw_parts = [title]
                if description_selector:
                    description_text = _node_text(
                        card.select_one(description_selector)
                    )
                    if description_text:
                        description = description_text
                        raw_parts.append(description_text)
                if date_text:
                    raw_parts.append(date_text)

                if is_url_exists(link):
                    continue

                # Сохраняем в базу
                insert_event(
                    {
                        "source": name,
                        "source_id": link,
                        "title": title[:500],
                        "description": description,
                        "start_date": start_date,
                        "end_date": end_date,
                        "city": city,
                        "address": None,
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
