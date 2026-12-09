import requests
import time
from bs4 import BeautifulSoup
from src.database.db import insert_event, engine
from galleries_config import GALLERIES
from sqlalchemy import text

# Заголовки, чтобы нас не блокировали как бота
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def is_url_exists(url: str) -> bool:
    """Проверяет, есть ли уже такая ссылка в базе."""
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT 1 FROM events WHERE source_id = :url LIMIT 1"),
            {"url": url}
        ).scalar()
    return result is not None


def parse_gallery(gallery_config):
    name = gallery_config["name"]
    url = gallery_config["base_url"] + gallery_config["exhibitions_path"]
    city = gallery_config.get("city")

    print(f"\nНачинаем парсинг: {name} ({url})")

    try:
        response = requests.get(url, headers=HEADERS, timeout=20)
        response.raise_for_status()
    except Exception as e:
        print(f"Ошибка запроса к {name}: {e}")
        return 0

    soup = BeautifulSoup(response.text, 'html.parser')

    # Ищем карточки по селектору из конфига
    cards = soup.select(gallery_config["card_selector"])

    if not cards:
        print(f"Не найдено карточек по селектору '{gallery_config['card_selector']}'. Пробуем найти ссылки...")
        cards = soup.find_all('a', href=True)
        cards = [c for c in cards if '/exhibitions/' in c['href'] or '/event/' in c['href']]

    print(f"Найдено {len(cards)} карточек на странице.")

    count = 0
    for card in cards:
        try:
            # Если селектор заголовка не задан, берем текст самой ссылки/карточки
            if gallery_config.get("title_selector") is None:
                title = card.get_text(strip=True)
            else:
                title_tag = card.select_one(gallery_config["title_selector"])
                if not title_tag:
                    continue
                title = title_tag.get_text(strip=True)

            # Защита от пустых или слишком коротких заголовков
            if not title or len(title) < 5:
                continue

            # Ищем ссылку
            link_tag = card if card.name == 'a' else card.find('a', href=True)
            if not link_tag:
                link = url
            else:
                link = link_tag['href']

            # # Фильтр для Gallery C (отсеиваем навигацию и подвал)
            # if name == "kuryokhin":
            #     bad_keywords = [
            #         "ГЛАВНАЯ", "АНОНС", "ВЫСТАВКИ", "ФЕСТИВАЛИ", "СПЕКТАКЛИ",
            #         "ПУБЛИЧНАЯ", "КИНОПОКАЗЫ", "УЧАСТНИКАМ", "О ЦЕНТРЕ",
            #         "О СЕРГЕЕ", "О МУЗЕЕ", "ЦИФРОВОЙ", "ВАКАНСИИ", "ДОКУМЕНТЫ",
            #         "ИНТЕРЬЕРЫ", "ПРЕДЛОЖЕНИЕ", "АРЕНДА", "ПРОГРАММА ЛОЯЛЬНОСТИ",
            #         "ДОСТУПНАЯ СРЕДА", "КОНФИДЕНЦИАЛЬНОСТИ", "КОРРУПЦИИ",
            #         "ПРАВИЛА", "БЕЗОПАСНОСТЬ"
            #     ]
            #
            #     title_upper = title.upper()
            #     is_bad = False
            #     for word in bad_keywords:
            #         if word in title_upper:
            #             is_bad = True
            #             break
            #
            #     if is_bad or len(title) < 10:
            #         continue
            # Фильтр для Gallery S: оставляем только выставки
            if name == "gallery_7":
                # Оставляем только заголовки, где есть слово "выставка" или они начинаются с кавычек
                if not title or not ("выставк" in title.lower() or title.startswith("«")):
                    continue
            # Ищем картинку внутри карточки
            image_url = None
            img_tag = card.find('img')
            if img_tag:
                # Проверяем атрибуты в порядке приоритета
                for attr in ['data-src', 'data-original', 'src']:
                    val = img_tag.get(attr)
                    if val and not val.startswith('data:image'):
                        image_url = val
                        break
                # Делаем ссылку абсолютной, если нужно
                if image_url and image_url.startswith('/'):
                    image_url = gallery_config["base_url"] + image_url


            # Делаем ссылку абсолютной
            if link.startswith('/'):
                link = gallery_config["base_url"] + link

            if is_url_exists(link):
                continue

            # Сохраняем в базу
            insert_event({
                "source": name,
                "source_id": link,
                "title": title[:500],
                "description": None,
                "start_date": None,
                "end_date": None,
                "city": city,
                "address": None,
                "url": link,
                "raw_text": title,
                "image_url": image_url,
            })
            count += 1
        except Exception as e:
            # Если одна карточка сломалась, идем дальше
            continue

    print(f"{name}: сохранено {count} выставок.")
    return count

def parse_all():
    total = 0
    for gallery in GALLERIES:
        count = parse_gallery(gallery)
        total += count
        time.sleep(1)  # Пауза, чтобы не забанили

    print(f"\nВсего сохранено: {total} выставок со всех галерей.")

if __name__ == "__main__":
    parse_all()