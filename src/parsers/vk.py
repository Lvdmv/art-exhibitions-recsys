import os
import re
import time
import requests
from datetime import datetime
from dotenv import load_dotenv
from sqlalchemy import text
from src.database.db import insert_event, engine
from src.utils import validate_dates
from galleries_config import VK_GROUPS, vk_group_city

load_dotenv()

VK_TOKEN = os.getenv("VK_ACCESS_TOKEN")
VK_API_VERSION = "5.199"
API_URL = "https://api.vk.com/method/wall.get"

# Домены берём из единого списка VK_GROUPS в galleries_config.py
GROUPS = [group["domain"] for group in VK_GROUPS]

DATE_RE = re.compile(r"(\d{2})[.\-/](\d{2})[.\-/](\d{4})")

def extract_date(text: str):
    m = DATE_RE.search(text)
    if not m:
        return None
    d, mo, y = m.groups()
    try:
        return datetime(int(y), int(mo), int(d))
    except ValueError:
        return None

def get_latest_post_date(domain: str):
    """Возвращает дату самого свежего поста для данного сообщества."""
    with engine.begin() as conn:
        result = conn.execute(text("""
            SELECT MAX(published_at) 
            FROM events 
            WHERE source = 'vk' AND source_id LIKE :pattern
        """), {"pattern": f"{domain}:%"}).scalar()
    return result



def parse_group(domain: str, count_per_page: int = 50, max_pages: int = 5):
    """Забирает посты со стены сообщества с пагинацией (историей)."""
    latest_date = get_latest_post_date(domain)
    mapped_city = vk_group_city(domain)
    # Для логирования расхождений при перезаписи city по маппингу VK-группы.
    with engine.connect() as conn:
        existing_cities = {
            str(source_id): city
            for source_id, city in conn.execute(
                text("""
                    SELECT source_id, city
                    FROM events
                    WHERE source = 'vk' AND source_id LIKE :pattern
                """),
                {"pattern": f"{domain}:%"},
            )
        }
    total_saved = 0
    reached_old_posts = False  # Флаг, что дошли до старых постов

    for page in range(max_pages):
        # Если на предыдущей странице уже дошли до старых постов — выходим
        if reached_old_posts:
            break

        offset = page * count_per_page

        params = {
            "access_token": VK_TOKEN,
            "v": VK_API_VERSION,
            "domain": domain,
            "count": count_per_page,
            "offset": offset,
            "filter": "all",
        }

        try:
            resp = requests.get(API_URL, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"[ERROR] {domain} (offset={offset}): {e}")
            break

        if "error" in data:
            print(f"[API ERROR] {domain}: {data['error'].get('error_msg')}")
            break

        items = data.get("response", {}).get("items", [])
        if not items:
            print(f"{domain}: достигнут конец истории (offset={offset})")
            break

        saved_on_page = 0
        for post in items:
            # Получаем дату поста (unix timestamp)
            post_date = datetime.fromtimestamp(post['date'])

            # Если пост старше последнего сохраненного — останавливаемся
            if latest_date and post_date < latest_date:
                print(f"{domain}: дошли до старых постов (останавливаемся)")
                reached_old_posts = True
                break  # Выходим из цикла по постам

            post_text = post.get("text", "").strip()
            if not post_text:
                continue  # пропускаем посты без текста

            title = post_text.split("\n", 1)[0][:500]
            post_id = post["id"]
            owner_id = post["owner_id"]
            image_url = None

            if 'attachments' in post:
                for att in post['attachments']:
                    if att['type'] == 'photo':
                        sizes = att['photo']['sizes']
                        max_size = max(sizes, key=lambda x: x['width'] * x['height'])
                        image_url = max_size['url']
                        break

            # Дата начала не может быть раньше даты публикации поста
            start_date, end_date = validate_dates(
                extract_date(post_text), None, post_date
            )

            source_id = f"{domain}:{post_id}"
            if mapped_city:
                old_city = str(existing_cities.get(source_id) or "").strip()
                if old_city and old_city != mapped_city:
                    print(
                        f"[city] vk/{source_id}: {old_city!r} -> "
                        f"{mapped_city!r} (маппинг VK-группы приоритетнее)"
                    )

            insert_event({
                "source": "vk",
                "source_id": source_id,
                "title": title,
                "description": None,
                "start_date": start_date,
                "end_date": end_date,
                "city": mapped_city,
                "address": None,
                "url": f"https://vk.com/{domain}?w=wall{owner_id}_{post_id}",
                "raw_text": post_text,
                "image_url": image_url,
                "published_at": post_date,
            })
            saved_on_page += 1

        total_saved += saved_on_page
        print(f"{domain} (offset={offset}): сохранено {saved_on_page} постов")

        time.sleep(0.5)  # пауза между страницами

    print(f"✅ {domain}: всего сохранено {total_saved} постов за {page+1} страниц(ы)")


if __name__ == "__main__":
    if not VK_TOKEN:
        print("VK_ACCESS_TOKEN не задан в .env")
    else:
        for group in GROUPS:
            parse_group(group, count_per_page=50, max_pages=5)
            time.sleep(0.5)