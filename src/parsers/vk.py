import os
import re
import time
import requests
from datetime import datetime
from dotenv import load_dotenv
from src.database.db import insert_event

load_dotenv()

VK_TOKEN = os.getenv("VK_ACCESS_TOKEN")
VK_API_VERSION = "5.199"
API_URL = "https://api.vk.com/method/wall.get"

# Публичные сообщества галерей и музеев (domain — часть ссылки после vk.com/)
GROUPS = [
    "erarta",              # Эрарта
    "garagemca",           # Гараж
    "moscowmuseum",        # Московский музей современного искусства
    "winzavod",            # Винзавод
    "mythgallery",         # MYTH Gallery
    "trianglegallery",     # Triangle Gallery
    "annanova_gallery",    # Anna Nova (в VK)
    "kuryokhin_center",    # Центр Курёхина
    "marina_gallery",      # Марина Гисич (если есть)
]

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

def parse_group(domain: str, count: int = 50):
    """Забирает посты со стены сообщества."""
    params = {
        "access_token": VK_TOKEN,
        "v": VK_API_VERSION,
        "domain": domain,
        "count": count,
        "filter": "all",
    }
    try:
        resp = requests.get(API_URL, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[ERROR] {domain}: {e}")
        return

    if "error" in data:
        print(f"[API ERROR] {domain}: {data['error'].get('error_msg')}")
        return

    items = data.get("response", {}).get("items", [])
    saved = 0

    for post in items:
        text = post.get("text", "").strip()
        if not text:
            continue  # пропускаем посты без текста

        title = text.split("\n", 1)[0][:500]
        post_id = post["id"]
        owner_id = post["owner_id"]
        image_url = None

        if 'attachments' in post:
            for att in post['attachments']:
                if att['type'] == 'photo':
                    # Берем картинку с максимальным разрешением
                    sizes = att['photo']['sizes']
                    max_size = max(sizes, key=lambda x: x['width'] * x['height'])
                    image_url = max_size['url']
                    break

        insert_event({
            "source": "vk",
            "source_id": f"{domain}:{post_id}",
            "title": title,
            "description": None,
            "start_date": extract_date(text),
            "end_date": None,
            "city": None,
            "address": None,
            "url": f"https://vk.com/{domain}?w=wall{owner_id}_{post_id}",
            "raw_text": text,
            "image_url": image_url,
        })
        saved += 1

    print(f"{domain}: сохранено {saved} постов из {len(items)}")

if __name__ == "__main__":
    if not VK_TOKEN:
        print("VK_ACCESS_TOKEN не задан в .env")
    else:
        for group in GROUPS:
            parse_group(group, count=50)
            time.sleep(0.5)  # пауза между запросами