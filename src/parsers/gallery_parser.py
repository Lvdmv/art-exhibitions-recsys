import requests
from bs4 import BeautifulSoup
from src.database.db import insert_event


def parse_gallery_template():
    # URL страницы с выставками (нужно проверить актуальный путь)
    base_url = "https://gallery-9.example"
    url = f"{base_url}/exhibitions/"

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    try:
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
    except Exception as e:
        print(f"Ошибка запроса: {e}")
        return

    soup = BeautifulSoup(response.text, 'html.parser')

    # Ищем все карточки выставок.
    # Внимание: классы могут отличаться! Нужно проверить через "Inspect Element" в браузере.
    # Здесь я предполагаю, что карточки имеют класс 'exhibition-card' или 't-card'
    cards = soup.find_all('div', class_='t-card')

    if not cards:
        # Если не нашли по классу, пробуем найти все ссылки на выставки
        cards = soup.find_all('a', href=True)
        cards = [c for c in cards if '/exhibitions/' in c['href']]

    print(f"Найдено {len(cards)} карточек на странице.")

    count = 0
    for card in cards:
        try:
            # Ищем заголовок (обычно это h2, h3 или div с классом title)
            title_tag = card.find(['h2', 'h3', 'div'], class_=['title', 't-card__title', 'name'])

            # Если не нашли заголовок внутри карточки, возможно, карточка сама является ссылкой
            if not title_tag and card.name == 'a':
                title = card.get_text(strip=True)
                link = card['href']
            elif title_tag:
                title = title_tag.get_text(strip=True)
                # Ищем ссылку внутри карточки
                link_tag = card.find('a', href=True)
                link = link_tag['href'] if link_tag else url
            else:
                continue  # Пропускаем, если не поняли структуру

            if not title:
                continue

            # Делаем ссылку абсолютной
            if link.startswith('/'):
                link = base_url + link

            # Сохраняем в базу
            insert_event({
                "source": "gallery_1",
                "source_id": link,  # Используем ссылку как уникальный ID
                "title": title[:500],
                "description": None,
                "start_date": None,
                "end_date": None,
                "city": "Санкт-Петербург",  # Предполагаем, что галерея в СПб
                "address": None,
                "url": link,
                "raw_text": title,  # Пока сохраняем только заголовок, для эмбеддингов этого хватит
            })
            count += 1
        except Exception as e:
            # Если одна карточка сломалась, идем дальше
            continue

    print(f"Сохранено {count} выставок из Gallery 2.")


if __name__ == "__main__":
    parse_gallery_template()