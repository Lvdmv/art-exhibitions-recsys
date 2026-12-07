# galleries_config.py

GALLERIES = [
    {
        "name": "annanova",
        "base_url": "https://www.annanova-gallery.ru",
        "exhibitions_path": "/exhibitions/",
        "city": "Санкт-Петербург",
        # Если структура сайта отличается, мы можем указать конкретные CSS-селекторы
        "card_selector": "div.t-card",
        "title_selector": "h2, h3, .t-card__title"
    },
    {
        "name": "triumph",
        "base_url": "https://triumph.gallery",
        "exhibitions_path": "/exhibitions/",
        "city": "Москва",
        # Примерные селекторы (нужно будет уточнить при отладке)
        "card_selector": "a[href*='/exhibitions/']",
        "title_selector": None
    },
    {
        "name": "shemyakin",
        "base_url": "https://mihfond.ru",
        "exhibitions_path": "/",
        "city": "Санкт-Петербург",
        "card_selector": "h3.sow-carousel-item-title",  # Ищем заголовки карусели
        "title_selector": None
    },
]

