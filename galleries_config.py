# galleries_config.py

GALLERIES = [
    {
        "name": "annanova",
        "display_name": "Anna Nova",
        "base_url": "https://www.annanova-gallery.ru",
        "exhibitions_path": "/exhibitions/",
        "city": "Санкт-Петербург",
        # Если структура сайта отличается, мы можем указать конкретные CSS-селекторы
        "card_selector": "div.t-card",
        "title_selector": "h2, h3, .t-card__title"
    },
    {
        "name": "triumph",
        "display_name": "Triumph Gallery",
        "base_url": "https://triumph.gallery",
        "exhibitions_path": "/exhibitions/",
        "city": "Москва",
        # Примерные селекторы (нужно будет уточнить при отладке)
        "card_selector": "a[href*='/exhibitions/']",
        "title_selector": None
    },
    {
        "name": "shemyakin",
        "display_name": "Фонд Шемякина",
        "base_url": "https://mihfond.ru",
        "exhibitions_path": "/",
        "city": "Санкт-Петербург",
        "card_selector": "h3.sow-carousel-item-title",  # Ищем заголовки карусели
        "title_selector": None
    },
]

# Названия сайтов-источников для показа в выдаче (source -> название)
SOURCE_NAMES = {g["name"]: g["display_name"] for g in GALLERIES}
SOURCE_NAMES["didigallery"] = "DiDi Gallery"

# Названия VK-сообществ (domain из source_id -> название галереи).
# Для неизвестных доменов serving покажет сам domain.
VK_GROUP_NAMES = {
    "erarta": "Эрарта",
    "garagemca": "Музей «Гараж»",
    "mmoma_art": "ММОМА",
    "winzavod.artcenter": "Винзавод",
    "mythgallery": "MYTH Gallery",
    "trianglegallery": "Треугольник",
    "annanovagallery": "Anna Nova",
    "kuryokhincenter": "Центр Курёхина",
    "gisichgallery": "Marina Gisich Gallery",
    "cpx.art.gallery": "Галерея Союза русских художников",
    "gallery_573": "Галерея «573»",
    "didi_art_gallery": "DiDi Gallery",
    "rosphoto.museum": "РОСФОТО",
    "saray_gallery": "Галерея «Сарай»",
    "boreyartcentr": "Галерея Борей",
    "arts_square_gallery": "Arts Square Gallery",
    "art_exhibitions_spb": "Художественные выставки Петербурга",
    "spb_avangard": "Музей петербургского авангарда",
    "kolhui_svinoe": "Свиное рыло",
    "kgallery_saintp": "KGallery",
    "spb_academy_fine_arts": "Академия художеств СПб",
    "molbertgallery2010": "Molbert Gallery",
    "colorslifegallery": "Галерея «Краски жизни»",
    "nonmuseum": "Музей нонконформистского искусства",
    "artgalleryspb": "Галерея на Ломоносова 1",
    "artmuzaspb": "АРТМУЗА",
    "artgallery1445": "Галерея «14/45»",
    "club_artlife": "Галерея «Арт-Лига»",
    "art_mansarda_hud": "Мансарда художника",
    "acinspb": "Арт-Центр «Брусницын»",
    "chemiakin_centre": "Центр Михаила Шемякина",
}

