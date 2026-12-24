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
    {
        "name": "sobo",
        "display_name": "Sobo Gallery",
        "base_url": "https://sobo.gallery",
        "exhibitions_path": "/vyistavki/",
        "city": "Санкт-Петербург",
        "card_selector": ".cards__list a.cards__item",
        "title_selector": ".cards__item-title",
        "date_selector": ".cards__item-date",
        "description_selector": ".cards__item-introtext",
        "max_pages": 10,
    },
    {
        "name": "matissclub",
        "display_name": "Матисс Клуб",
        "base_url": "https://matissclub.ru",
        "exhibitions_path": "/news",
        "city": "Санкт-Петербург",
        "address": "Никольская пл., 6",
        "card_selector": "#allrecords > .t-rec[data-record-type='33']",
        "title_selector": ".t017__title",
        "date_selector": ".t017__uptitle",
        "description_selector": ".t017__descr",
        "source_id_attr": "id",
        "image_previous_selector": "[data-content-cover-bg]",
        "image_previous_attr": "data-content-cover-bg",
        "infer_missing_years": True,
        "max_pages": 1,
    },
    {
        "name": "hermitage",
        "display_name": "Государственный Эрмитаж",
        "base_url": "https://www.hermitagemuseum.org",
        "exhibitions_path": "/what-s-on/nii",
        "city": "Санкт-Петербург",
        "address": "Белый зал, Главный штаб",
        "single_event": True,
        # цепочка сертификата сайта не входит в certifi
        "verify_ssl": False,
        "card_selector": ".info",
        "title_selector": "h1",
        "date_selector": ".info__content aside .table .value",
        "description_selector": ".info__content .head",
        "image_selector": ".photo-viewer .large img",
        "max_pages": 1,
    },
    {
        "name": "namegallery",
        "display_name": "NAMEGALLERY",
        "base_url": "https://namegallery.ru",
        "exhibitions_path": "/archive",
        "city": "Санкт-Петербург",
        "address": "Большая Конюшенная ул., 2",
        "vk_domain": "namegallery",
        "card_selector": "a.t404__link",
        "title_selector": ".t404__title",
        "description_selector": ".t404__descr",
        "image_selector": ".t404__img",
        "follow_detail": True,
        "detail_date_selector": ".t001__descr",
        "detail_description_selector": ".t-text",
        "infer_missing_years": True,
        "skip_past": True,
        "stop_on_past": True,
        "max_pages": 1,
    },
    {
        "name": "borey",
        "display_name": "Галерея Борей",
        "base_url": "https://borey.ru",
        "exhibitions_path": "/events/",
        "city": "Санкт-Петербург",
        "address": "Литейный пр., 58",
        "vk_domain": "boreyartcentr",
        "card_selector": "div.item-blog",
        "title_selector": "h2",
        "date_selector": ".entry-meta time",
        "description_selector": "p",
        "image_selector": "img",
        "pagination_selector": "a.next",
        "infer_missing_years": True,
        "skip_past": True,
        "stop_on_past": True,
        "max_pages": 1,
    },
    {
        "name": "transit",
        "display_name": "Транзитная Зона",
        "base_url": "https://transit.artmolodost.ru",
        "exhibitions_path": "/archive.html",
        "city": "Санкт-Петербург",
        "address": "Зеленогорск, Приморское шоссе, 516В",
        "card_selector": "a.archive-link",
        "title_selector": None,
        "follow_detail": True,
        "detail_date_selector": ".event-main__description",
        "detail_description_selector": ".event-main__description",
        "detail_image_selector": "img.event-main__poster",
        "infer_missing_years": True,
        "skip_past": True,
        "stop_on_past": True,
        "max_pages": 1,
    },
    {
        "name": "podprostranstvo",
        "display_name": "Подпространство",
        "base_url": "https://podprostranstvo.tilda.ws",
        "exhibitions_path": "/",
        "city": "Санкт-Петербург",
        "address": "наб. реки Фонтанки, 32/1",
        "card_selector": "div.t-rec[data-record-type='267']",
        "title_selector": ".t232__title",
        "description_selector": ".t232__text",
        "source_id_attr": "id",
        "image_next_selector": ".t-bgimg",
        "image_next_attr": "data-original",
        "max_pages": 1,
    },
]

# Названия сайтов-источников для показа в выдаче (source -> название)
SOURCE_NAMES = {g["name"]: g["display_name"] for g in GALLERIES}
SOURCE_NAMES["didigallery"] = "DiDi Gallery"

# Связь сайта с VK-сообществом той же галереи.
SOURCE_VK_DOMAINS = {
    g["name"]: g["vk_domain"]
    for g in GALLERIES
    if g.get("vk_domain")
}
VK_DOMAIN_TO_SOURCE = {
    domain.lower(): source
    for source, domain in SOURCE_VK_DOMAINS.items()
}

# Единый список VK-сообществ: отсюда же берёт домены парсер,
# а serving — названия для выдачи.
VK_GROUPS = [
    {"domain": "erarta", "display_name": "Эрарта"},
    {"domain": "garagemca", "display_name": "Музей «Гараж»"},
    {"domain": "mmoma_art", "display_name": "ММОМА"},
    {"domain": "winzavod.artcenter", "display_name": "Винзавод"},
    {"domain": "mythgallery", "display_name": "MYTH Gallery"},
    {"domain": "trianglegallery", "display_name": "Треугольник"},
    {"domain": "annanovagallery", "display_name": "Anna Nova"},
    {"domain": "kuryokhincenter", "display_name": "Центр Курёхина"},
    {"domain": "gisichgallery", "display_name": "Marina Gisich Gallery"},
    {
        "domain": "cpx.art.gallery",
        "display_name": "Галерея Союза русских художников",
    },
    {"domain": "gallery_573", "display_name": "Галерея «573»"},
    {"domain": "didi_art_gallery", "display_name": "DiDi Gallery"},
    {"domain": "rosphoto.museum", "display_name": "РОСФОТО"},
    {"domain": "saray_gallery", "display_name": "Галерея «Сарай»"},
    {"domain": "boreyartcentr", "display_name": "Галерея Борей"},
    {"domain": "arts_square_gallery", "display_name": "Arts Square Gallery"},
    {
        "domain": "art_exhibitions_spb",
        "display_name": "Художественные выставки Петербурга",
    },
    {
        "domain": "spb_avangard",
        "display_name": "Музей петербургского авангарда",
    },
    {"domain": "kolhui_svinoe", "display_name": "Свиное рыло"},
    {"domain": "kgallery_saintp", "display_name": "KGallery"},
    {"domain": "spb_academy_fine_arts", "display_name": "Академия художеств СПб"},
    {"domain": "molbertgallery2010", "display_name": "Molbert Gallery"},
    {"domain": "colorslifegallery", "display_name": "Галерея «Краски жизни»"},
    {
        "domain": "nonmuseum",
        "display_name": "Музей нонконформистского искусства",
    },
    {"domain": "artgalleryspb", "display_name": "Галерея на Ломоносова 1"},
    {"domain": "artmuzaspb", "display_name": "АРТМУЗА"},
    {"domain": "artgallery1445", "display_name": "Галерея «14/45»"},
    {"domain": "club_artlife", "display_name": "Галерея «Арт-Лига»"},
    {"domain": "art_mansarda_hud", "display_name": "Мансарда художника"},
    {"domain": "acinspb", "display_name": "Арт-Центр «Брусницын»"},
    {"domain": "chemiakin_centre", "display_name": "Центр Михаила Шемякина"},
    {"domain": "namegallery", "display_name": "NAMEGALLERY"},
    {"domain": "sculptorstudio", "display_name": "Мастерская Аникушина"},
    {"domain": "museumxx_xxi", "display_name": "Музей искусства Санкт-Петербурга XX-XXI веков"},
    {"domain": "jessicagallery", "display_name": "Галерея Джессика"},
    {"domain": "arteficegallery22", "display_name": "Галерея Артэфиче"},
    {"domain": "sevcableport", "display_name": "Севкабель Порт"},
    {"domain": "belaiaraduga", "display_name": "Белая Радуга"},
    {"domain": "metamodernists_art", "display_name": "𝗠𝗘𝗧𝗔МОДЕРНИСТЫ"},
    {"domain": "levashovsky", "display_name": "Левашовский Хлебозавод"},
    {"domain": "newhollandsp", "display_name": "Новая Голландия"},
    {"domain": "centrezotov", "display_name": "Центр «Зотов»"},
    {"domain": "manegepetersburg", "display_name": "Манеж"},
    {"domain": "akhmatova.museum", "display_name": "Музей Анны Ахматовой"},
    {"domain": "vacges2", "display_name": "ГЭС-2"},
    {"domain": "brodsky.online", "display_name": "Полторы комнаты"},
    {"domain": "benua1890", "display_name": "Бенуа 1890"},
    {"domain": "imago_exhibition", "display_name": "IMAGO"},
    {"domain": "nota_lib", "display_name": "НОТА"},
    {"domain": "art_os_spb", "display_name": "ОСЬ"},
]

# https://artout.art/headfoot

# Названия VK-сообществ (domain из source_id -> название галереи).
# Для неизвестных доменов serving покажет сам domain.
VK_GROUP_NAMES = {g["domain"]: g["display_name"] for g in VK_GROUPS}

