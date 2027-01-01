# galleries_config.example.py
# Шаблон локальной конфигурации источников.
# Скопируйте в galleries_config.py и заполните локально:
#   cp galleries_config.example.py galleries_config.py
# galleries_config.py в .gitignore — реальные галереи/источники в git не попадают.

# Пример записи GALLERIES (заполни локально):
# {
#     "name": "gallery_slug",
#     "display_name": "Gallery Name",
#     "base_url": "https://gallery.example",
#     "exhibitions_path": "/exhibitions/",
#     "city": "Санкт-Петербург",
#     "card_selector": "div.card",
#     "title_selector": "h2",
# }
GALLERIES = []

# Названия сайтов-источников для показа в выдаче (source -> название)
SOURCE_NAMES = {g["name"]: g["display_name"] for g in GALLERIES}

# Связь сайта с VK-сообществом той же галереи (заполни локально).
SOURCE_VK_DOMAINS = {
    g["name"]: g["vk_domain"]
    for g in GALLERIES
    if g.get("vk_domain")
}
VK_DOMAIN_TO_SOURCE = {
    domain.lower(): source
    for source, domain in SOURCE_VK_DOMAINS.items()
}

# Единый список VK-сообществ: отсюда берёт домены парсер,
# а serving — названия для выдачи. Пример:
# {"domain": "vk_group_slug", "display_name": "VK Group Name"}
VK_GROUPS = []

# Сообщества-агрегаторы: перепостят чужие афиши. В дедупликации дубль от
# галереи важнее перепоста агрегатора (serving._is_aggregator /
# _duplicate_priority). Базовый список задан в коде (art_exhibitions_spb);
# эта константа его РАСШИРЯЕТ. Пример: {"art_exhibitions_spb"}
AGGREGATOR_VK_DOMAINS = set()

# Город VK-сообщества: fallback для city IS NULL.
# Заполни локально: {"domain": "Санкт-Петербург" | "Москва"}
VK_GROUP_CITIES = {}


def vk_group_city(domain):
    """Город VK-сообщества по домену; None для неизвестных (не угадываем)."""
    if not domain:
        return None
    return VK_GROUP_CITIES.get(str(domain).strip().lower())


# Названия VK-сообществ (domain из source_id -> название галереи).
# Для неизвестных доменов serving покажет сам domain.
VK_GROUP_NAMES = {g["domain"]: g["display_name"] for g in VK_GROUPS}
