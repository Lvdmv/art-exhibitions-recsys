"""Стадия 3: Serving — что показать пользователю (VK-бот выдачи).

Сейчас выдача — все актуальные выставки: блоки галерей по алфавиту,
внутри галереи — по датам. Позже сюда встанет CatBoost: get_top_events()
возьмёт пул из retrieval, посчитает признаки и отсортирует по вероятности
лайка; бот при этом менять не придётся.
"""

import re
from datetime import date, datetime, time, timedelta
from difflib import SequenceMatcher
from typing import Optional, Sequence

import galleries_config
from galleries_config import (
    SOURCE_NAMES,
    VK_DOMAIN_TO_SOURCE,
    VK_GROUP_NAMES,
)
from src.ranking.retrieval import effective_end_date, retrieve_candidates

# Домены VK-сообществ-агрегаторов: дубль от галереи важнее перепоста
# агрегатора (см. _is_aggregator / _duplicate_priority). Базовый список
# задан в коде; galleries_config.py (не в git) может его расширить через
# AGGREGATOR_VK_DOMAINS, поэтому его отсутствие не ломает импорт.
AGGREGATOR_VK_DOMAINS = {"art_exhibitions_spb"} | set(
    getattr(galleries_config, "AGGREGATOR_VK_DOMAINS", ())
)

# Горизонт анонса: пост считается событием, только если его начало уже
# наступило или наступит не позже чем через FEED_EVENT_HORIZON_DAYS дней.
# Если начало дальше горизонта — это анонс/новость, а не событие.
# Проверяем на отдаче (feed_content_filter_reason), а НЕ в БД: правило
# зависит от CURRENT_DATE, а хранимый content_type так не обновляется
# (filter_events.classify_events заполняет только NULL-строки), поэтому
# дата-зависимую метку нельзя замораживать в events.content_type —
# иначе реальная выставка навсегда осталась бы «новостью».
FEED_EVENT_HORIZON_DAYS = 7

_TITLE_NOISE_RE = re.compile(r"[^0-9a-zа-я]+")
# Префикс конкурса «Открывая новые имена-2026.» не отличает одну выставку
# от другой: «Открывая новые имена-2026. МЫ: Единство в многообразии» и
# «МЫ: Единство в многообразии» — один анонс.
_TITLE_PREFIX_RE = re.compile(
    r"^\s*[«\"“„']*\s*открывая\s+новые\s+имена\s*[-–—]?\s*20\d{2}"
    r"\s*[.»\"“”„']*\s*",
    re.IGNORECASE,
)
_TITLE_WORD_RE = re.compile(r"[0-9a-zа-я]+")
_VENUE_WORD_RE = re.compile(r"[0-9a-zа-я]+")
_ADDRESS_ABBREVIATIONS = {
    "пр": "проспект",
    "просп": "проспект",
    "ул": "улица",
    "пер": "переулок",
    "наб": "набережная",
    "пл": "площадь",
    "д": "дом",
}
_VENUE_GENERIC_WORDS = {
    "галерея",
    "галереи",
    "галерею",
    "галерее",
    "художественная",
    "художественной",
    "художественный",
    "художественного",
    "выставка",
    "выставки",
    "выставочный",
    "выставочного",
    "зал",
    "зала",
    "пространство",
    "пространства",
    "центр",
    "центра",
    "музей",
    "музея",
    "фонд",
    "фонда",
    "поддержки",
    "искусства",
    "им",
    "имени",
}
_SAME_ARTIST_FUZZY_THRESHOLD = 86.0

# Явные даты в тексте поста/афиши: 25.12.2026, 2026-12-25,
# «25 декабря», «14–20 декабря», «17 декабря».
_MONTH_PART = (
    r"(?:январ[ьяе]|феврал[ьяе]|март[ае]?|апрел[ьея]|ма[йяе]|"
    r"июн[ьяе]|июл[ьяе]|август[ае]?|сентябр[ьяе]|октябр[ьяе]|"
    r"ноябр[ьяе]|декабр[ьяе])"
)
_EXPLICIT_DATE_RES = (
    re.compile(
        r"\b(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[0-2])"
        r"(?:[./]\d{2,4})?\b"
    ),
    re.compile(r"\b20\d{2}-\d{2}-\d{2}\b"),
    re.compile(
        rf"\b(?:0?[1-9]|[12]\d|3[01])\s+{_MONTH_PART}\b",
        re.IGNORECASE,
    ),
)

# Явный мусор от LLM: CJK-иероглифы и placeholder-даты.
_LLM_GARBAGE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_PLACEHOLDER_DATE_RE = re.compile(r"\bYYYY-MM-DD\b", re.IGNORECASE)

_QUOTED_RE = re.compile(r"[«\"“„]([^«»\"“”„\n]{2,120})[»\"”]")

_ALIAS_STOPWORDS = {
    "выставка",
    "выставки",
    "галерея",
    "вернисаж",
    "открытие",
    "проект",
    "событие",
    "афиша",
}

# Тип события: выставочные/нейтральные остаются в топе, не-выставочные
# либо исключаются из ленты (open call, ярмарки, акции), либо понижаются
# в конец (фестивали, лекции, мастер-классы, концерты, спектакли, экскурсии).
EXHIBITION_EVENT_TYPE = "выставка"
OTHER_EVENT_TYPE = "другое"

_EVENT_TYPE_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    (
        "open_call",
        re.compile(
            r"open[\s-]?call|опен[\s-]?колл|"
            r"при[её]м\s+заявок|последний\s+день\s+при[её]ма\s+заявок|"
            r"набор\s+(?:участников|художников|авторов|учеников)|"
            r"заявк[аи]\s+на\s+участие|отбор(?:а)?\s+на\s+грант|"
            r"грант\s+на\s+обучение|конкурсн(?:ый|ого)\s+отбор",
            re.IGNORECASE,
        ),
    ),
    (
        "ярмарка",
        re.compile(
            r"ярмарк|базар|garage\s*sail|garage\s*sale|распродаж|"
            r"\bмаркет\b|киоск",
            re.IGNORECASE,
        ),
    ),
    (
        "акция",
        re.compile(
            r"\bакци[яию]\b|скидк|пушкинск\w*\s+карт",
            re.IGNORECASE,
        ),
    ),
    (
        "digest",
        re.compile(
            r"дайджест|#?ang_digest|\bdigest\b|"
            r"подборк\w*\s+(?:проектов|событий|выставок|мероприятий|"
            r"новост|интересн|мест|идей)|"
            r"новостн\w*\s+подборк|подборк\w*\s+новост|"
            r"что\s+посмотреть|куда\s+сходить|"
            r"что\s+будет.{0,60}(?:недел|выходн)|"
            r"планы\s+на\s+выходные|"
            r"афиша\s+(?:на\s+)?(?:недел|выходн)|"
            r"расписание\s+на\s+(?:ближайш|недел)|"
            r"анонс\s+недели|вспоминаем\s+выставочн",
            re.IGNORECASE,
        ),
    ),
    (
        "news",
        re.compile(
            r"\bновост|\bновость\b|подведени\w*\s+итог|подводим\s+итоги|"
            r"\bитоги\b|фотоотч[её]т|"
            r"состоял(?:ось|ся|ась)|отпраздновал|\bпрошл[аио]\b|\bпрошел\b",
            re.IGNORECASE,
        ),
    ),
    (
        "promo",
        re.compile(
            r"\bпромо\b|\bрозыгрыш|\bразыгр\w*|промокод|\bкупон\b|"
            r"пушкинск\w*\s+карт|молод[её]жн\w*\s+билет|"
            r"карт[аы]\s*[«\"']?гост|"
            r"\bподписк|подарочн\w*\s+(?:билет|сертификат)|"
            r"специальное\s+предложение|спецпредложен|"
            r"\bлотере[яи]",
            re.IGNORECASE,
        ),
    ),
    ("фестиваль", re.compile(r"фестивал", re.IGNORECASE)),
    (
        "лекция",
        re.compile(
            r"\bлекци|\bлектор\b|круглый\s+стол|"
            r"паблик[\s-]?ток|дискусси|презентация\s+альбома",
            re.IGNORECASE,
        ),
    ),
    ("мастер-класс", re.compile(r"мастер[\s-]?класс", re.IGNORECASE)),
    (
        "концерт",
        re.compile(
            r"\bконцерт|выступлен|музыкальн(?:ая|ый)\s+программ",
            re.IGNORECASE,
        ),
    ),
    (
        "спектакль",
        re.compile(
            r"спектакл|перформанс|хореографическ",
            re.IGNORECASE,
        ),
    ),
    ("экскурсия", re.compile(r"экскурси", re.IGNORECASE)),
)

_HARD_NON_EXHIBITION_TYPES = frozenset(
    {"open_call", "ярмарка", "акция", "digest", "news", "promo"}
)
_SOFT_NON_EXHIBITION_TYPES = frozenset(
    {
        "фестиваль",
        "лекция",
        "мастер-класс",
        "концерт",
        "спектакль",
        "экскурсия",
    }
)
NON_EXHIBITION_EVENT_TYPES = (
    _HARD_NON_EXHIBITION_TYPES | _SOFT_NON_EXHIBITION_TYPES
)
# Не показываем в ленте вообще (это не выставки даже косвенно).
EXCLUDED_FEED_EVENT_TYPES = _HARD_NON_EXHIBITION_TYPES

_EXHIBITION_RE = re.compile(
    r"выставк|экспозиц|вернисаж|экспонир",
    re.IGNORECASE,
)

# Словарь типов, которые возвращает LLM-классификатор (src/llm_event_type.py)
# и которые допускает колонка events.llm_event_type.
LLM_EVENT_TYPE_LABELS = (
    "выставка",
    "ярмарка",
    "open_call",
    "акция",
    "лекция",
    "концерт",
    "мастер-класс",
    "фестиваль",
    "digest",
    "news",
    "promo",
    "другое",
)

_LLM_EVENT_TYPE_ALIASES = {
    "выставка": "выставка",
    "exhibition": "выставка",
    "выставки": "выставка",
    "экспозиция": "выставка",
    "ярмарка": "ярмарка",
    "ярмарки": "ярмарка",
    "базар": "ярмарка",
    "ярмарка/базар": "ярмарка",
    "market": "ярмарка",
    "fair": "ярмарка",
    "open_call": "open_call",
    "open call": "open_call",
    "open-call": "open_call",
    "опен-колл": "open_call",
    "опен колл": "open_call",
    "опенколл": "open_call",
    "open_call/грант": "open_call",
    "акция": "акция",
    "акции": "акция",
    "digest": "digest",
    "дайджест": "digest",
    "news": "news",
    "новость": "news",
    "новости": "news",
    "promo": "promo",
    "промо": "promo",
    "лекция": "лекция",
    "лекции": "лекция",
    "lecture": "лекция",
    "концерт": "концерт",
    "concert": "концерт",
    "мастер-класс": "мастер-класс",
    "мастер класс": "мастер-класс",
    "masterclass": "мастер-класс",
    "фестиваль": "фестиваль",
    "festival": "фестиваль",
    "другое": "другое",
    "other": "другое",
}


def normalize_event_type(value) -> str | None:
    """Приводит метку LLM к каноническому типу или None, если она невалидна."""
    if value is None:
        return None
    key = " ".join(str(value).strip().lower().replace("ё", "е").split())
    if not key:
        return None
    if key in LLM_EVENT_TYPE_LABELS:
        return key
    return _LLM_EVENT_TYPE_ALIASES.get(key)


def classify_event_type(event) -> str:
    """Тип события: приоритет у метки LLM из БД (events.llm_event_type).

    Если llm_event_type заполнен и валиден и это не «другое» — возвращается
    он (явная «выставка» приоритетна, open_call/ярмарка/акция/digest/news/promo
    исключаются, остальные не-выставочные понижаются в feed). Для
    llm_event_type='другое' и для незаполненной метки работают hard-маркеры
    по title + summary + raw_text; fallback-эвристика также смотрит raw_text.
    """
    llm_type = normalize_event_type(event.get("llm_event_type"))
    title = str(event.get("title") or "")
    summary = str(event.get("summary") or "")
    raw_text = str(event.get("raw_text") or "")
    title_summary = f"{title}\n{summary}"
    combined = f"{title}\n{summary}\n{raw_text}"

    def _find_hard(text_value: str) -> str | None:
        for event_type, pattern in _EVENT_TYPE_PATTERNS:
            if (
                event_type in _HARD_NON_EXHIBITION_TYPES
                and pattern.search(text_value)
            ):
                return event_type
        return None

    if llm_type and llm_type != OTHER_EVENT_TYPE:
        return llm_type

    hard_type = _find_hard(title_summary)
    if hard_type:
        return hard_type

    if llm_type == OTHER_EVENT_TYPE:
        hard_type = _find_hard(combined)
        if hard_type:
            return hard_type
        return llm_type

    if not _EXHIBITION_RE.search(title):
        for event_type, pattern in _EVENT_TYPE_PATTERNS:
            if (
                event_type in _SOFT_NON_EXHIBITION_TYPES
                and pattern.search(title)
            ):
                return event_type

    if _EXHIBITION_RE.search(combined):
        return EXHIBITION_EVENT_TYPE

    hard_type = _find_hard(raw_text)
    if hard_type:
        return hard_type

    for event_type, pattern in _EVENT_TYPE_PATTERNS:
        if (
            event_type in _SOFT_NON_EXHIBITION_TYPES
            and pattern.search(summary)
        ):
            return event_type

    for event_type, pattern in _EVENT_TYPE_PATTERNS:
        if (
            event_type in _SOFT_NON_EXHIBITION_TYPES
            and pattern.search(raw_text)
        ):
            return event_type

    return OTHER_EVENT_TYPE


# Словарь жанров, которые возвращает LLM-классификатор (src/llm_genre.py)
# и которые допускает колонка events.llm_genre.
LLM_GENRE_LABELS = (
    "современное",
    "классика",
    "графика",
    "мемориальная",
    "другое",
)

_LLM_GENRE_ALIASES = {
    "современное": "современное",
    "современный": "современное",
    "современная": "современное",
    "современное искусство": "современное",
    "современное искусство (contemporary)": "современное",
    "contemporary": "современное",
    "современное/contemporary": "современное",
    "классика": "классика",
    "классический": "классика",
    "классическая": "классика",
    "классическое": "классика",
    "классическое искусство": "классика",
    "classic": "классика",
    "classics": "классика",
    "графика": "графика",
    "графический": "графика",
    "графическое искусство": "графика",
    "книжная графика": "графика",
    "печатная графика": "графика",
    "graphics": "графика",
    "мемориальная": "мемориальная",
    "мемориальный": "мемориальная",
    "мемориальное": "мемориальная",
    "мемориальная выставка": "мемориальная",
    "memorial": "мемориальная",
    "другое": "другое",
    "другой": "другое",
    "прочее": "другое",
    "other": "другое",
}


def normalize_genre(value) -> str | None:
    """Приводит жанр LLM к канонической метке или None, если она невалидна."""
    if value is None:
        return None
    key = " ".join(str(value).strip().lower().replace("ё", "е").split())
    if not key:
        return None
    if key in LLM_GENRE_LABELS:
        return key
    return _LLM_GENRE_ALIASES.get(key)


def event_is_contemporary(event) -> bool:
    """Является ли событие современным искусством.

    Приоритет у LLM-жанра events.llm_genre: contemporary только при
    'современное'. Пока жанр не размечен (NULL/невалиден), работает
    старый fallback по category == 'Современное искусство'.
    """
    genre = normalize_genre(event.get("llm_genre"))
    if genre is not None:
        return genre == "современное"
    return event.get("category") == "Современное искусство"


def normalize_title(title: Optional[str]) -> str:
    """Нормализация заголовка для схлопывания дублей-перепостов.

    Убирает префикс конкурса «Открывая новые имена-20XX», кавычки и
    пунктуацию, чтобы «Открывая новые имена-2026. МЫ: Единство в
    многообразии» и «МЫ: Единство в многообразии» давали один ключ.
    """
    text = (title or "").lower().replace("ё", "е")
    text = _TITLE_PREFIX_RE.sub("", text)
    return _TITLE_NOISE_RE.sub("", text)


def _title_tokens(title: Optional[str]) -> set[str]:
    text = (title or "").lower().replace("ё", "е")
    text = _TITLE_PREFIX_RE.sub("", text)
    return {tok for tok in _TITLE_WORD_RE.findall(text) if len(tok) >= 2}


def _sequence_ratio(left: str, right: str) -> float:
    if left == right:
        return 100.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio() * 100.0


def _token_set_ratio(left: str, right: str) -> float:
    """rapidfuzz-совместимый token_set_ratio без внешней зависимости."""
    left_tokens = _title_tokens(left)
    right_tokens = _title_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = sorted(left_tokens & right_tokens)
    if not intersection:
        return 0.0
    diff_left = sorted(left_tokens - right_tokens)
    diff_right = sorted(right_tokens - left_tokens)
    if not diff_left and not diff_right:
        return 100.0
    common = " ".join(intersection)
    only_left = " ".join(intersection + diff_left)
    only_right = " ".join(intersection + diff_right)
    return max(
        _sequence_ratio(common, only_left),
        _sequence_ratio(common, only_right),
        _sequence_ratio(only_left, only_right),
    )


def _titles_fuzzy_match(
    left: Optional[str],
    right: Optional[str],
    threshold: float = _SAME_ARTIST_FUZZY_THRESHOLD,
) -> bool:
    """Одна ли это выставка по названию (с учётом префикса/кавычек)."""
    norm_left = normalize_title(left)
    norm_right = normalize_title(right)
    if norm_left and norm_right and (
        norm_left == norm_right
        or (
            min(len(norm_left), len(norm_right)) >= 8
            and (norm_left in norm_right or norm_right in norm_left)
        )
    ):
        return True
    left_tokens = _title_tokens(left)
    right_tokens = _title_tokens(right)
    shared = left_tokens & right_tokens
    if not shared:
        return False
    if len(shared) < 2 and max(len(tok) for tok in shared) < 5:
        return False
    return _token_set_ratio(left, right) >= threshold


def _normalize_venue_text(text: Optional[str]) -> str:
    lowered = (text or "").lower().replace("ё", "е")
    words = _VENUE_WORD_RE.findall(lowered)
    normalized = []
    for word in words:
        word = _ADDRESS_ABBREVIATIONS.get(word, word)
        if word in _VENUE_GENERIC_WORDS:
            continue
        normalized.append(word)
    return "".join(normalized)


def _venue_keys(event) -> set[str]:
    """Ключи площадки: название галереи из source/адреса и адрес.

    Нужны для дублей между разными VK-сообществами: агрегатор
    art_exhibitions_spb и colorslifegallery имеют разные source_id, но
    один адрес «Большой пр. П.С., 7/4» и галерею «Краски жизни».
    """
    keys: set[str] = set()
    texts: list[str] = []
    address = str(event.get("address") or "").strip()
    if address:
        texts.append(address)
        for match in re.findall(r"[«\"“„]([^»\"“”„\n]{2,100})[»\"”]", address):
            texts.append(match)
    name = gallery_name(event)
    if name and name not in ("VK", "Неизвестная галерея"):
        texts.append(name)
    for text in texts:
        key = _normalize_venue_text(text)
        if len(key) >= 4:
            keys.add(key)
    return keys


def _venues_match(left_keys: set[str], right_keys: set[str]) -> bool:
    if not left_keys or not right_keys:
        return False
    for left in left_keys:
        for right in right_keys:
            if left == right:
                return True
            shorter, longer = sorted((left, right), key=len)
            if len(shorter) >= 8 and shorter in longer:
                return True
    return False


def gallery_name(event) -> str:
    """Название галереи/сообщества: domain для VK, source для сайтов."""
    source = event.get("source") or ""
    if source == "vk":
        source_id = event.get("source_id") or ""
        domain = source_id.split(":", 1)[0].strip()
        return VK_GROUP_NAMES.get(domain, domain or "VK")
    return SOURCE_NAMES.get(source, source or "Неизвестная галерея")


def _has_explicit_date(event) -> bool:
    """Есть ли у поста собственная дата события, а не дата публикации.

    Даты с афиши (image_start_date/image_end_date) уже прошли проверку
    адекватности в src/image_dates.py, поэтому считаются явными.
    """
    if event.get("image_start_date") is not None or event.get(
        "image_end_date"
    ) is not None:
        return True
    text = " ".join(
        str(event.get(key) or "")
        for key in ("raw_text", "title", "summary")
    )
    return any(regex.search(text) for regex in _EXPLICIT_DATE_RES)


def _is_dated_vk_post(event) -> bool:
    """Отсекает VK-посты, у которых дата начала — просто published_at.

    VK-парсер через validate_dates() ставит start_date = published_at,
    если в тексте нет распознанной даты. Из-за этого новости, анонсы
    встреч и рассказы о картинах попадают в актуальный пул. Оставляем
    такие посты только при наличии явной даты/афиши или end_date.
    """
    if (event.get("source") or "") != "vk":
        return True
    start = event.get("start_date")
    published = event.get("published_at")
    if (
        event.get("end_date") is None
        and start is not None
        and published is not None
        and start == published
        and not _has_explicit_date(event)
    ):
        return False
    return True


def _is_llm_garbage(event) -> bool:
    """Отсекает явные галлюцинации LLM (CJK-вставки, placeholder-даты)."""
    for key in ("title", "summary"):
        value = str(event.get(key) or "")
        if _LLM_GARBAGE_RE.search(value) or _PLACEHOLDER_DATE_RE.search(
            value
        ):
            return True
    return False


# Safety-net для старых строк с content_type IS NULL: если LLM-классификация
# ещё не проставлена, отсекаем по характерным паттернам дайджестов, новостей,
# промо и служебных постов.
FEED_SAFETY_NET_RE = re.compile(
    r"дайджест|#?ang_digest|\bdigest\b|подборк|"
    r"что\s+посмотреть|что\s+будет[^.\n]{0,80}недел|"
    r"планы\s+на\s+выходные|куда\s+сходить|"
    r"новостн|анонс\w*\s+недел|\bитог\w*|\bобзор\w*|"
    r"режим\s+работы|карт[аы]\s*[«\"“„']?\s*гост|"
    r"молодежн\w*\s+билет|подписк|пушкинск\w*\s+карт|"
    r"open[\s_-]?call|опен[\s_-]?колл",
    re.IGNORECASE,
)


def _event_effective_start(event) -> Optional[date]:
    """Дата начала: start_date, иначе image_start_date (vision).

    None, если обе даты отсутствуют — тогда правило горизонта не
    применяется (поведение как раньше).
    """
    for key in ("start_date", "image_start_date"):
        value = event.get(key)
        if value is None:
            continue
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        try:
            return datetime.fromisoformat(str(value).strip()).date()
        except ValueError:
            continue
    return None


def feed_content_filter_reason(event) -> Optional[str]:
    """Причина исключения события из ленты по content_type/смыслу.

    Жёстко исключаем:
      * content_type IS NOT NULL AND content_type <> 'event';
      * is_single_event = false;
      * event с началом дальше FEED_EVENT_HORIZON_DAYS (анонс/новость);
      * при content_type IS NULL — safety-net по title + raw_text.
    Возвращает ключ счётчика или None, если событие допустимо.
    """
    raw_content_type = event.get("content_type")
    content_type = (
        str(raw_content_type).strip().lower()
        if raw_content_type is not None
        else ""
    )
    if content_type and content_type != "event":
        return "excluded_by_content_type"
    if event.get("is_single_event") is False:
        return "excluded_by_is_single_event"
    if not content_type:
        text_value = " ".join(
            f"{event.get('title') or ''}\n{event.get('raw_text') or ''}"
            .lower()
            .replace("ё", "е")
            .split()
        )
        if FEED_SAFETY_NET_RE.search(text_value):
            return "excluded_by_safety_net"
    if content_type == "event":
        start = _event_effective_start(event)
        if start is not None and start > date.today() + timedelta(
            days=FEED_EVENT_HORIZON_DAYS
        ):
            return "excluded_by_far_future"
    return None


def _is_aggregator(event) -> bool:
    """VK-сообщество-агрегатор (перепостит чужие афиши), а не галерея.

    Домен берём из source_id («<domain>:<post_id>»); не-VK события и
    неизвестные домены агрегаторами не считаются.
    """
    if (event.get("source") or "") != "vk":
        return False
    domain = (event.get("source_id") or "").split(":", 1)[0].strip().lower()
    return domain in AGGREGATOR_VK_DOMAINS


def _duplicate_priority(event) -> tuple:
    """Какой из дублей оставить.

    Галерея важнее агрегатора, сайт важнее VK, затем дата конца и
    свежесть. Для пары «галерея vs агрегатор» выживает галерея
    (первоисточник), а не более свежий перепост агрегатора.
    """
    return (
        (not _is_aggregator(event)),
        (event.get("source") or "") != "vk",
        event.get("end_date") is not None,
        str(event.get("start_date") or ""),
        event.get("id") or 0,
    )


def _source_group_key(event) -> str:
    """Ключ галереи: дубли ищем и по одному источнику, и между сайтом и VK."""
    source = event.get("source") or ""
    if source == "vk":
        source_id = event.get("source_id") or ""
        domain = source_id.split(":", 1)[0].strip().lower()
        mapped_source = VK_DOMAIN_TO_SOURCE.get(domain)
        if mapped_source:
            return f"site:{mapped_source.lower()}"
        return "vk:" + domain
    return f"site:{source.lower()}"


def _quoted_titles(text: str) -> set[str]:
    return {
        normalize_title(match)
        for match in _QUOTED_RE.findall(text or "")
        if normalize_title(match)
    }


def _aliases_of(event, ignored: set[str]) -> set[str]:
    """Названия выставки, по которым можно узнать её перепосты."""
    aliases = {normalize_title(event.get("title"))}
    aliases |= _quoted_titles(event.get("title") or "")
    return {
        alias
        for alias in aliases
        if len(alias) >= 4
        and alias not in _ALIAS_STOPWORDS
        and alias not in ignored
    }


def dedupe_referenced_posts(events: Sequence) -> list:
    """Схлопывает посты одного сообщества, ссылающиеся на ту же выставку.

    Например, «Дом в лесу» (с датами и end_date) остаётся, а анонс
    встречи с художницей и пост об открытии, где в тексте упомянута
    выставка «Дом в лесу», отбрасываются как дубли.
    """
    groups: dict[str, list] = {}
    for event in events:
        groups.setdefault(_source_group_key(event), []).append(event)

    result = []
    for group_events in groups.values():
        ordered = sorted(
            group_events, key=_duplicate_priority, reverse=True
        )
        aliases: set[str] = set()
        for event in ordered:
            ignored = {
                normalize_title(gallery_name(event)),
                normalize_title(
                    (event.get("source_id") or "").split(":", 1)[0]
                ),
            }
            raw_text = " ".join(
                str(event.get(key) or "")
                for key in ("title", "raw_text", "summary")
            )
            references = _quoted_titles(raw_text)
            normalized_raw = normalize_title(raw_text)

            is_duplicate = any(
                alias in references
                or (len(alias) >= 8 and alias in normalized_raw)
                for alias in aliases
            )
            if is_duplicate:
                continue

            result.append(event)
            aliases |= _aliases_of(event, ignored)
    return result


def dedupe_events(events: Sequence) -> list:
    """Схлопывает перепосты одной выставки по нормализованному заголовку."""
    best: dict[str, object] = {}
    for event in events:
        key = normalize_title(event.get("title")) or f"id:{event.get('id')}"
        current = best.get(key)
        if current is None or _duplicate_priority(event) > _duplicate_priority(current):
            best[key] = event
    return list(best.values())


def _gallery_sort_key(event) -> str:
    """Ключ галереи для блоков: по алфавиту, без кавычек и пробелов."""
    return normalize_title(gallery_name(event))


def sort_events(events: Sequence, today: Optional[date] = None) -> list:
    """Сортировка: сначала блоки галерей по алфавиту, внутри — по датам.

    Внутри галереи сохраняется правило retrieval/baseline: сначала идущие
    сейчас (что раньше закончится — выше), затем предстоящие по дате начала.
    """
    today = today or date.today()
    today_dt = datetime.combine(today, time.min)

    def key(event):
        start = event.get("start_date")
        end = effective_end_date(event)
        anchor = (
            max(start, today_dt)
            if start is not None
            else (end or datetime.max)
        )
        return (
            _gallery_sort_key(event),
            anchor,
            end or datetime.max,
            event.get("id") or 0,
        )

    return sorted(events, key=key)


def get_actual_events(limit: Optional[int] = None, today: Optional[date] = None):
    """Все актуальные выставки: дедуп + блоки галерей по алфавиту.

    Актуальность и санити-фильтр дат — в retrieve_candidates():
    идущие сейчас или ещё не начавшиеся, с допущением «+1 месяц» для
    событий без end_date.
    """
    events = retrieve_candidates(limit=None, today=today)
    events = [
        event
        for event in events
        if not _is_llm_garbage(event) and _is_dated_vk_post(event)
    ]
    # В ленту — только одиночные события (content_type='event',
    # is_single_event=true); старые NULL отсекаются safety-net'ом.
    events = [
        event
        for event in events
        if feed_content_filter_reason(event) is None
    ]
    # Тип события (LLM из БД, иначе эвристика): open call/ярмарки/акции
    # не отдаём в serving. Остальные не-выставочные понижаются в feed.
    events = [
        event
        for event in events
        if classify_event_type(event) not in EXCLUDED_FEED_EVENT_TYPES
    ]
    events = dedupe_events(events)
    events = dedupe_referenced_posts(events)
    events = sort_events(events, today=today)
    if limit is not None:
        events = events[:limit]
    return events


def get_top_events(limit: Optional[int] = None, today: Optional[date] = None):
    """Точка входа выдачи для бота.

    Сейчас — все актуальные (отсортированы по датам). Когда CatBoost будет
    обучен, здесь появится ранжирование пула по вероятности лайка.
    """
    return get_actual_events(limit=limit, today=today)
