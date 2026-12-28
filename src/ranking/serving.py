"""Стадия 3: Serving — что показать пользователю (VK-бот выдачи).

Сейчас выдача — все актуальные выставки: блоки галерей по алфавиту,
внутри галереи — по датам. Позже сюда встанет CatBoost: get_top_events()
возьмёт пул из retrieval, посчитает признаки и отсортирует по вероятности
лайка; бот при этом менять не придётся.
"""

import re
from datetime import date, datetime, time
from typing import Optional, Sequence

from galleries_config import (
    SOURCE_NAMES,
    VK_DOMAIN_TO_SOURCE,
    VK_GROUP_NAMES,
)
from src.ranking.retrieval import effective_end_date, retrieve_candidates

_TITLE_NOISE_RE = re.compile(r"[^0-9a-zа-я]+")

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
            r"\bакция\b|скидк|пушкинск(?:ой|ая|ую)\s+карт",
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

_HARD_NON_EXHIBITION_TYPES = frozenset({"open_call", "ярмарка", "акция"})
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
    "лекция",
    "концерт",
    "мастер-класс",
    "фестиваль",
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

    Если llm_event_type заполнен и валиден — возвращается он (явная
    «выставка» приоритетна, open_call/ярмарка исключаются, остальные
    не-выставочные понижаются в feed). Пока метка LLM не заполнена, работает
    эвристика-fallback по заголовку и summary.

    Эвристика: явные open call / ярмарка / акция (в заголовке или summary)
    побеждают; затем не-выставочный тип из заголовка (если в заголовке нет
    «выставка/экспозиция»); затем явная выставка в заголовке/summary; затем
    не-выставочный тип из summary; иначе «другое». raw_text намеренно не
    используется: в постах о выставках часто упоминаются лекции и ярмарки
    вскользь.
    """
    llm_type = normalize_event_type(event.get("llm_event_type"))
    if llm_type:
        return llm_type

    title = str(event.get("title") or "")
    summary = str(event.get("summary") or "")
    combined = f"{title}\n{summary}"

    for event_type, pattern in _EVENT_TYPE_PATTERNS:
        if (
            event_type in _HARD_NON_EXHIBITION_TYPES
            and pattern.search(combined)
        ):
            return event_type

    if not _EXHIBITION_RE.search(title):
        for event_type, pattern in _EVENT_TYPE_PATTERNS:
            if (
                event_type in _SOFT_NON_EXHIBITION_TYPES
                and pattern.search(title)
            ):
                return event_type

    if _EXHIBITION_RE.search(combined):
        return EXHIBITION_EVENT_TYPE

    for event_type, pattern in _EVENT_TYPE_PATTERNS:
        if (
            event_type in _SOFT_NON_EXHIBITION_TYPES
            and pattern.search(summary)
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
    """Нормализация заголовка для схлопывания дублей-перепостов."""
    text = (title or "").lower().replace("ё", "е")
    return _TITLE_NOISE_RE.sub("", text)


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


def _duplicate_priority(event) -> tuple:
    """Какой из дублей оставить: сайт важнее VK, затем дата конца и свежесть."""
    return (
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
