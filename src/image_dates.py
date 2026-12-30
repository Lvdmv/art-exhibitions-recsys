"""Извлечение названия, автора и дат с афиши через vision-модель Ollama.

Запуск (сначала актуальный пул):
    python -m src.image_dates --pool-only --limit 75
    python -m src.image_dates --pool-only --limit 75 --dry-run

По умолчанию обрабатываются только VK-посты актуального пула: обложки
сайтов галерей часто являются просто изображением работы, а не афишей с
текстом. Флаг --include-sites (или --ids + --include-sites) включает сайты
галерей, если на обложке действительно афиша с датами.

Vision сначала распознаёт весь текст (recognized_text), затем модель обязана
вернуть title/author/dates_text как дословные подстроки этого текста.
Даты применяются к start_date/end_date только если день и месяц даты реально
есть в recognized_text; иначе существующие даты не трогаем.
"""

import argparse
import json
import re
import sys
from datetime import date, datetime, time, timedelta

import ollama
from sqlalchemy import text

from config import IMAGE_DATES_MIN_CONFIDENCE, VISION_MODEL_NAME
from src.database.db import engine
from src.image_utils import (
    download_image,
    image_to_jpeg,
    prepare_image,
    prepare_image_url,
)

VISION_DOWNLOAD_MAX_SIDE = 1280

MONTHS = {
    "января": 1,
    "февраля": 2,
    "марта": 3,
    "апреля": 4,
    "мая": 5,
    "июня": 6,
    "июля": 7,
    "августа": 8,
    "сентября": 9,
    "октября": 10,
    "ноября": 11,
    "декабря": 12,
}

# Сокращения/именительные формы с афиш: «25 дек», «1,2,3 янв», «май».
MONTH_ALIASES = {
    "янв": 1,
    "январь": 1,
    "фев": 2,
    "февр": 2,
    "февраль": 2,
    "мар": 3,
    "март": 3,
    "апр": 4,
    "апрель": 4,
    "май": 5,
    "июн": 6,
    "июнь": 6,
    "июл": 7,
    "июль": 7,
    "авг": 8,
    "август": 8,
    "сен": 9,
    "сент": 9,
    "сентябрь": 9,
    "окт": 10,
    "октябрь": 10,
    "ноя": 11,
    "нояб": 11,
    "ноябрь": 11,
    "дек": 12,
    "декабрь": 12,
}
MONTH_LOOKUP = {**MONTHS, **MONTH_ALIASES}
_MONTH_PATTERN = "|".join(
    sorted(MONTH_LOOKUP, key=len, reverse=True)
)
_DAY_PATTERN = r"(?:0?[1-9]|[12]\d|3[01])"
_NUM_MONTH_PATTERN = r"(?:0?[1-9]|1[0-2])"

DATE_TOKEN_RE = re.compile(
    rf"(?P<day>{_DAY_PATTERN})\s*"
    rf"(?:[./]\s*(?P<num_month>{_NUM_MONTH_PATTERN})(?!\d)"
    r"(?:\s*[./]\s*(?P<num_year>\d{2,4}))?"
    r"|(?P<name_month>" + _MONTH_PATTERN + r")(?![a-zа-яё])"
    r"(?:\s+(?P<name_year>\d{4}))?)",
    re.IGNORECASE,
)
ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
ISO_IN_TEXT_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DAY_RANGE_MONTH_RE = re.compile(
    rf"(?P<start_day>{_DAY_PATTERN})\s*[-–—]\s*"
    rf"(?P<end_day>{_DAY_PATTERN})\s+"
    r"(?P<month>" + _MONTH_PATTERN + r")"
    r"(?:\s+(?P<year>\d{4}))?",
    re.IGNORECASE,
)

MAX_DURATION = timedelta(days=366 * 2)
MAX_START_AGE = timedelta(days=366)
MAX_START_AHEAD = timedelta(days=366 * 3)
MAX_END_AHEAD = timedelta(days=366 * 5)

VISION_TIMEOUT_SECONDS = 180

GENERIC_TITLES = {
    "без названия",
    "untitled",
    "выставка",
    "афиша",
    "poster",
    "exhibition",
    "abstract painting",
    "unknown artist",
}

ORG_RE = re.compile(
    r"(?i)("
    r"\bгалере[яию]|\bмузе[йя]|\bфонд\w*|\bцентр\w*|\bкомитет\w*|"
    r"\bминистерств\w*|\bадминистрац\w*|\bправительств\w*|\bдепартамент\w*|"
    r"\bсоюз\w*|\bакадеми\w*|\bинститут\w*|\bуниверситет\w*|\bшкол\w*|"
    r"\bмастерск\w*|\bтеатр\w*|\bбиблиотек\w*|\bкультур\w*|\bпространств\w*|"
    r"\bстуди\w*|\bклуб\w*|\bобъединен\w*|\bассоциац\w*|\bпалат\w*|"
    r"\bуправлен\w*|\bмэри\w*|\bгород\w*|\bрайон\w*|\bобласт\w*|"
    r"\bобщество\w*|\bбюро\b|\bкомпан\w*|\bгрупп\w*|\bооо\b|\bано\b|"
    r"\bгбу\w*|\bгбук\w*|\bфгбу\w*|\bросси\w*|\bсанкт-петербург\w*"
    r")"
)

ORG_TOKEN_RE = re.compile(
    r"(?i)^(галере[яию]|музе[йя]|фонд\w*|центр\w*|комитет\w*|министерств\w*|"
    r"администрац\w*|правительств\w*|департамент\w*|союз\w*|академи\w*|"
    r"институт\w*|университет\w*|школ\w*|мастерск\w*|театр\w*|библиотек\w*|"
    r"культур\w*|пространств\w*|студи\w*|клуб\w*|объединен\w*|ассоциац\w*|"
    r"палат\w*|управлен\w*|мэри\w*|город\w*|район\w*|област\w*|общество\w*|"
    r"бюро|компан\w*|групп\w*|ооо|ано|гбу\w*|гбук\w*|фгбу\w*|росси\w*|"
    r"санкт-петербург\w*)$"
)


def _as_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    return value


def _as_datetime(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    return datetime.combine(value, time.min)


def _make_date(year: int, month: int, day: int):
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _infer_year(
    day: int,
    month: int,
    published: date,
    is_end: bool,
    start_date: date | None,
):
    if is_end and start_date:
        candidates = [
            candidate
            for candidate in (
                _make_date(start_date.year, month, day),
                _make_date(start_date.year + 1, month, day),
            )
            if candidate is not None and candidate >= start_date
        ]
        if candidates:
            return min(
                candidates,
                key=lambda candidate: abs((candidate - start_date).days),
            ).year

    candidates = [
        candidate
        for offset in range(-2, 3)
        if (
            candidate := _make_date(published.year + offset, month, day)
        ) is not None
    ]
    return min(
        candidates,
        key=lambda candidate: abs((candidate - published).days),
    ).year


def _parse_token(match: re.Match, published: date, is_end: bool, start_date=None):
    day = int(match.group("day"))
    month_name = match.group("name_month")
    month = (
        MONTH_LOOKUP[month_name.lower()]
        if month_name
        else int(match.group("num_month"))
    )
    year_text = match.group("name_year") or match.group("num_year")
    if year_text:
        year = int(year_text)
        if year < 100:
            year += 2000
    else:
        year = _infer_year(day, month, published, is_end, start_date)
    return _make_date(year, month, day)


def _parse_date_value(value, published: date, is_end: bool = False, start_date=None):
    """Парсит дату из ISO/ДД.ММ.ГГГГ/«25 декабря 2026»."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text_value = str(value).strip()
    if not text_value or text_value.lower() in {"null", "none", "n/a", "не указано"}:
        return None

    iso_match = ISO_RE.match(text_value)
    if iso_match:
        return _make_date(
            int(iso_match.group(1)),
            int(iso_match.group(2)),
            int(iso_match.group(3)),
        )

    match = DATE_TOKEN_RE.search(text_value)
    if match:
        return _parse_token(match, published, is_end, start_date)
    return None


def _normalize_dates_text(text_value: str) -> str:
    """Переводит ISO-даты внутри текста в привычный ДД.ММ.ГГГГ."""
    return ISO_IN_TEXT_RE.sub(r"\3.\2.\1", text_value)


def _date_in_text(value: date, text_value: str) -> bool:
    """Проверяет, что день и месяц даты действительно есть в распознанном тексте."""
    text_lower = _normalize_dates_text(text_value).lower()
    month_names = sorted(
        {
            name
            for name, number in MONTH_LOOKUP.items()
            if number == value.month
        },
        key=len,
        reverse=True,
    )
    month_alt = "|".join(month_names)
    patterns = [
        rf"\b0?{value.day}\s*[./]\s*0?{value.month}\b",
        rf"\b0?{value.day}\s*(?:{month_alt})\b",
    ]
    return any(re.search(pattern, text_lower) for pattern in patterns)


def _parse_dates_text(text_value: str, published: date):
    """Fallback: достаёт даты из текста вроде «с 20 декабря по 25 января»."""
    if not text_value:
        return None, None

    normalized = _normalize_dates_text(text_value)

    # «10–20 октября 2026»: месяц указан один раз на весь диапазон.
    range_match = DAY_RANGE_MONTH_RE.search(normalized)
    if range_match:
        month = MONTH_LOOKUP[range_match.group("month").lower()]
        day_start = int(range_match.group("start_day"))
        day_end = int(range_match.group("end_day"))
        year_text = range_match.group("year")
        if year_text:
            year = int(year_text)
        else:
            year = _infer_year(day_start, month, published, False, None)
        start = _make_date(year, month, day_start)
        end = _make_date(year, month, day_end)
        if start and end and end < start:
            end = _make_date(year + 1, month, day_end)
        return start, end

    matches = list(DATE_TOKEN_RE.finditer(normalized))
    if not matches:
        return None, None

    first = _parse_token(matches[0], published, is_end=False)
    if len(matches) >= 2:
        # Берём первую и последнюю валидные даты: на афишах бывают списки
        # «25 дек ... 26,27 дек ... 1,2,3 янв» — диапазон от первой до
        # последней, год конца выводится от даты начала.
        first = None
        first_index = None
        for index, match in enumerate(matches):
            candidate = _parse_token(match, published, is_end=False)
            if candidate is not None:
                first = candidate
                first_index = index
                break
        if first is None:
            return None, None
        for match in reversed(matches[first_index + 1 :]):
            candidate = _parse_token(
                match, published, is_end=True, start_date=first
            )
            if candidate is not None and candidate >= first:
                return first, candidate
        prefix = normalized[: matches[first_index].start()].lower()
        if "до" in prefix or "по" in prefix:
            return None, first
        if "с" in prefix:
            return first, None
        return None, None

    if first is None:
        return None, None
    prefix = normalized[: matches[0].start()].lower()
    if "до" in prefix or "по" in prefix:
        return None, _parse_token(matches[0], published, is_end=True)
    if "с" in prefix:
        return first, None
    return None, None


def _parse_unlabeled_single_date(text_value: str, published: date):
    """Единственная дата в тексте без «с»/«до»/«по» — год считаем сами."""
    normalized = _normalize_dates_text(text_value or "")
    if DAY_RANGE_MONTH_RE.search(normalized):
        return None
    matches = list(DATE_TOKEN_RE.finditer(normalized))
    if len(matches) != 1:
        return None
    prefix = normalized[: matches[0].start()].lower()
    if re.search(r"\b(с|со|до|по)\b", prefix):
        return None
    return _parse_token(matches[0], published, is_end=False)


def _is_adequate(
    start: date | None,
    end: date | None,
    published: date,
    confidence: float,
    multiple_events: bool,
    min_confidence: float,
) -> bool:
    if multiple_events or confidence < min_confidence:
        return False
    if start is None and end is None:
        return False
    if start and end and end < start:
        return False
    if start and end and end - start > MAX_DURATION:
        return False
    if start:
        if start < published - MAX_START_AGE:
            return False
        if start > published + MAX_START_AHEAD:
            return False
    if end and end > published + MAX_END_AHEAD:
        return False
    return True


def _normalize_match(value: str) -> str:
    value = (value or "").casefold().replace("ё", "е")
    value = re.sub(r"[^\w]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _confirmed_in_text(value: str, recognized: str) -> tuple[bool, dict]:
    """Проверяет, что значение действительно есть в распознанном тексте."""
    value_norm = _normalize_match(value)
    recognized_norm = _normalize_match(recognized)
    if not value_norm or len(value_norm) < 3 or not recognized_norm:
        return False, {"reason": "empty_or_short", "value_norm": value_norm}
    if value_norm in recognized_norm:
        return True, {"reason": "exact_substring"}

    tokens = [
        token for token in value_norm.split() if len(token) >= 3 or token.isdigit()
    ]
    if not tokens:
        return False, {"reason": "no_tokens"}
    matched = [token for token in tokens if token in recognized_norm]
    ratio = len(matched) / len(tokens)
    enough = (
        (len(tokens) >= 2 and ratio >= 0.8)
        or (len(tokens) == 1 and len(tokens[0]) >= 4 and bool(matched))
    )
    return enough, {
        "reason": "token_overlap" if enough else "not_confirmed",
        "tokens": tokens,
        "matched": matched,
        "ratio": round(ratio, 2),
    }


def _is_generic_title(title: str) -> bool:
    return _normalize_match(title) in GENERIC_TITLES


def _clean_author(author: str) -> str:
    author = (author or "").strip(" \t\r\n«»\"'")
    author = re.sub(
        r"^(?:автор|художник|artist|author)\s*[:\-—]\s*",
        "",
        author,
        flags=re.IGNORECASE,
    )
    return author.strip()


def _is_organization(author: str) -> bool:
    return bool(ORG_RE.search(author or ""))


def _author_has_org_context(author: str, recognized: str) -> bool:
    """Автор стоит в названии организации/площадки (напр. «Мастерская N»)."""
    author_tokens = [t for t in _normalize_match(author).split() if len(t) >= 3]
    recognized_tokens = _normalize_match(recognized).split()
    if not author_tokens:
        return False
    stems = {token[:5] for token in author_tokens}
    for index, token in enumerate(recognized_tokens):
        if not any(token.startswith(stem) for stem in stems):
            continue
        window = recognized_tokens[max(0, index - 2) : index + 3]
        if any(other != token and ORG_TOKEN_RE.match(other) for other in window):
            return True
    return False


def _build_prompt(title: str, published: datetime | None) -> str:
    published_text = (
        published.strftime("%Y-%m-%d") if published else "неизвестна"
    )
    return f"""
Ты читаешь афишу художественной выставки или культурного события.
Сначала распознай весь текст на изображении, затем извлеки поля строго из
распознанного текста.

Контекст:
- Заголовок поста: {title[:300]}
- Дата публикации поста: {published_text}

Верни ТОЛЬКО валидный JSON такого вида:
{{
  "recognized_text": "",
  "title": "",
  "author": "",
  "dates_text": "",
  "is_event_poster": true,
  "multiple_events": false,
  "confidence": 0.0
}}

Правила:
1. recognized_text — дословно весь читаемый текст с изображения, сохраняя
   порядок строк. Не пересказывай, не переводи и не добавляй то, чего нет
   на картинке.
2. title — название выставки/события. Значение должно быть дословной
   подстрокой recognized_text, без кавычек. Если подтвердить нельзя —
   пустая строка.
3. author — имя художника/автора/группы художников. Значение должно быть
   дословной подстрокой recognized_text. Не указывай организации, музеи,
   галереи, фонды, комитеты, школы и площадки. Если автора нет или
   подтвердить нельзя — пустая строка.
4. dates_text — строка с датами дословно, как напечатано на афише. Значение
   должно быть дословной подстрокой recognized_text. Если дат нет —
   пустая строка.
5. is_event_poster=false только если это точно не афиша события (например,
   фотография работы без текста). Наличие подтверждённого title важнее
   этого флага.
6. multiple_events=true, если на афише несколько разных событий.
7. confidence — уверенность в распознавании текста 0..1.
8. Не придумывай данные. Год не добавляй, если его нет на афише.
""".strip()



def _build_compact_prompt(title: str, published: datetime | None) -> str:
    published_text = (
        published.strftime("%Y-%m-%d") if published else "неизвестна"
    )
    return f"""
Ты читаешь афишу выставки. Верни ТОЛЬКО валидный JSON:
{{
  "recognized_text": "",
  "title": "",
  "author": "",
  "dates_text": "",
  "is_event_poster": true,
  "multiple_events": false,
  "confidence": 0.0
}}

Контекст:
- Заголовок поста: {title[:200]}
- Дата публикации поста: {published_text}

Правила:
- recognized_text — только крупные читаемые строки (название, авторы, даты,
  площадка), не более 400 символов. Не переписывай мелкий текст и не
  повторяй слова.
- title/author/dates_text — дословные подстроки recognized_text. Если
  подтвердить нельзя — пустая строка.
- author — только имена художников, не организации и не площадки.
- Не придумывай данные.
""".strip()


def _call_vision(client, model_name: str, prompt: str, jpeg: bytes, num_predict: int):
    response = client.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [jpeg],
            }
        ],
        format="json",
        options={"temperature": 0, "num_predict": num_predict},
    )
    extracted = _load_json(response["message"]["content"])
    if not isinstance(extracted, dict):
        raise ValueError("vision-модель вернула не JSON-объект")
    return extracted


def _load_rows(
    limit: int | None,
    pool_only: bool,
    retry_errors: bool,
    event_ids: list[int] | None = None,
    include_sites: bool = False,
):
    where = [
        "image_url IS NOT NULL",
        "image_url <> ''",
    ]
    if not include_sites:
        # По умолчанию только VK-посты: на сайтах галерей обложка часто
        # является изображением работы, а не афишей с текстом.
        # --include-sites снимает это ограничение (например, --ids ...).
        where.append("source = 'vk'")
    params = {}
    if retry_errors:
        where.append("image_dates_error IS NOT NULL")
    else:
        where.append("image_dates_processed_at IS NULL")

    if event_ids:
        where.append("id = ANY(:event_ids)")
        params["event_ids"] = list(event_ids)

    if pool_only:
        where.append(
            "("
            "start_date >= CURRENT_DATE "
            "OR COALESCE(end_date, start_date + INTERVAL '1 month') >= CURRENT_DATE"
            ")"
        )
        where.append(
            "(end_date IS NULL OR end_date <= start_date + INTERVAL '2 years')"
        )

    sql = f"""
        SELECT id, source, title, image_url, start_date, end_date,
               published_at, created_at,
               COALESCE(published_at, created_at) AS effective_published_at
        FROM events
        WHERE {' AND '.join(where)}
        ORDER BY id
    """
    if limit is not None:
        sql += " LIMIT :limit"
        params["limit"] = limit

    with engine.connect() as conn:
        return conn.execute(text(sql), params).mappings().all()


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "да"}
    return default


def _as_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return default


def _load_json(content: str) -> dict:
    """Парсит JSON-ответ модели, снимая возможные code fences."""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _extract_from_image(row, model_name: str, min_confidence: float):
    published = _as_date(row["effective_published_at"]) or date.today()
    prompt = _build_prompt(row["title"] or "", row["effective_published_at"])

    data = download_image(
        prepare_image_url(row["image_url"], VISION_DOWNLOAD_MAX_SIDE)
    )
    image = prepare_image(data, max_side=1280)
    jpeg = image_to_jpeg(image, quality=85)

    client = ollama.Client(timeout=VISION_TIMEOUT_SECONDS)
    try:
        try:
            extracted = _call_vision(client, model_name, prompt, jpeg, 1200)
        except (json.JSONDecodeError, ollama.ResponseError):
            # Модель может зациклиться на мелком тексте и не закрыть JSON.
            # Повторяем с компактным промптом и лимитом длины.
            compact_prompt = _build_compact_prompt(
                row["title"] or "", row["effective_published_at"]
            )
            extracted = _call_vision(client, model_name, compact_prompt, jpeg, 500)
    finally:
        client.close()

    recognized = str(extracted.get("recognized_text") or "").strip()
    raw_title = str(extracted.get("title") or "").strip().strip("«»\"'")
    raw_author = _clean_author(str(extracted.get("author") or ""))
    dates_text = str(extracted.get("dates_text") or "").strip()
    confidence = max(0.0, min(1.0, _as_float(extracted.get("confidence"), 0.0)))
    multiple_events = _as_bool(extracted.get("multiple_events"))
    is_event_poster = _as_bool(extracted.get("is_event_poster"), default=True)

    # title/author принимаем только как дословные подстроки recognized_text.
    title_ok, title_meta = _confirmed_in_text(raw_title, recognized)
    if _is_generic_title(raw_title):
        title_ok = False
        title_meta["generic"] = True

    author_org = _is_organization(raw_author)
    author_org_context = _author_has_org_context(raw_author, recognized)
    author_confirmed, author_meta = _confirmed_in_text(raw_author, recognized)
    author_ok = (
        bool(raw_author)
        and author_confirmed
        and not author_org
        and not author_org_context
    )

    # Даты парсим детерминированно из dates_text с якорем published_at.
    # Применяем только те даты, день и месяц которых реально есть в
    # recognized_text; иначе существующие даты не трогаем.
    start = end = None
    date_source = None
    if dates_text:
        parsed_start, parsed_end = _parse_dates_text(dates_text, published)
        if parsed_start or parsed_end:
            start, end = parsed_start, parsed_end
            date_source = "dates_text_range"
        else:
            unlabeled = _parse_unlabeled_single_date(dates_text, published)
            if unlabeled is not None:
                start = unlabeled
                date_source = "dates_text_single"

    start_confirmed = bool(start and _date_in_text(start, recognized))
    end_confirmed = bool(end and _date_in_text(end, recognized))
    if not start_confirmed:
        start = None
    if not end_confirmed:
        end = None
    if start is None and end is None:
        date_source = None

    # is_event_poster=false не единственный блокер: подтверждённое название
    # уже означает, что перед нами афиша события.
    poster_confirmed = is_event_poster or title_ok
    adequate = poster_confirmed and _is_adequate(
        start,
        end,
        published,
        confidence,
        multiple_events,
        min_confidence,
    )
    return {
        "start": start,
        "end": end,
        "dates_text": dates_text[:1000] or None,
        "confidence": confidence,
        "multiple_events": multiple_events,
        "is_event_poster": is_event_poster,
        "poster_confirmed": poster_confirmed,
        "title": raw_title if title_ok else None,
        "title_meta": title_meta,
        "author": raw_author if author_ok else None,
        "author_meta": author_meta,
        "author_org_rejected": author_org or author_org_context,
        "start_confirmed": start_confirmed,
        "end_confirmed": end_confirmed,
        "date_source": date_source,
        "recognized_text": recognized,
        "adequate": adequate,
        "raw": extracted,
    }



def _save_result(row, result, apply_dates: bool):
    current_start = _as_date(row["start_date"])
    current_end = _as_date(row["end_date"])
    new_start = result["start"] if apply_dates else None
    new_end = result["end"] if apply_dates else None

    # Не ломаем существующий диапазон, если с картинки пришла только одна дата.
    if new_start and not new_end and current_end and new_start > current_end:
        new_start = None
    if new_end and not new_start and current_start and new_end < current_start:
        new_end = None

    # image_start_date/image_end_date — только проверенные и пригодные даты:
    # по их наличию llm_enricher понимает, что подсказка с афиши надёжна.
    stored_start = new_start if apply_dates else None
    stored_end = new_end if apply_dates else None

    set_parts = [
        "image_title = :image_title",
        "image_author = :image_author",
        "image_start_date = :image_start",
        "image_end_date = :image_end",
        "image_dates_text = :dates_text",
        "image_dates_confidence = :confidence",
        "image_dates_processed_at = CURRENT_TIMESTAMP",
        "image_dates_error = NULL",
    ]
    params = {
        "id": row["id"],
        "image_title": result["title"],
        "image_author": result["author"],
        "image_start": _as_datetime(stored_start),
        "image_end": _as_datetime(stored_end),
        "dates_text": result["dates_text"],
        "confidence": result["confidence"],
    }

    start_changed = bool(new_start and new_start != current_start)
    end_changed = bool(new_end and new_end != current_end)
    if start_changed:
        set_parts.append("start_date = :new_start")
        params["new_start"] = _as_datetime(new_start)
    if end_changed:
        set_parts.append("end_date = :new_end")
        params["new_end"] = _as_datetime(new_end)

    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE events SET " + ", ".join(set_parts) + " WHERE id = :id"
            ),
            params,
        )
    return new_start, new_end, start_changed, end_changed


def _save_error(event_id: int, error: Exception | str) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE events SET "
                "image_dates_processed_at = CURRENT_TIMESTAMP, "
                "image_dates_error = :error "
                "WHERE id = :id"
            ),
            {"id": event_id, "error": str(error)[:1000]},
        )


def process(
    limit: int | None = None,
    pool_only: bool = False,
    retry_errors: bool = False,
    dry_run: bool = False,
    model_name: str = VISION_MODEL_NAME,
    min_confidence: float = IMAGE_DATES_MIN_CONFIDENCE,
    event_ids: list[int] | None = None,
    include_sites: bool = False,
):
    rows = _load_rows(
        limit=limit,
        pool_only=pool_only,
        retry_errors=retry_errors,
        event_ids=event_ids,
        include_sites=include_sites,
    )
    total = len(rows)
    print(f"Афиш для обработки: {total} (модель: {model_name})")
    if not total:
        return

    stats = {
        "title_confirmed": 0,
        "author_confirmed": 0,
        "dates_confirmed": 0,
        "rows_with_date_changes": 0,
        "fields_changed": 0,
        "errors": 0,
    }
    for index, row in enumerate(rows, start=1):
        try:
            result = _extract_from_image(row, model_name, min_confidence)
            current_start = _as_date(row["start_date"])
            current_end = _as_date(row["end_date"])
            if result["title"]:
                stats["title_confirmed"] += 1
            if result["author"]:
                stats["author_confirmed"] += 1
            if result["start"] or result["end"]:
                stats["dates_confirmed"] += 1

            print(
                f"[{index}/{total}] id={row['id']} "
                f"title={result['title']!r} author={result['author']!r} "
                f"dates={result['start']}..{result['end']} "
                f"confirmed={result['start_confirmed']}/{result['end_confirmed']} "
                f"conf={result['confidence']:.2f} "
                f"poster={result['poster_confirmed']} "
                f"adequate={result['adequate']} "
                f"db={current_start}..{current_end}"
            )
            if result["author_org_rejected"]:
                print("    author отклонён: организация/площадка")
            if dry_run:
                continue
            if result["adequate"]:
                new_start, new_end, start_changed, end_changed = _save_result(
                    row, result, apply_dates=True
                )
                if start_changed or end_changed:
                    stats["rows_with_date_changes"] += 1
                    stats["fields_changed"] += int(start_changed) + int(end_changed)
                    print(
                        f"    обновлено: {current_start}..{current_end} -> "
                        f"{new_start or current_start}..{new_end or current_end}"
                    )
            else:
                _save_result(row, result, apply_dates=False)
        except Exception as exc:
            stats["errors"] += 1
            if not dry_run:
                _save_error(row["id"], exc)
            print(f"[{index}/{total}] id={row['id']}: ошибка: {exc}")

    print(
        "Готово: "
        f"title подтверждено {stats['title_confirmed']}, "
        f"author подтверждено {stats['author_confirmed']}, "
        f"дат подтверждено {stats['dates_confirmed']}, "
        f"строк с изменением дат {stats['rows_with_date_changes']} "
        f"(полей {stats['fields_changed']}), "
        f"ошибок {stats['errors']}."
    )


def main():
    parser = argparse.ArgumentParser(description="Даты выставок с афиш (vision-модель)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pool-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--ids",
        default=None,
        help="Обработать конкретные id через запятую (например, 1,2,3)",
    )
    parser.add_argument(
        "--include-sites",
        action="store_true",
        help="Обрабатывать и сайты галерей (не только source='vk')",
    )
    parser.add_argument("--model", default=VISION_MODEL_NAME)
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=IMAGE_DATES_MIN_CONFIDENCE,
    )
    args = parser.parse_args()

    event_ids = None
    if args.ids:
        event_ids = [
            int(value.strip())
            for value in re.split(r"[\s,]+", args.ids)
            if value.strip()
        ]

    try:
        process(
            limit=args.limit,
            pool_only=args.pool_only,
            retry_errors=args.retry_errors,
            dry_run=args.dry_run,
            model_name=args.model,
            min_confidence=args.min_confidence,
            event_ids=event_ids,
            include_sites=args.include_sites,
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        sys.exit(130)


if __name__ == "__main__":
    main()
