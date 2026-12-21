"""Извлечение дат выставки с афиши через локальную vision-модель Ollama.

Запуск (сначала актуальный пул):
    python -m src.image_dates --pool-only --limit 75
    python -m src.image_dates --pool-only --limit 75 --dry-run

Даты применяются к start_date/end_date только если они прошли проверку
(валидный диапазон, разумные годы, достаточная уверенность модели).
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

DATE_TOKEN_RE = re.compile(
    r"(?P<day>\d{1,2})\s*"
    r"(?:[./]\s*(?P<num_month>\d{1,2})(?:\s*[./]\s*(?P<num_year>\d{2,4}))?"
    r"|(?P<name_month>"
    + "|".join(MONTHS)
    + r")(?:\s+(?P<name_year>\d{4}))?)",
    re.IGNORECASE,
)
ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
ISO_IN_TEXT_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DAY_RANGE_MONTH_RE = re.compile(
    r"(?P<start_day>\d{1,2})\s*[-–—]\s*(?P<end_day>\d{1,2})\s+"
    r"(?P<month>" + "|".join(MONTHS) + r")"
    r"(?:\s+(?P<year>\d{4}))?",
    re.IGNORECASE,
)

MAX_DURATION = timedelta(days=366 * 2)
MAX_START_AGE = timedelta(days=366)
MAX_START_AHEAD = timedelta(days=366 * 3)
MAX_END_AHEAD = timedelta(days=366 * 5)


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
    month = MONTHS[month_name.lower()] if month_name else int(match.group("num_month"))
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
    month_name = next(
        name for name, number in MONTHS.items() if number == value.month
    )
    patterns = [
        rf"\b0?{value.day}\s*[./]\s*0?{value.month}\b",
        rf"\b0?{value.day}\s+{month_name}\b",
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
        month = MONTHS[range_match.group("month").lower()]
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
        second = _parse_token(
            matches[1], published, is_end=True, start_date=first
        )
        return first, second

    prefix = normalized[: matches[0].start()].lower()
    if "до" in prefix or "по" in prefix:
        return None, _parse_token(matches[0], published, is_end=True)
    if "с" in prefix:
        return _parse_token(matches[0], published, is_end=False), None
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


def _build_prompt(title: str, published: datetime | None) -> str:
    published_text = (
        published.strftime("%Y-%m-%d") if published else "неизвестна"
    )
    return f"""
Ты читаешь афишу выставки. На изображении могут быть даты начала и окончания.

Контекст:
- Заголовок поста: {title[:300]}
- Дата публикации поста: {published_text}

Верни ТОЛЬКО валидный JSON такого вида:
{{
  "is_event_poster": true,
  "multiple_events": false,
  "start_date": null,
  "end_date": null,
  "dates_text": "",
  "confidence": 0.0
}}

Правила:
- start_date и end_date — даты в формате YYYY-MM-DD или null.
- dates_text — дословно строка с датами так, как она напечатана на афише; если дат нет — пустая строка.
- Бери даты именно выставки, а не дату открытия (вернисажа), лекции или мастер-класса.
- Если на афише диапазон дат — start_date = первая дата, end_date = последняя.
- Если указана только дата окончания — start_date=null, end_date = эта дата.
- Если указана только дата начала — start_date = эта дата, end_date=null.
- Если год на афише не указан, определи его по дате публикации поста.
- Если на афише несколько событий или даты нечитаемы — multiple_events=true.
- confidence: 0.0–1.0, насколько ты уверен в датах; если дат на афише нет — 0.
- Не придумывай даты: бери только то, что реально написано на изображении.
""".strip()


def _load_rows(limit: int | None, pool_only: bool, retry_errors: bool):
    where = [
        "image_url IS NOT NULL",
        "image_url <> ''",
    ]
    if retry_errors:
        where.append("image_dates_error IS NOT NULL")
    else:
        where.append("image_dates_processed_at IS NULL")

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
        SELECT id, title, image_url, start_date, end_date,
               published_at, created_at,
               COALESCE(published_at, created_at) AS effective_published_at
        FROM events
        WHERE {' AND '.join(where)}
        ORDER BY id
    """
    params = {}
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

    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [jpeg],
            }
        ],
        format="json",
        options={"temperature": 0, "num_predict": 300},
    )
    content = response["message"]["content"]
    extracted = _load_json(content)

    confidence = _as_float(extracted.get("confidence"), 0.0)
    confidence = max(0.0, min(1.0, confidence))
    multiple_events = _as_bool(extracted.get("multiple_events"))
    is_event_poster = _as_bool(extracted.get("is_event_poster"), default=True)
    dates_text = str(extracted.get("dates_text") or "").strip()

    start = _parse_date_value(extracted.get("start_date"), published, is_end=False)
    end = _parse_date_value(
        extracted.get("end_date"), published, is_end=True, start_date=start
    )

    # Текст с афиши надёжнее ISO-полей модели: если в нём есть даты,
    # берём их, а не потенциально выдуманные моделью значения.
    text_start, text_end = _parse_dates_text(dates_text, published)
    if text_start or text_end:
        start, end = text_start, text_end
    elif dates_text:
        unlabeled = _parse_unlabeled_single_date(dates_text, published)
        if unlabeled is not None:
            # Роль (начало/конец) берём из ответа модели, но дату и год
            # считаем сами по дате публикации.
            if end is not None and start is None:
                start, end = None, unlabeled
            else:
                start, end = unlabeled, None
        else:
            # Модель вернула ISO, но в распознанном тексте таких дат нет — не доверяем.
            if start and not _date_in_text(start, dates_text):
                start = None
            if end and not _date_in_text(end, dates_text):
                end = None
    else:
        # Нет распознанного текста с датами — не доверяем и полям start/end.
        start = None
        end = None

    adequate = is_event_poster and _is_adequate(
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
        "adequate": adequate,
        "raw": extracted,
    }


def _save_result(row, result, apply_dates: bool) -> tuple[date | None, date | None]:
    current_start = _as_date(row["start_date"])
    current_end = _as_date(row["end_date"])
    new_start = result["start"] if apply_dates else None
    new_end = result["end"] if apply_dates else None

    # Не ломаем существующий диапазон, если с картинки пришла только одна дата.
    if new_start and not new_end and current_end and new_start > current_end:
        new_start = None
    if new_end and not new_start and current_start and new_end < current_start:
        new_end = None

    set_parts = [
        "image_start_date = :image_start",
        "image_end_date = :image_end",
        "image_dates_text = :dates_text",
        "image_dates_confidence = :confidence",
        "image_dates_processed_at = CURRENT_TIMESTAMP",
        "image_dates_error = NULL",
    ]
    params = {
        "id": row["id"],
        "image_start": _as_datetime(result["start"]),
        "image_end": _as_datetime(result["end"]),
        "dates_text": result["dates_text"],
        "confidence": result["confidence"],
    }

    if new_start and new_start != current_start:
        set_parts.append("start_date = :new_start")
        params["new_start"] = _as_datetime(new_start)
    if new_end and new_end != current_end:
        set_parts.append("end_date = :new_end")
        params["new_end"] = _as_datetime(new_end)

    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE events SET " + ", ".join(set_parts) + " WHERE id = :id"
            ),
            params,
        )
    return new_start, new_end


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
):
    rows = _load_rows(limit=limit, pool_only=pool_only, retry_errors=retry_errors)
    total = len(rows)
    print(f"Афиш для обработки: {total} (модель: {model_name})")
    if not total:
        return

    applied = 0
    errors = 0
    for index, row in enumerate(rows, start=1):
        try:
            result = _extract_from_image(row, model_name, min_confidence)
            current_start = _as_date(row["start_date"])
            current_end = _as_date(row["end_date"])
            print(
                f"[{index}/{total}] id={row['id']} "
                f"image={result['start']}..{result['end']} "
                f"conf={result['confidence']:.2f} "
                f"adequate={result['adequate']} "
                f"db={current_start}..{current_end}"
            )
            if dry_run:
                continue
            if result["adequate"]:
                new_start, new_end = _save_result(row, result, apply_dates=True)
                if new_start or new_end:
                    applied += 1
                    print(
                        f"    обновлено: {current_start}..{current_end} -> "
                        f"{new_start or current_start}..{new_end or current_end}"
                    )
            else:
                _save_result(row, result, apply_dates=False)
        except Exception as exc:
            errors += 1
            if not dry_run:
                _save_error(row["id"], exc)
            print(f"[{index}/{total}] id={row['id']}: ошибка: {exc}")

    print(f"Готово: применено обновлений {applied}, ошибок {errors}.")


def main():
    parser = argparse.ArgumentParser(description="Даты выставок с афиш (vision-модель)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pool-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=VISION_MODEL_NAME)
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=IMAGE_DATES_MIN_CONFIDENCE,
    )
    args = parser.parse_args()

    try:
        process(
            limit=args.limit,
            pool_only=args.pool_only,
            retry_errors=args.retry_errors,
            dry_run=args.dry_run,
            model_name=args.model,
            min_confidence=args.min_confidence,
        )
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        sys.exit(130)


if __name__ == "__main__":
    main()
