import re
from datetime import date, datetime
from typing import Optional, Tuple

# Падежные формы названий месяцев для поиска дат в русском тексте.
_MONTH_PATTERNS = {
    1: r"январ[ьяе]?",
    2: r"феврал[ьяе]?",
    3: r"март[ае]?",
    4: r"апрел[ьяе]?",
    5: r"ма[йяе]",
    6: r"июн[ьяе]?",
    7: r"июл[ьяе]?",
    8: r"август[ае]?",
    9: r"сентябр[ьяе]?",
    10: r"октябр[ьяе]?",
    11: r"ноябр[ьяе]?",
    12: r"декабр[ьяе]?",
}


def _as_datetime(value) -> Optional[datetime]:
    """Приводит date/datetime к datetime; None остаётся None."""
    if value is None:
        return None
    if isinstance(value, datetime):  # datetime — подкласс date, проверяем первым
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    raise TypeError(f"Ожидалась дата или datetime, получено: {type(value).__name__}")


def validate_dates(
    start_date,
    end_date,
    published_at,
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Нормализует даты события.

    Правила:
        1) start_date пустая или start_date < published_at -> start_date = published_at;
        2) end_date < start_date -> end_date = None.

    Возвращает (start_date, end_date). date приводится к datetime (полночь),
    т.к. колонки в БД — TIMESTAMP, а сравнивать date и datetime напрямую нельзя.
    Если published_at = None, правило 1 не применяется.
    """
    start = _as_datetime(start_date)
    end = _as_datetime(end_date)
    published = _as_datetime(published_at)

    if published is not None and (start is None or start < published):
        start = published

    if start is not None and end is not None and end < start:
        end = None

    return start, end


def _as_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def is_date_confirmed(
    text: Optional[str],
    target_date,
    reference_date=None,
    image_date=None,
) -> bool:
    """Подтверждена ли дата источником: текстом поста или датой с афиши.

    Нужна для дат от LLM: модель часто придумывает год (берёт текущий
    или следующий), если в тексте указан только день и месяц. Поэтому
    дата без года принимается только в правдоподобном году относительно
    reference_date (обычно start_date/дата публикации): тот же год, а для
    месяцев раньше месяца reference — следующий год.
    """
    target = _as_date(target_date)
    if target is None:
        return False

    image = _as_date(image_date)
    if image is not None and image == target:
        return True

    text = text or ""
    day, month, year = target.day, target.month, target.year
    month_pattern = _MONTH_PATTERNS.get(month)
    if not month_pattern:
        return False

    # Явные даты с годом: 25.12.2026, 25.12.26, 2026-12-25, 25 декабря 2026
    short_year = year % 100
    explicit_patterns = (
        rf"(?<!\d)0?{day}[./]0?{month}[./](?:{year}|{short_year:02d})(?!\d)",
        rf"(?<!\d){year}-0?{month}-0?{day}(?!\d)",
        rf"(?<!\d)0?{day}(?:-?[а-я]+)?\s+{month_pattern}\s+{year}(?!\d)",
    )
    for pattern in explicit_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True

    reference = _as_date(reference_date)
    if reference is not None:
        plausible_year = reference.year + (1 if month < reference.month else 0)
    else:
        plausible_year = None
    if plausible_year is not None and plausible_year != year:
        return False

    # Даты без года: 25 декабря, 25-го декабря, 25.12 (год проверяется выше).
    no_year_patterns = (
        rf"(?<!\d)0?{day}(?:-?[а-я]+)?\s+{month_pattern}(?!\s*\d{{4}})",
        rf"(?<!\d)0?{day}[./]0?{month}(?![\d./])",
    )
    for pattern in no_year_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True
    return False
