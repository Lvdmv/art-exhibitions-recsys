from datetime import date, datetime
from typing import Optional, Tuple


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
