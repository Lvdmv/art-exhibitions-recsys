"""Общие признаки ранкера для обучения и инференса.

Временные признаки считаются относительно опорной даты (cutoff среза при
обучении/оценке или сегодняшняя дата в проде), чтобы не использовать
будущую информацию и не зависеть от момента запуска.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from config import EXPERT_SKIP_PENALTY

DATE_MISSING = float("nan")
ASSUMED_DURATION_DAYS = 30


def to_date(value) -> date | None:
    if value is None:
        return None
    try:
        if value != value:  # NaN / pandas.NaT
            return None
    except Exception:
        pass
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text).date()
        except ValueError:
            return None
    return None


def date_features(start_date, end_date, cutoff_date: date) -> dict:
    """Признаки дат события на момент cutoff_date.

    * days_to_start_at_cutoff — сколько дней от cutoff до начала (может
      быть отрицательным для уже идущих/прошедших событий; NaN без даты);
    * is_active_at_cutoff — событие идёт в день cutoff (start <= cutoff <=
      end; при отсутствии end считаем длительность 30 дней);
    * date_missing_flag — 1, если нет даты начала (days_to_start неизвестен).
    """
    start = to_date(start_date)
    end = to_date(end_date)
    if start is not None:
        days_to_start = float((start - cutoff_date).days)
    else:
        days_to_start = DATE_MISSING
    if start is not None:
        effective_end = end if end is not None else start + timedelta(
            days=ASSUMED_DURATION_DAYS
        )
        is_active = 1 if start <= cutoff_date <= effective_end else 0
    elif end is not None:
        is_active = 1 if end >= cutoff_date else 0
    else:
        is_active = 0
    return {
        "days_to_start_at_cutoff": days_to_start,
        "is_active_at_cutoff": int(is_active),
        "date_missing_flag": 1 if start is None else 0,
    }


def expert_skip_penalty_feature(
    event_id, skipped_ids=None, penalty: float | None = None
) -> float:
    """Штраф экспертного skip как признак (0.25 для известных skip, иначе 0)."""
    if not skipped_ids:
        return 0.0
    try:
        key = int(event_id)
    except (TypeError, ValueError):
        return 0.0
    value = float(EXPERT_SKIP_PENALTY if penalty is None else penalty)
    return value if key in skipped_ids else 0.0
