"""Стадия 1: Retrieval — отбор актуального пула событий + бейзлайн по дате.

Используется перед ранжированием (CatBoost / content-based):
    pool = retrieve_candidates(limit=50)
    baseline_top = baseline_rank(pool, limit=10)

Правило актуальности: событие в пуле, если
    start_date >= сегодня  ИЛИ  end_date >= сегодня,
а если end_date не известна — считаем, что выставка идёт
ещё месяц, т.е. end_date = start_date + 1 month.
"""

import calendar
from datetime import date, datetime, time
from typing import Optional, Sequence

from sqlalchemy import text

from src.database.db import engine

DEFAULT_POOL_SIZE = 50

# Событие без даты окончания считаем идущим ещё месяц
ASSUMED_DURATION_SQL = "INTERVAL '1 month'"

# Санити-фильтр для явно битых дат (например, опечатка в годе)
MAX_EVENT_DURATION_SQL = "INTERVAL '2 years'"


def _build_pool_sql(with_limit: bool) -> str:
    limit_clause = "\n    LIMIT :limit" if with_limit else ""
    return f"""
    SELECT id, title, url, summary, category, city,
           start_date, end_date, image_url, source, source_id,
           COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) AS effective_end_date
    FROM events
    WHERE (
        start_date >= :today
        OR COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) >= :today
    )
      AND (
        end_date IS NULL
        OR end_date <= start_date + {MAX_EVENT_DURATION_SQL}
      )
    ORDER BY GREATEST(COALESCE(start_date, end_date), :today) ASC,
             COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) ASC,
             id ASC{limit_clause}
"""


POOL_SQL = text(_build_pool_sql(with_limit=True))
POOL_ALL_SQL = text(_build_pool_sql(with_limit=False))


def retrieve_candidates(
    limit: Optional[int] = DEFAULT_POOL_SIZE,
    today: Optional[date] = None,
):
    """Возвращает пул актуальных событий (ещё не закончившихся).

    - start_date >= сегодня -> событие ещё не началось;
    - end_date >= сегодня -> событие идёт;
    - end_date IS NULL -> считаем end_date = start_date + 1 month;
    - end_date > start_date + 2 года -> отбрасываем как битую дату.

    Порядок: сначала идущие сейчас (по дате окончания — раньше закончится
    выше), затем предстоящие по дате начала. Колонка effective_end_date —
    дата окончания с учётом допущения «+1 месяц».
    limit=None — вернуть весь актуальный пул без ограничения.
    """
    today = today or date.today()
    today_dt = datetime.combine(today, time.min)

    with engine.connect() as conn:
        if limit is None:
            return conn.execute(POOL_ALL_SQL, {"today": today_dt}).mappings().all()
        return conn.execute(
            POOL_SQL, {"today": today_dt, "limit": limit}
        ).mappings().all()


def add_month(value: datetime) -> datetime:
    """Прибавляет ровно один календарный месяц (как INTERVAL '1 month' в PG)."""
    month = value.month + 1
    year = value.year + (month - 1) // 12
    month = (month - 1) % 12 + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def effective_end_date(event) -> Optional[datetime]:
    """Дата окончания: end_date, иначе start_date + 1 month, иначе None."""
    end = event["end_date"]
    if end is not None:
        return end
    start = event["start_date"]
    if start is None:
        return None
    return add_month(start)


def baseline_rank(
    events: Sequence,
    limit: Optional[int] = None,
    today: Optional[date] = None,
):
    """Бейзлайн: сортировка пула «самые ближайшие первыми».

    Ключ: max(start_date, сегодня) — идущие выставки не проваливаются вниз
    из-за старой даты начала; при равенстве — по effective_end_date
    (что раньше закончится, то выше), затем по id. Работает и с dict,
    и с RowMapping из retrieve_candidates().
    """
    today = today or date.today()
    today_dt = datetime.combine(today, time.min)

    def sort_key(event):
        start = event["start_date"]
        end = effective_end_date(event)
        anchor = max(start, today_dt) if start is not None else (end or datetime.max)
        return (anchor, end or datetime.max, event["id"])

    ranked = sorted(events, key=sort_key)
    return ranked[:limit] if limit is not None else ranked
