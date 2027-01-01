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

import config
from config import IMAGE_SIMILARITY_WEIGHT
from src.database.db import engine

DEFAULT_POOL_SIZE = 50

# Событие без даты окончания считаем идущим ещё месяц
ASSUMED_DURATION_SQL = "INTERVAL '1 month'"

# Санити-фильтр для явно битых дат (например, опечатка в годе)
MAX_EVENT_DURATION_SQL = "INTERVAL '2 years'"

# Старые посты с придуманной LLM датой окончания в будущем не должны
# попадать в актуальный пул, даже если end_date ещё не наступил.
MAX_EVENT_AGE_SQL = "INTERVAL '12 months'"

TEXT_SIMILARITY_SQL = "1 - (embedding <=> CAST(:profile AS vector))"
IMAGE_SIMILARITY_SQL = (
    "1 - (image_embedding <=> CAST(:image_profile AS vector))"
)


def profile_similarity(text_profile, image_profile):
    """SQL-выражение сходства события с профилем и параметры для запроса.

    Текстовый (`embedding`) и визуальный (`image_embedding`) профили лежат в
    разных пространствах, поэтому сходства считаются отдельно и смешиваются
    с весом IMAGE_SIMILARITY_WEIGHT. Если у события нет одного из векторов,
    используется доступное сходство; при отсутствии обоих — NULL.
    """
    if text_profile is not None and image_profile is not None:
        weight = IMAGE_SIMILARITY_WEIGHT
        text_sim = f"({TEXT_SIMILARITY_SQL})"
        image_sim = f"({IMAGE_SIMILARITY_SQL})"
        sql = (
            "CASE "
            "WHEN embedding IS NOT NULL AND image_embedding IS NOT NULL "
            f"THEN {1 - weight} * {text_sim} + {weight} * {image_sim} "
            f"WHEN embedding IS NOT NULL THEN {text_sim} "
            f"WHEN image_embedding IS NOT NULL THEN {image_sim} "
            "ELSE NULL END"
        )
        return sql, {"profile": text_profile, "image_profile": image_profile}
    if text_profile is not None:
        return TEXT_SIMILARITY_SQL, {"profile": text_profile}
    if image_profile is not None:
        return IMAGE_SIMILARITY_SQL, {"image_profile": image_profile}
    return "NULL", {}


def _build_pool_sql(with_limit: bool) -> str:
    limit_clause = "\n    LIMIT :limit" if with_limit else ""
    return f"""
    SELECT id, title, url, summary, category, city,
           start_date, end_date, image_url, source, source_id,
           raw_text, published_at, image_start_date, image_end_date,
           image_dates_text, llm_event_type, llm_genre,
           content_type, is_single_event,
           COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) AS effective_end_date
    FROM events
    WHERE (
        start_date >= :today
        OR COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) >= :today
    )
      AND COALESCE(start_date, end_date) >= :today - {MAX_EVENT_AGE_SQL}
      AND (expert_status IS NULL OR expert_status <> 'rejected')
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


def retrieve_collaborative_candidates(
    user_id: int,
    limit: Optional[int] = DEFAULT_POOL_SIZE,
    exclude_ids=(),
    city: Optional[str] = None,
) -> Optional[list[dict]]:
    """Второй источник кандидатов: collaborative (ItemKNN по реальным данным).

    Включён только при COLLAB_ENABLED=True и не менее COLLAB_MIN_REAL_USERS
    (3) реальных пользователей. Синтетические действия (is_synthetic=TRUE)
    игнорируются полностью. Возвращает список словарей::

        {"id": <event_id>, "source": "collaborative",
         "collaborative_score": <float>}

    с ограничениями актуального пула (актуальность, город, не rejected,
    embedding IS NOT NULL, exclude_ids). При выключенном флаге, нехватке
    пользователей или любой ошибке возвращает None (fallback на
    content-based в feed.py).
    """
    if not bool(getattr(config, "COLLAB_ENABLED", False)):
        return None
    try:
        min_users = int(getattr(config, "COLLAB_MIN_REAL_USERS", 3))
        with engine.connect() as conn:
            real_users = int(conn.execute(text("""
                SELECT count(DISTINCT user_id)
                FROM user_interactions
                WHERE is_synthetic = FALSE
            """)).scalar() or 0)
            if real_users < min_users:
                return None
            rows = conn.execute(text("""
                SELECT user_id, event_id, action
                FROM user_interactions
                WHERE is_synthetic = FALSE
                  AND action IN ('like', 'click')
            """)).mappings().all()
        if not rows:
            return None
        positives = {}
        for row in rows:
            uid = int(row["user_id"])
            eid = int(row["event_id"])
            positives.setdefault(uid, {})[eid] = 1.0
        if user_id not in positives:
            return None

        today = datetime.combine(date.today(), time.min)
        exclude_set = {int(i) for i in exclude_ids}
        params = {"today": today, "city": city}
        city_filter = ""
        if city:
            city_filter = (
                "AND (city = :city OR (:city = 'Санкт-Петербург' AND city = 'СПб'))"
            )
        with engine.connect() as conn:
            candidate_ids = [
                int(row)
                for row in conn.execute(text(f"""
                    SELECT id FROM events
                    WHERE embedding IS NOT NULL
                      AND (expert_status IS NULL OR expert_status <> 'rejected')
                      AND (
                          start_date >= :today
                          OR COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) >= :today
                      )
                      AND COALESCE(start_date, end_date) >= :today - {MAX_EVENT_AGE_SQL}
                      AND (
                          end_date IS NULL
                          OR end_date <= start_date + {MAX_EVENT_DURATION_SQL}
                      )
                      {city_filter}
                """), params).scalars().all()
            ]
        if not candidate_ids:
            return None
        train_rows = [
            (uid, eid, 1.0)
            for uid, items in positives.items()
            for eid in items
        ]
        from src.ranking.collab import ItemKNNModel

        model = ItemKNNModel(top_k=80).fit(train_rows)
        recs = model.recommend(
            positives[user_id],
            candidate_ids,
            exclude_ids=exclude_set,
            limit=limit or DEFAULT_POOL_SIZE,
        )
        return [
            {
                "id": int(rec["id"]),
                "source": "collaborative",
                "collaborative_score": float(rec["collaborative_score"]),
            }
            for rec in recs
        ]
    except Exception as e:
        print(
            f"retrieval: collaborative недоступен ({e}); fallback на content-based.",
            flush=True,
        )
        return None


def retrieve_candidates(
    limit: Optional[int] = DEFAULT_POOL_SIZE,
    today: Optional[date] = None,
):
    """Возвращает пул актуальных событий (ещё не закончившихся).

    - start_date >= сегодня -> событие ещё не началось;
    - end_date >= сегодня -> событие идёт;
    - end_date IS NULL -> считаем end_date = start_date + 1 month;
    - end_date > start_date + 2 года -> отбрасываем как битую дату;
    - start_date старше 12 месяцев -> отбрасываем (старые посты с
      недостоверной датой окончания).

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


def retrieve_similar_events(event_id: int, limit: int = 10):
    """Похожие на событие выставки: гибрид текста и CLIP-картинки.

    None — события нет; [] — у события нет эмбеддингов.
    """
    with engine.connect() as conn:
        target = conn.execute(
            text(
                "SELECT embedding, image_embedding FROM events WHERE id = :id"
            ),
            {"id": event_id},
        ).mappings().first()
        if target is None:
            return None

        has_text = target["embedding"] is not None
        has_image = target["image_embedding"] is not None
        if not has_text and not has_image:
            return []

        params = {"id": event_id, "limit": limit}
        if has_text:
            params["target_text"] = target["embedding"]
        if has_image:
            params["target_image"] = target["image_embedding"]

        text_sim = "1 - (e.embedding <=> CAST(:target_text AS vector))"
        image_sim = (
            "1 - (e.image_embedding <=> CAST(:target_image AS vector))"
        )
        if has_text and has_image:
            weight = IMAGE_SIMILARITY_WEIGHT
            sim_sql = (
                "CASE WHEN e.embedding IS NOT NULL AND e.image_embedding IS NOT NULL "
                f"THEN {1 - weight} * ({text_sim}) + {weight} * ({image_sim}) "
                f"WHEN e.embedding IS NOT NULL THEN ({text_sim}) "
                f"WHEN e.image_embedding IS NOT NULL THEN ({image_sim}) END"
            )
        elif has_text:
            sim_sql = text_sim
        else:
            sim_sql = image_sim

        if has_text and has_image:
            available = (
                "(e.embedding IS NOT NULL OR e.image_embedding IS NOT NULL)"
            )
        elif has_text:
            available = "e.embedding IS NOT NULL"
        else:
            available = "e.image_embedding IS NOT NULL"

        sql = text(f"""
            SELECT e.id, e.title, e.url, e.summary, e.category, e.city,
                   e.start_date, e.end_date, e.image_url, e.source, e.source_id,
                   {sim_sql} AS similarity
            FROM events e
            WHERE e.id <> :id
              AND {available}
              AND (e.expert_status IS NULL OR e.expert_status <> 'rejected')
            ORDER BY similarity DESC NULLS LAST
            LIMIT :limit
        """)
        return conn.execute(sql, params).mappings().all()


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
