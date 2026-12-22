import random

import numpy as np
import json
from datetime import date, datetime, time
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from src.database.db import engine
from config import DISLIKE_WEIGHT
from src.ranking.retrieval import ASSUMED_DURATION_SQL, profile_similarity
from src.ranking.serving import (
    _aliases_of,
    _duplicate_priority,
    _is_dated_vk_post,
    _is_llm_garbage,
    _quoted_titles,
    _source_group_key,
    dedupe_referenced_posts,
    gallery_name,
    normalize_title,
)

def get_vectors_by_status(status, column="embedding"):
    """Достает векторы из базы по статусу разметки."""
    if column not in {"embedding", "image_embedding"}:
        raise ValueError(f"Неизвестная колонка эмбеддинга: {column}")
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"SELECT {column} AS vec FROM events "
                f"WHERE expert_status = :status AND {column} IS NOT NULL"
            ),
            {"status": status}
        ).mappings().all()
    vectors = []
    for row in rows:
        # SQLAlchemy возвращает вектор как строку, преобразуем её в список
        vec = row["vec"]
        if isinstance(vec, str):
            vectors.append(json.loads(vec))
        else:
            vectors.append(vec)
    return vectors


def _mean_profile(liked_vecs, skipped_vecs):
    """Средний вектор лайков минус DISLIKE_WEIGHT * средний вектор пропусков."""
    if not liked_vecs:
        return None
    avg_liked = np.mean(liked_vecs, axis=0)
    if skipped_vecs:
        avg_skipped = np.mean(skipped_vecs, axis=0)
        profile = avg_liked - DISLIKE_WEIGHT * avg_skipped
    else:
        profile = avg_liked
    return profile.tolist()


def calculate_user_profile():
    """Профиль предпочтений отдельно для текста и картинок.

    Возвращает (text_profile, image_profile): 384 и 512 — разные пространства,
    смешивать их нельзя. None — в этом пространстве ещё нет лайков.
    """
    return (
        _mean_profile(
            get_vectors_by_status("liked", "embedding"),
            get_vectors_by_status("skipped", "embedding"),
        ),
        _mean_profile(
            get_vectors_by_status("liked", "image_embedding"),
            get_vectors_by_status("skipped", "image_embedding"),
        ),
    )


def get_next_recommendations(limit=5):
    """Старая выдача «топ по профилю» (legacy, сейчас не используется).

    Оставлено как заготовка для будущего serving-слоя: после подключения
    retrieve_candidates() + CatBoost этот путь надо переписать.
    """
    text_profile, image_profile = calculate_user_profile()
    has_profile = text_profile is not None or image_profile is not None

    with engine.connect() as conn:
        if not has_profile:
            # Если лайков еще нет, показываем просто новые
            query = text("""
                SELECT id, title, url FROM events
                WHERE expert_status IS NULL
                  AND (embedding IS NOT NULL OR image_embedding IS NOT NULL)
                ORDER BY id DESC LIMIT :limit
            """)
            results = conn.execute(query, {"limit": limit}).mappings().all()
        else:
            similarity, params = profile_similarity(text_profile, image_profile)
            query = text(f"""
                SELECT id, title, url, summary, category, city, start_date, image_url,
                       {similarity} AS similarity
                FROM events
                WHERE expert_status IS NULL
                  AND (embedding IS NOT NULL OR image_embedding IS NOT NULL)
                  AND (summary IS NOT NULL OR category IS NOT NULL)
                ORDER BY similarity DESC NULLS LAST
                LIMIT :limit;
            """)
            results = conn.execute(
                query, {**params, "limit": limit}
            ).mappings().all()

    return results


# --- Инструмент разметки (VK-бот) ---

# Целевой объём разметки: ~100 актуальных + ~200 архивных событий
LABELING_TARGET = 300

_CARD_COLUMNS = (
    "id, title, url, summary, category, city, start_date, end_date, image_url, "
    "vk_recs_photo_attachment"
)
# Дополнительные поля нужны для фильтров/дедупликации очереди
# (_is_llm_garbage, _is_dated_vk_post, _source_group_key, дедуп постов).
_CANDIDATE_COLUMNS = (
    f"{_CARD_COLUMNS}, source, source_id, raw_text, published_at, "
    "image_start_date, image_end_date"
)
# Сколько строк запрашивать из БД на часть очереди, чтобы после Python-фильтров
# и дедупликации набрать запрошенный limit.
_QUEUE_OVERFETCH = 8
_QUEUE_MIN_FETCH = 50

# То же условие актуальности, что и в src/ranking/retrieval.py:
# выставка без end_date считается идущей ещё месяц.
_POOL_COND = (
    "start_date >= :today "
    f"OR COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) >= :today"
)


def _today_dt(today=None):
    return datetime.combine(today or date.today(), time.min)


def save_recs_photo_attachment(event_id: int, attachment: str) -> None:
    """Кэширует attachment фото для бота разметки (только если поле пустое)."""
    if not attachment:
        return
    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE events
                    SET vk_recs_photo_attachment = :attachment
                    WHERE id = :event_id
                      AND (vk_recs_photo_attachment IS NULL
                           OR vk_recs_photo_attachment = '')
                """),
                {"event_id": int(event_id), "attachment": attachment},
            )
    except SQLAlchemyError as e:
        print(
            f"smart_ranker: не удалось сохранить vk_recs_photo_attachment "
            f"event={event_id}: {e}"
        )


def count_progress(today=None):
    """Сколько размечено всего и сколько в актуальном пуле."""
    with engine.connect() as conn:
        return conn.execute(
            text(f"""
                SELECT
                    count(*) AS total,
                    count(*) FILTER (
                        WHERE expert_status IN ('liked', 'skipped')
                    ) AS labeled,
                    count(*) FILTER (WHERE {_POOL_COND}) AS pool_total,
                    count(*) FILTER (
                        WHERE ({_POOL_COND})
                          AND expert_status IN ('liked', 'skipped')
                    ) AS pool_labeled
                FROM events
            """),
            {"today": _today_dt(today)},
        ).mappings().one()


def _labeled_duplicate_index(labeled_events):
    """Группа -> нормализованные названия и алиасы уже размеченных событий."""
    titles: dict[str, set[str]] = {}
    aliases: dict[str, set[str]] = {}
    for event in labeled_events:
        group = _source_group_key(event)
        titles.setdefault(group, set()).add(normalize_title(event.get("title")))
        ignored = {
            normalize_title(gallery_name(event)),
            normalize_title((event.get("source_id") or "").split(":", 1)[0]),
        }
        aliases.setdefault(group, set()).update(_aliases_of(event, ignored))
    return titles, aliases


def _duplicates_labeled(event, titles_by_group, aliases_by_group) -> bool:
    """Совпадает ли кандидат с уже размеченным событием в той же галерее."""
    group = _source_group_key(event)
    title = normalize_title(event.get("title"))
    if title and title in titles_by_group.get(group, ()):
        return True
    aliases = aliases_by_group.get(group)
    if not aliases:
        return False
    raw_text = " ".join(
        str(event.get(key) or "")
        for key in ("title", "raw_text", "summary")
    )
    references = _quoted_titles(raw_text)
    normalized_raw = normalize_title(raw_text)
    return any(
        alias in references or (len(alias) >= 8 and alias in normalized_raw)
        for alias in aliases
    )


def _dedupe_queue_candidates(events):
    """Схлопывает дубли в пределах (группа, нормализованное название)."""
    best = {}
    for event in events:
        key = (
            _source_group_key(event),
            normalize_title(event.get("title")) or f"id:{event.get('id')}",
        )
        current = best.get(key)
        if current is None or _duplicate_priority(event) > _duplicate_priority(current):
            best[key] = event
    return list(best.values())


def _queue_pool_sort_key(event, has_profile: bool):
    """Порядок пула: близость к профилю, затем дата начала и id."""
    start = event.get("start_date")
    start_key = (0, start) if start is not None else (1, datetime.max)
    similarity = event.get("similarity") if has_profile else None
    if similarity is not None:
        sim_key = (0, -float(similarity))
    else:
        sim_key = (1, 0.0)
    return (sim_key, start_key, event.get("id") or 0)


def get_labeling_queue(
    limit=50,
    pool_ratio=0.5,
    exclude_ids=(),
    today=None,
):
    """Очередь карточек для разметки.

    Смесь двух частей (по умолчанию 50/50):
      * актуальный пул — по убыванию гибридной близости к профилю эксперта
        (текст + CLIP-картинка; именно эти события уйдут в выдачу, их метки
        нужны для оценки);
      * архив/остальное — случайная выборка (нужна для обучения вкуса:
        возраст выставки не важен, важно содержание).

    В очередь попадают только события с LLM-обогащением (embedding IS NOT NULL),
    прошедшие те же фильтры качества, что и выдача; дубли уже размеченных
    событий и перепосты/посты-упоминания схлопываются.

    row['in_pool'] — попала ли карточка в актуальный пул,
    row['similarity'] — близость к профилю (None, если лайков ещё нет).
    """
    text_profile, image_profile = calculate_user_profile()
    has_profile = text_profile is not None or image_profile is not None
    today_dt = _today_dt(today)
    exclude = "{" + ",".join(str(int(i)) for i in exclude_ids) + "}"

    pool_limit = min(max(int(round(limit * pool_ratio)), 0), limit)
    rest_limit = limit - pool_limit

    if has_profile:
        similarity, sim_params = profile_similarity(
            text_profile, image_profile
        )
    else:
        similarity, sim_params = "NULL", {}
    pool_order = (
        "similarity DESC NULLS LAST, " if has_profile else ""
    ) + "start_date ASC NULLS LAST, id ASC"

    base_params = {"today": today_dt, "exclude": exclude, **sim_params}
    fetch_limit = max(limit * _QUEUE_OVERFETCH, _QUEUE_MIN_FETCH)

    rows = []

    if pool_limit:
        with engine.connect() as conn:
            rows.extend(
                dict(row)
                for row in conn.execute(
                    text(f"""
                        SELECT {_CANDIDATE_COLUMNS}, TRUE AS in_pool,
                               {similarity} AS similarity
                        FROM events
                        WHERE expert_status IS NULL
                          AND embedding IS NOT NULL
                          AND id <> ALL(CAST(:exclude AS bigint[]))
                          AND ({_POOL_COND})
                        ORDER BY {pool_order}
                        LIMIT :limit
                    """),
                    {**base_params, "limit": fetch_limit},
                ).mappings().all()
            )

    if rest_limit:
        with engine.connect() as conn:
            rows.extend(
                dict(row)
                for row in conn.execute(
                    text(f"""
                        SELECT {_CANDIDATE_COLUMNS}, FALSE AS in_pool,
                               {similarity} AS similarity
                        FROM events
                        WHERE expert_status IS NULL
                          AND embedding IS NOT NULL
                          AND id <> ALL(CAST(:exclude AS bigint[]))
                          AND NOT ({_POOL_COND})
                        ORDER BY random()
                        LIMIT :limit
                    """),
                    {**base_params, "limit": fetch_limit},
                ).mappings().all()
            )

    if not rows:
        return []

    # Уже размеченные события: по ним отсекаем дубли в очереди.
    with engine.connect() as conn:
        labeled = [
            dict(row)
            for row in conn.execute(
                text(f"""
                    SELECT {_CANDIDATE_COLUMNS}, expert_status
                    FROM events
                    WHERE expert_status IS NOT NULL
                """)
            ).mappings().all()
        ]
    titles_by_group, aliases_by_group = _labeled_duplicate_index(labeled)

    candidates = [
        event
        for event in rows
        if not _is_llm_garbage(event)
        and _is_dated_vk_post(event)
        and not _duplicates_labeled(
            event, titles_by_group, aliases_by_group
        )
    ]
    candidates = _dedupe_queue_candidates(candidates)
    candidates = dedupe_referenced_posts(candidates)

    pool_rows = [e for e in candidates if e.get("in_pool")]
    rest_rows = [e for e in candidates if not e.get("in_pool")]
    pool_rows.sort(key=lambda e: _queue_pool_sort_key(e, has_profile))
    random.shuffle(rest_rows)

    result = pool_rows[:pool_limit] + rest_rows[:rest_limit]
    if len(result) < limit:
        used = {e["id"] for e in result}
        surplus = [
            e for e in pool_rows + rest_rows if e["id"] not in used
        ]
        result.extend(surplus[: limit - len(result)])
    return result


def interactive_marking():
    """Интерактивный цикл разметки в терминале (та же логика, что в VK-боте)."""
    print("Запуск интерактивной разметки. (y - лайк, n - пропуск, q - выход)")
    seen = set()

    while True:
        queue = get_labeling_queue(limit=1, exclude_ids=seen)

        if not queue:
            print("Карточки для разметки закончились.")
            break

        event = queue[0]
        seen.add(event["id"])
        print(f"\n--- ID: {event['id']} ---")
        if event.get("in_pool"):
            print("Актуально сейчас")
        print(f"Название: {event['title']}")
        if event.get("category"):
            print(f"Категория: {event['category']}")
        if event.get("city"):
            print(f"Город: {event['city']}")
        if event.get("start_date"):
            print(f"Начало: {str(event['start_date']).split(' ')[0]}")
        if event.get("end_date"):
            print(f"Окончание: {str(event['end_date']).split(' ')[0]}")
        if event.get("similarity") is not None:
            print(f"Близость к профилю: {float(event['similarity']):.3f}")
        print(f"Ссылка: {event['url']}")

        ans = input("\nВам нравится? (y/n/q): ").strip().lower()

        if ans == 'q':
            break

        if ans in ['y', 'n']:
            status = 'liked' if ans == 'y' else 'skipped'
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE events SET expert_status = :status, "
                        "labeled_at = CURRENT_TIMESTAMP, labeled_by = NULL "
                        "WHERE id = :id"
                    ),
                    {"status": status, "id": event["id"]}
                )
            print("👍 Лайк сохранён" if status == 'liked' else "👎 Пропуск сохранён")


if __name__ == "__main__":
    interactive_marking()