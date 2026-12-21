import numpy as np
import json
from datetime import date, datetime, time
from sqlalchemy import text
from src.database.db import engine
from config import DISLIKE_WEIGHT
from src.ranking.retrieval import ASSUMED_DURATION_SQL, profile_similarity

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
    "id, title, url, summary, category, city, start_date, end_date, image_url"
)

# То же условие актуальности, что и в src/ranking/retrieval.py:
# выставка без end_date считается идущей ещё месяц.
_POOL_COND = (
    "start_date >= :today "
    f"OR COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) >= :today"
)


def _today_dt(today=None):
    return datetime.combine(today or date.today(), time.min)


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

    rows = []

    if pool_limit:
        with engine.connect() as conn:
            rows.extend(
                conn.execute(
                    text(f"""
                        SELECT {_CARD_COLUMNS}, TRUE AS in_pool,
                               {similarity} AS similarity
                        FROM events
                        WHERE expert_status IS NULL
                          AND (embedding IS NOT NULL OR image_embedding IS NOT NULL)
                          AND id <> ALL(CAST(:exclude AS bigint[]))
                          AND ({_POOL_COND})
                        ORDER BY {pool_order}
                        LIMIT :limit
                    """),
                    {**base_params, "limit": pool_limit},
                ).mappings().all()
            )

    if rest_limit:
        with engine.connect() as conn:
            rows.extend(
                conn.execute(
                    text(f"""
                        SELECT {_CARD_COLUMNS}, FALSE AS in_pool,
                               {similarity} AS similarity
                        FROM events
                        WHERE expert_status IS NULL
                          AND (embedding IS NOT NULL OR image_embedding IS NOT NULL)
                          AND id <> ALL(CAST(:exclude AS bigint[]))
                          AND NOT ({_POOL_COND})
                        ORDER BY random()
                        LIMIT :limit
                    """),
                    {**base_params, "limit": rest_limit},
                ).mappings().all()
            )

    return rows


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