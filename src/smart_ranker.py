import numpy as np
import json
from datetime import date, datetime, time
from sqlalchemy import text
from src.database.db import engine
from config import DISLIKE_WEIGHT
from src.ranking.retrieval import ASSUMED_DURATION_SQL

def get_vectors_by_status(status):
    """Достает векторы из базы по статусу."""
    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT embedding FROM events WHERE expert_status = :status AND embedding IS NOT NULL"),
            {"status": status}
        ).mappings().all()
    vectors = []
    for row in rows:
        # SQLAlchemy возвращает вектор как строку, преобразуем её в список
        vec_str = row["embedding"]
        if isinstance(vec_str, str):
            vectors.append(json.loads(vec_str))
        else:
            vectors.append(vec_str)
    return vectors


def calculate_user_profile():
    """Вычисляет вектор предпочтений на основе лайков и пропусков."""
    liked_vecs = get_vectors_by_status("liked")
    skipped_vecs = get_vectors_by_status("skipped")

    # Если нет лайков, возвращаем None (система будет показывать всё подряд)
    if not liked_vecs:
        return None

    # 1. Средний вектор лайков
    avg_liked = np.mean(liked_vecs, axis=0)

    # 2. Средний вектор пропусков (если есть)
    if skipped_vecs:
        avg_skipped = np.mean(skipped_vecs, axis=0)
        # Итоговый профиль: притягиваемся к лайкам, отталкиваемся от дизлайков (вес 0.3)
        profile = avg_liked - DISLIKE_WEIGHT * avg_skipped
    else:
        profile = avg_liked

    return profile.tolist()


def get_next_recommendations(limit=5):
    """Старая выдача «топ по профилю» (legacy, сейчас не используется).

    Оставлено как заготовка для будущего serving-слоя: после подключения
    retrieve_candidates() + CatBoost этот путь надо переписать.
    """
    profile = calculate_user_profile()

    with engine.begin() as conn:
        if profile is None:
            # Если лайков еще нет, показываем просто случайные (или новые)
            query = text("""
                SELECT id, title, url FROM events 
                WHERE expert_status IS NULL AND embedding IS NOT NULL 
                ORDER BY id DESC LIMIT :limit
            """)
            results = conn.execute(query, {"limit": limit}).mappings().all()
        else:
            # Ищем ближайшие к профилю
            query = text("""
                            SELECT id, title, url, summary, category, city, start_date, image_url,
                                   1 - (embedding <=> CAST(:profile AS vector)) as similarity
                            FROM events
                            WHERE expert_status IS NULL 
                              AND embedding IS NOT NULL
                              AND (summary IS NOT NULL OR category IS NOT NULL)
                            ORDER BY embedding <=> CAST(:profile AS vector)
                            LIMIT :limit;
                        """)
            results = conn.execute(query, {"profile": profile, "limit": limit}).mappings().all()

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
      * актуальный пул — по убыванию близости к профилю эксперта
        (именно эти события уйдут в выдачу, их метки нужны для оценки);
      * архив/остальное — случайная выборка (нужна для обучения вкуса:
        возраст выставки не важен, важно содержание).

    row['in_pool'] — попала ли карточка в актуальный пул,
    row['similarity'] — близость к профилю (None, если лайков ещё нет).
    """
    profile = calculate_user_profile()
    today_dt = _today_dt(today)
    exclude = "{" + ",".join(str(int(i)) for i in exclude_ids) + "}"

    pool_limit = min(max(int(round(limit * pool_ratio)), 0), limit)
    rest_limit = limit - pool_limit

    similarity = (
        "1 - (embedding <=> CAST(:profile AS vector))" if profile else "NULL"
    )
    pool_order = (
        "similarity DESC NULLS LAST, " if profile else ""
    ) + "start_date ASC NULLS LAST, id ASC"

    base_params = {"today": today_dt, "exclude": exclude}
    if profile is not None:
        base_params["profile"] = profile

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
                          AND embedding IS NOT NULL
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
                          AND embedding IS NOT NULL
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