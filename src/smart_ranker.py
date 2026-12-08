import numpy as np
import json
from sqlalchemy import text
from src.database.db import engine
from config import DISLIKE_WEIGHT


def get_vectors_by_status(status):
    """Достает векторы из базы по статусу."""
    with engine.connect() as conn:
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
    """Возвращает топ-N выставок, наиболее близких к вашему профилю."""
    profile = calculate_user_profile()

    with engine.connect() as conn:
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
                              AND (end_date IS NULL OR end_date >= CURRENT_DATE)
                              AND (summary IS NOT NULL OR category IS NOT NULL)
                              AND (end_date IS NULL OR end_date >= CURRENT_DATE)
                            ORDER BY embedding <=> CAST(:profile AS vector)
                            LIMIT :limit;
                        """)
            results = conn.execute(query, {"profile": profile, "limit": limit}).mappings().all()

    return results


def interactive_marking():
    """Интерактивный цикл: показать топ, получить оценку, повторить."""
    print("Запуск интерактивной разметки. (y - лайк, n - пропуск, q - выход)")

    while True:
        recommendations = get_next_recommendations(limit=1)

        if not recommendations:
            print("Все выставки оценены!")
            break

        event = recommendations[0]
        print(f"\n--- ID: {event['id']} ---")
        print(f"Название: {event['title']}")
        if 'similarity' in event:
            print(f"Релевантность вашим вкусам: {event['similarity']:.3f}")
        print(f"Ссылка: {event['url']}")

        ans = input("\nВам нравится? (y/n/q): ").strip().lower()

        if ans == 'q':
            break

        status = 'liked' if ans == 'y' else 'skipped'
        if ans in ['y', 'n']:
            with engine.connect() as conn:
                conn.execute(
                    text("UPDATE events SET expert_status = :status WHERE id = :id"),
                    {"status": status, "id": event["id"]}
                )
                conn.commit()
            print(f"{'Добавлено в избранное' if status == 'liked' else 'Пропущено'}")


if __name__ == "__main__":
    interactive_marking()