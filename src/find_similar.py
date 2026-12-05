from sqlalchemy import text
from src.database.db import engine


def find_similar(event_id: int, limit: int = 5):
    print(f"Ищем выставки, похожие на ID {event_id}...")

    with engine.connect() as conn:
        # 1. Получаем вектор целевой выставки
        target_query = text("SELECT embedding FROM events WHERE id = :id")
        target_vec = conn.execute(target_query, {"id": event_id}).scalar()

        if not target_vec:
            print("У этого события нет эмбеддинга.")
            return

        # 2. Ищем ближайшие векторы (оператор <=> — косинусное расстояние)
        # Чем меньше расстояние, тем ближе (похожее) событие
        query = text("""
            SELECT id, title, 1 - (embedding <=> :target) as similarity
            FROM events
            WHERE id != :id AND embedding IS NOT NULL
            ORDER BY embedding <=> :target
            LIMIT :limit;
        """)

        results = conn.execute(query, {"target": target_vec, "id": event_id, "limit": limit}).mappings().all()

    # 3. Выводим результат
    for res in results:
        # similarity от 0 до 1, где 1 — полное совпадение
        print(f"ID: {res['id']:3} | Схожесть: {res['similarity']:.3f} | {res['title'][:60]}...")


if __name__ == "__main__":
    # Попробуйте взять ID, который вы видели в базе (например, 1)
    find_similar(1, limit=5)