from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from src.database.db import engine
from config import EMBEDDING_MODEL_NAME

print(f"Загрузка модели: {EMBEDDING_MODEL_NAME}...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def generate():
    with engine.connect() as conn:
        # 1. Берем только те записи, где LLM нашла данные
        # И где эмбеддинг еще не посчитан
        query = text("""
                    SELECT id, title, summary, category, raw_text 
                    FROM events 
                    WHERE (summary IS NOT NULL OR category IS NOT NULL)
                      AND embedding IS NULL
                """)
        rows = conn.execute(query).mappings().all()

    print(f"Генерация эмбеддингов для {len(rows)} событий...")
    for row in rows:
        # 2. Формируем чистый текст для эмбеддинга
        text_parts = [row['title']]

        if row['summary']:
            text_parts.append(row['summary'])
        if row['category']:
            text_parts.append(f"Категория: {row['category']}")

        # Если вдруг summary нет, берем сырой текст (но обрезаем)
        # if not row['summary'] and row['raw_text']:
        #     text_parts.append(row['raw_text'][:500])

        text_to_embed = " ".join(text_parts)

        vec = model.encode(text_to_embed).tolist()

        with engine.connect() as conn:
            conn.execute(text("UPDATE events SET embedding = :vec WHERE id = :id"), {"vec": vec, "id": row["id"]})
            conn.commit()
    print("Эмбеддинги сохранены в pgvector.")


if __name__ == "__main__":
    generate()