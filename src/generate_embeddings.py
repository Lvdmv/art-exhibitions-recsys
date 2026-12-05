from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from src.database.db import engine
from config import EMBEDDING_MODEL_NAME

print(f"Загрузка модели: {EMBEDDING_MODEL_NAME}...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def generate():
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT id, title, raw_text FROM events WHERE raw_text IS NOT NULL")).mappings().all()

    print(f"Генерация эмбеддингов для {len(rows)} событий...")
    for row in rows:
        text_to_embed = f"{row['title']} {row['raw_text']}"
        vec = model.encode(text_to_embed).tolist()

        with engine.connect() as conn:
            conn.execute(text("UPDATE events SET embedding = :vec WHERE id = :id"), {"vec": vec, "id": row["id"]})
            conn.commit()
    print("Эмбеддинги сохранены в pgvector.")


if __name__ == "__main__":
    generate()