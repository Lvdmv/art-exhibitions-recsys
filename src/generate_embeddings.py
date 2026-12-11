from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from src.database.db import engine
from config import EMBEDDING_MODEL_NAME

# Сколько событий обрабатываем за один батч (encode + запись в БД).
# 500-1000 — компромисс между памятью, скоростью модели и частотой коммитов.
EMBEDDING_BATCH_SIZE = 1000

print(f"Загрузка модели: {EMBEDDING_MODEL_NAME}...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def build_embedding_text(row) -> str:
    """Собирает текст для эмбеддинга из полей события."""
    text_parts = [row["title"]]

    if row["summary"]:
        text_parts.append(row["summary"])
    if row["category"]:
        text_parts.append(f"Категория: {row['category']}")

    # Если summary нет, берем сырой текст (но обрезаем)
    if not row["summary"] and row["raw_text"]:
        text_parts.append(row["raw_text"][:500])

    return " ".join(text_parts)


def generate(batch_size: int = EMBEDDING_BATCH_SIZE):
    # 1. Берем только те записи, где LLM нашла данные и эмбеддинг еще не посчитан
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT id, title, summary, category, raw_text
            FROM events
            WHERE (summary IS NOT NULL OR category IS NOT NULL)
              AND embedding IS NULL
        """)).mappings().all()

    total = len(rows)
    print(f"Генерация эмбеддингов для {total} событий (батч по {batch_size})...")

    saved = 0
    # 2. Обрабатываем батчами: один проход модели + одна транзакция на батч
    for start in range(0, total, batch_size):
        chunk = rows[start:start + batch_size]
        texts = [build_embedding_text(row) for row in chunk]
        vectors = model.encode(
            texts, batch_size=32, show_progress_bar=False
        ).tolist()

        params = [
            {"vec": vec, "id": row["id"]}
            for row, vec in zip(chunk, vectors)
        ]

        # engine.begin() коммитит автоматически; при ошибке батч откатится
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE events SET embedding = CAST(:vec AS vector) WHERE id = :id"),
                params,
            )

        saved += len(params)
        print(f"  сохранено {saved}/{total}")

    print("Эмбеддинги сохранены в pgvector.")


if __name__ == "__main__":
    generate()
