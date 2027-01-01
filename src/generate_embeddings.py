from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from src.database.db import engine
from config import EMBEDDING_MODEL_NAME

# Сколько событий обрабатываем за один батч (encode + запись в БД).
# 500-1000 — компромисс между памятью, скоростью модели и частотой коммитов.
EMBEDDING_BATCH_SIZE = 1000

print(f"Загрузка модели: {EMBEDDING_MODEL_NAME}...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def ensure_embedding_source_column():
    """Добавляет маркер источника эмбеддинга и заполняет его для старых строк.

    embedding_source:
      'llm' — текст собран с summary/category (обработанные LLM поля);
      'raw' — fallback по title + description/raw_text, когда LLM-полей нет.
    """
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE events ADD COLUMN IF NOT EXISTS embedding_source VARCHAR(16)"
        ))
        conn.execute(text("""
            UPDATE events
            SET embedding_source = CASE
                WHEN summary IS NOT NULL OR category IS NOT NULL THEN 'llm'
                ELSE 'raw'
            END
            WHERE embedding IS NOT NULL
              AND embedding_source IS NULL
              -- Строки с LLM-полями пересоберёт generate() и впишет
              -- источник вместе с вектором. Без этого условия backfill
              -- проставил бы 'llm' до SELECT и скрыл бы строку от
              -- пересборки: llm_enricher сбрасывает embedding_source в
              -- NULL именно чтобы вектор пересчитался после перезаписи.
              AND summary IS NULL
              AND category IS NULL
        """))


def build_embedding_text(row) -> str:
    """Собирает текст для эмбеддинга из полей события.

    Если LLM уже дала summary/category — используем обработанные поля
    (title + summary + category). Если LLM-полей нет — fallback на
    title + description (или raw_text[:500]).
    """
    text_parts = [row["title"] or ""]

    if row["summary"]:
        text_parts.append(row["summary"])
    if row["category"]:
        text_parts.append(f"Категория: {row['category']}")

    # Если summary нет, берем сырой текст (но обрезаем):
    # description от парсера, иначе raw_text.
    if not row["summary"]:
        raw = (row["description"] or row["raw_text"] or "").strip()
        if raw:
            text_parts.append(raw[:500])

    return " ".join(part for part in text_parts if part).strip()


def embedding_source_for(row) -> str:
    return "llm" if (row["summary"] or row["category"]) else "raw"


def generate(batch_size: int = EMBEDDING_BATCH_SIZE):
    ensure_embedding_source_column()

    # 1. Берем все события без эмбеддинга (включая без summary/category)
    #    и события, у которых эмбеддинг был по raw, но появились LLM-поля.
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT id, title, description, summary, category, raw_text,
                   embedding_source
            FROM events
            WHERE embedding IS NULL
               OR (
                   (summary IS NOT NULL OR category IS NOT NULL)
                   AND embedding_source IS DISTINCT FROM 'llm'
               )
        """)).mappings().all()

    total = len(rows)
    raw_count = sum(1 for row in rows if embedding_source_for(row) == "raw")
    llm_count = total - raw_count
    print(
        f"Генерация эмбеддингов для {total} событий "
        f"(llm={llm_count}, raw={raw_count}, батч по {batch_size})..."
    )

    saved = 0
    # 2. Обрабатываем батчами: один проход модели + одна транзакция на батч
    for start in range(0, total, batch_size):
        chunk = rows[start:start + batch_size]
        texts = [build_embedding_text(row) for row in chunk]
        vectors = model.encode(
            texts, batch_size=32, show_progress_bar=False
        ).tolist()

        params = [
            {
                "vec": vec,
                "id": row["id"],
                "embedding_source": embedding_source_for(row),
            }
            for row, vec in zip(chunk, vectors)
        ]

        # engine.begin() коммитит автоматически; при ошибке батч откатится
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE events
                    SET embedding = CAST(:vec AS vector),
                        embedding_source = :embedding_source
                    WHERE id = :id
                """),
                params,
            )

        saved += len(params)
        print(f"  сохранено {saved}/{total}")

    print("Эмбеддинги сохранены в pgvector.")


if __name__ == "__main__":
    generate()
