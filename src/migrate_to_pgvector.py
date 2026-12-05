from sqlalchemy import text
from src.database.db import engine
from config import EMBEDDING_DIM

def migrate():
    with engine.connect() as conn:
        # Просто добавляем новую колонку, так как старой нет (384 - особенность используемой модели)
        conn.execute(text(f"ALTER TABLE events ADD COLUMN embedding vector({EMBEDDING_DIM});"))
        # Создаем HNSW индекс для быстрого поиска
        conn.execute(text("CREATE INDEX ON events USING hnsw (embedding vector_cosine_ops);"))
        conn.commit()
        print(f"Колонка vector({EMBEDDING_DIM}) и HNSW индекс созданы.")

if __name__ == "__main__":
    migrate()