from sqlalchemy import text
from src.database.db import engine


def cleanup_nulls():
    with engine.begin() as conn:
        # Удаляем записи, где summary и category остались NULL после всех LLM
        result = conn.execute(text("""
            DELETE FROM events 
            WHERE summary IS NULL 
              AND category IS NULL
        """)).rowcount

    print(f"Удалено {result} записей, которые не смогли обработать LLM.")


if __name__ == "__main__":
    cleanup_nulls()