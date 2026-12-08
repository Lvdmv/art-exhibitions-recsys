import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# Загружаем переменные окружения из .env
load_dotenv()

# Формируем строку подключения
DB_URL = (
    f"postgresql+psycopg2://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
    f"@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
)

engine = create_engine(DB_URL, echo=False)


def init_db():
    """Читает schema.sql и создает таблицы в базе."""
    try:
        schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
        with open(schema_path, "r", encoding="utf-8") as f:
            sql = f.read()

        with engine.connect() as conn:
            conn.execute(text(sql))
            conn.commit()
        print("База данных успешно инициализирована (таблица events создана).")
    except SQLAlchemyError as e:
        print(f"Ошибка при инициализации БД: {e}")


def insert_event(event: dict):
    """Вставляет событие в БД. Если событие с таким source и source_id уже есть — обновляет его."""
    query = text("""
        INSERT INTO events (source, source_id, title, description,
                            start_date, end_date, city, address, url, raw_text, image_url)
        VALUES (:source, :source_id, :title, :description,
                :start_date, :end_date, :city, :address, :url, :raw_text, :image_url)
        ON CONFLICT (source, source_id) DO UPDATE SET
            title = EXCLUDED.title,
            description = EXCLUDED.description,
            start_date = EXCLUDED.start_date,
            end_date = EXCLUDED.end_date,
            address = EXCLUDED.address,
            image_url = EXCLUDED.image_url;
    """)
    try:
        with engine.connect() as conn:
            conn.execute(query, event)
            conn.commit()
    except SQLAlchemyError as e:
        print(f"Ошибка при вставке события: {e}")