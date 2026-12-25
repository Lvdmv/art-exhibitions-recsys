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

        with engine.begin() as conn:
            conn.execute(text(sql))
        print("База данных успешно инициализирована (таблица events создана).")
    except SQLAlchemyError as e:
        print(f"Ошибка при инициализации БД: {e}")


def insert_event(event: dict):
    """Вставляет событие в БД. Если событие с таким source и source_id уже есть — обновляет
    поля, которые приходят от парсеров. Поля LLM-обогащения (summary, category, embedding,
    expert_status) не трогаются.

    Обновление идёт через COALESCE: если парсер передал NULL (например, VK-пост без даты),
    уже сохранённое значение не затирается. Для city приоритет у маппинга VK-группы:
    если для source='vk' передан непустой city (vk_group_city), он перезаписывает
    прежнее значение (в т.ч. от LLM). Для неизвестных групп парсер передаёт NULL —
    сохранённый city (LLM/другой источник) остаётся, для не-VK работает прежний
    приоритет уже заполненного значения.
    """
    # Парсеры передают разные наборы ключей (например, галереи не передают published_at),
    # поэтому подставляем None для отсутствующих полей.
    params = {
        "source": event.get("source"),
        "source_id": event.get("source_id"),
        "title": event.get("title"),
        "description": event.get("description"),
        "start_date": event.get("start_date"),
        "end_date": event.get("end_date"),
        "city": event.get("city"),
        "address": event.get("address"),
        "url": event.get("url"),
        "raw_text": event.get("raw_text"),
        "image_url": event.get("image_url"),
        "published_at": event.get("published_at"),
    }

    query = text("""
        INSERT INTO events (source, source_id, title, description,
                            start_date, end_date, city, address, url, raw_text,
                            image_url, published_at)
        VALUES (:source, :source_id, :title, :description,
                :start_date, :end_date, :city, :address, :url, :raw_text,
                :image_url, :published_at)
        ON CONFLICT (source, source_id) DO UPDATE SET
            title = EXCLUDED.title,
            description = COALESCE(EXCLUDED.description, events.description),
            start_date = COALESCE(EXCLUDED.start_date, events.start_date),
            end_date = COALESCE(EXCLUDED.end_date, events.end_date),
            city = CASE
                WHEN EXCLUDED.source = 'vk' AND EXCLUDED.city IS NOT NULL
                    THEN EXCLUDED.city
                ELSE COALESCE(events.city, EXCLUDED.city)
            END,
            address = COALESCE(EXCLUDED.address, events.address),
            url = COALESCE(EXCLUDED.url, events.url),
            raw_text = COALESCE(EXCLUDED.raw_text, events.raw_text),
            image_url = COALESCE(EXCLUDED.image_url, events.image_url),
            published_at = COALESCE(EXCLUDED.published_at, events.published_at);
    """)
    try:
        with engine.begin() as conn:
            conn.execute(query, params)
    except SQLAlchemyError as e:
        print(f"Ошибка при вставке события: {e}")