from sqlalchemy import text
from src.database.db import engine


def filter_events():
    with engine.connect() as conn:
        # 1. Маркеры навигации (мусорные слова)
        junk_keywords = [
            "купить билет", "аудиогид", "смотреть все", "циклы выставок",
            "персональные выставки", "партнерские проекты", "зарегистрироваться",
            "правила посещения", "контакты", "о нас", "политика"
        ]

        # 2. Маркеры, указывающие на то, что это событие (выставка, лекция и т.д.)
        event_markers = ["выставк", "экспозиц", "вернисаж", "открытие", "перформанс", "лекци", "проект"]

        for keyword in junk_keywords:
            # Удаляем только если есть мусорное слово и НЕТ ни одного маркера события
            event_conditions = " AND ".join([f"raw_text NOT ILIKE '%{em}%'" for em in event_markers])

            query = text(f"""
                DELETE FROM events 
                WHERE (title ILIKE :kw OR raw_text ILIKE :kw)
                  AND ({event_conditions})
            """)

            result = conn.execute(query, {"kw": f"%{keyword}%"}).rowcount

            if result > 0:
                print(f"Удалено {result} записей по ключу '{keyword}'")

        # 3. Удаляем записи, где нет маркеров событий вообще
        event_conditions_all = " AND ".join([f"raw_text NOT ILIKE '%{em}%'" for em in event_markers])

        delete_query = text(f"""
            DELETE FROM events 
            WHERE raw_text IS NOT NULL 
              AND {event_conditions_all}
        """)

        result = conn.execute(delete_query).rowcount
        print(f"🗑Удалено {result} записей без маркеров событий.")

        conn.commit()

    # 4. Проверяем, сколько осталось
    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM events")).scalar()
        print(f"Осталось {total} записей для LLM-обработки.")


if __name__ == "__main__":
    filter_events()