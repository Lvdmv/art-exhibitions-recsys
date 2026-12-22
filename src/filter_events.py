import argparse

from sqlalchemy import text
from src.database.db import engine


def filter_events(dry_run: bool = False):
    with engine.begin() as conn:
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
            where_clause = (
                f"(title ILIKE :kw OR raw_text ILIKE :kw) "
                f"AND ({event_conditions})"
            )
            params = {"kw": f"%{keyword}%"}

            # Сначала считаем и логируем, сколько строк будет затронуто
            count_query = text(f"SELECT COUNT(*) FROM events WHERE {where_clause}")
            to_delete = conn.execute(count_query, params).scalar() or 0
            if to_delete == 0:
                continue

            if dry_run:
                print(
                    f"[dry-run] Будет удалено {to_delete} записей "
                    f"по ключу '{keyword}'"
                )
                continue

            print(f"К удалению {to_delete} записей по ключу '{keyword}'")
            delete_query = text(f"DELETE FROM events WHERE {where_clause}")
            result = conn.execute(delete_query, params).rowcount

            if result > 0:
                print(f"Удалено {result} записей по ключу '{keyword}'")

        # 3. Удаляем записи, где нет маркеров событий вообще
        event_conditions_all = " AND ".join([f"raw_text NOT ILIKE '%{em}%'" for em in event_markers])
        where_all = f"raw_text IS NOT NULL AND {event_conditions_all}"

        count_all = conn.execute(
            text(f"SELECT COUNT(*) FROM events WHERE {where_all}")
        ).scalar() or 0
        if dry_run:
            print(
                f"[dry-run] Будет удалено {count_all} записей без маркеров событий."
            )
        else:
            print(f"К удалению {count_all} записей без маркеров событий.")
            delete_query = text(f"DELETE FROM events WHERE {where_all}")
            result = conn.execute(delete_query).rowcount
            print(f"🗑Удалено {result} записей без маркеров событий.")

    # 4. Проверяем, сколько осталось
    with engine.begin() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM events")).scalar()
        if dry_run:
            print(
                f"[dry-run] Изменения не применялись. Сейчас в БД {total} записей."
            )
        else:
            print(f"Осталось {total} записей для LLM-обработки.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Фильтрация мусорных событий")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="только показать, сколько строк было бы удалено, ничего не удаляя",
    )
    args = parser.parse_args()
    filter_events(dry_run=args.dry_run)
