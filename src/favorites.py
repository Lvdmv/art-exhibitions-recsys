"""Избранное пользователя (таблица favorites).

Отдельная таблица, не связанная с user_interactions: favorite НЕ влияет
на профиль выдачи, популярность у эксперта, collaborative и ранкер.
Like/skip/click/view по-прежнему пишутся только в user_interactions.

Миграция таблицы — в src/database/schema.sql (применяется init_db()).
"""

from datetime import date, datetime

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.database.db import engine

# VK inline-клавиатура — не больше 10 кнопок на сообщение. На один элемент
# списка нужны 2 кнопки («Убрать» + «Подробнее»), плюс «Показать ещё» и
# «Очистить избранное»: 4 * 2 + 2 = 10. При 10 элементах на странице было бы
# 22 кнопки, и VK отвечал VKAPIError 911 «keyboard contains too much buttons».
FAVORITES_PAGE_SIZE = 4


def is_past_event(event: dict, today: date | None = None) -> bool:
    """Событие уже закончилось (end_date < сегодня).

    Если дата окончания неизвестна — не считаем прошедшим.
    """
    end = event.get("end_date")
    if end is None:
        end = event.get("image_end_date")
    if end is None:
        return False
    if isinstance(end, datetime):
        end = end.date()
    return end < (today or date.today())


def toggle_favorite(user_id: int, event_id: int) -> bool | None:
    """Toggle избранного: есть -> DELETE, нет -> INSERT (ON CONFLICT DO NOTHING).

    Возвращает True — событие теперь в избранном, False — убрано,
    None — ошибка (например, события не существует / нет user_id).
    """
    if user_id is None or event_id is None:
        return None
    try:
        params = {
            "user_id": int(user_id),
            "event_id": int(event_id),
        }
    except (TypeError, ValueError):
        return None
    try:
        with engine.begin() as conn:
            deleted = conn.execute(
                text("""
                    DELETE FROM favorites
                    WHERE user_id = :user_id AND event_id = :event_id
                """),
                params,
            )
            if deleted.rowcount:
                return False
            conn.execute(
                text("""
                    INSERT INTO favorites (user_id, event_id)
                    VALUES (:user_id, :event_id)
                    ON CONFLICT (user_id, event_id) DO NOTHING
                """),
                params,
            )
            return True
    except SQLAlchemyError as e:
        print(
            f"favorites: ошибка toggle user={user_id} "
            f"event={event_id}: {e}"
        )
        return None


def remove_favorite(user_id: int, event_id: int) -> bool:
    """Убирает событие из избранного (DELETE). True — если запись была."""
    if user_id is None or event_id is None:
        return False
    try:
        params = {
            "user_id": int(user_id),
            "event_id": int(event_id),
        }
    except (TypeError, ValueError):
        return False
    try:
        with engine.begin() as conn:
            result = conn.execute(
                text("""
                    DELETE FROM favorites
                    WHERE user_id = :user_id AND event_id = :event_id
                """),
                params,
            )
            return bool(result.rowcount)
    except SQLAlchemyError as e:
        print(
            f"favorites: ошибка удаления user={user_id} "
            f"event={event_id}: {e}"
        )
        return False


def clear_favorites(user_id: int) -> int | None:
    """Очищает всё избранное пользователя. Возвращает число удалённых."""
    if user_id is None:
        return None
    try:
        with engine.begin() as conn:
            result = conn.execute(
                text("DELETE FROM favorites WHERE user_id = :user_id"),
                {"user_id": int(user_id)},
            )
            return int(result.rowcount or 0)
    except SQLAlchemyError as e:
        print(f"favorites: ошибка очистки user={user_id}: {e}")
        return None


def count_favorites(user_id: int) -> int:
    """Сколько событий в избранном пользователя."""
    if user_id is None:
        return 0
    try:
        with engine.connect() as conn:
            value = conn.execute(
                text(
                    "SELECT count(*) FROM favorites "
                    "WHERE user_id = :user_id"
                ),
                {"user_id": int(user_id)},
            ).scalar()
        return int(value or 0)
    except SQLAlchemyError as e:
        print(f"favorites: ошибка подсчёта user={user_id}: {e}")
        return 0


def is_favorite(user_id: int, event_id: int) -> bool:
    """Есть ли событие в избранном пользователя."""
    if user_id is None or event_id is None:
        return False
    try:
        params = {
            "user_id": int(user_id),
            "event_id": int(event_id),
        }
    except (TypeError, ValueError):
        return False
    try:
        with engine.connect() as conn:
            value = conn.execute(
                text("""
                    SELECT 1 FROM favorites
                    WHERE user_id = :user_id AND event_id = :event_id
                """),
                params,
            ).scalar()
        return value is not None
    except SQLAlchemyError as e:
        print(
            f"favorites: ошибка проверки user={user_id} "
            f"event={event_id}: {e}"
        )
        return False


def list_favorites(
    user_id: int,
    limit: int = FAVORITES_PAGE_SIZE,
    offset: int = 0,
) -> list[dict]:
    """Страница избранного: новые добавления сверху (created_at DESC).

    Возвращает события с полями карточки (без фото): title/url/даты/место.
    Прошедшие события не удаляются и не отфильтровываются — их помечает
    вызывающий код (is_past_event).
    """
    if user_id is None:
        return []
    try:
        params = {
            "user_id": int(user_id),
            "limit": max(int(limit), 0),
            "offset": max(int(offset), 0),
        }
    except (TypeError, ValueError):
        return []
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT f.event_id, f.created_at,
                           e.id, e.title, e.url, e.summary, e.category,
                           e.city, e.address,
                           COALESCE(e.start_date, e.image_start_date)
                               AS start_date,
                           COALESCE(e.end_date, e.image_end_date)
                               AS end_date,
                           e.source, e.source_id
                    FROM favorites f
                    JOIN events e ON e.id = f.event_id
                    WHERE f.user_id = :user_id
                    ORDER BY f.created_at DESC, f.event_id DESC
                    LIMIT :limit OFFSET :offset
                """),
                params,
            ).mappings().all()
        return [dict(row) for row in rows]
    except SQLAlchemyError as e:
        print(f"favorites: ошибка списка user={user_id}: {e}")
        return []
