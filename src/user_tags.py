"""Интересы пользователя (теги) и их применение в персональной ленте.

Теги хранятся в таблице user_tags(user_id, tag, created_at), PK
(user_id, tag). Миграция — в src/database/schema.sql (init_db()).

В vk_bot кнопка «⚙️ Интересы» открывает inline-меню тегов; выбранные
теги поднимают подходящие события в выдаче (буст, не жёсткий фильтр:
события без совпадения остаются в ленте ниже).
"""

import re

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.database.db import engine

# Варианты в меню «⚙️ Интересы». Inline-клавиатура VK — максимум 10 кнопок:
# 7 тегов + «Сохранить» + «Сбросить» = 9 кнопок.
TAG_OPTIONS = (
    "живопись",
    "фотография",
    "цифровое искусство",
    "скульптура",
    "перформанс",
    "инсталляция",
    "графика",
)

# Ключевые слова/регулярные выражения для сопоставления тега с событием.
# Ищем по title/summary/category/llm_genre/raw_text, поэтому у событий
# без точного жанра (например, category='Другое') тег всё равно находится.
_TAG_PATTERNS = {
    "живопись": (
        r"живопис",
        r"пейзаж",
        r"портрет",
        r"натюрморт",
        r"полотн",
        r"холст",
    ),
    "фотография": (
        r"фотограф",
        r"фотохудож",
        r"фотовыстав",
        r"фотоэкспоз",
        r"фотопроект",
        r"фотосесс",
        r"фотоискусств",
        r"фотокарточ",
        r"снимк",
        r"фотосери",
        r"фотофиксац",
    ),
    "цифровое искусство": (
        r"цифров",
        r"\bdigital\b",
        r"медиа\s*-?\s*арт",
        r"\bnew\s+media\b",
        r"нью-?\s*медиа",
        r"нейросет",
        r"искусственн\w*\s+интеллект",
        r"генеративн",
        r"компьютерн",
        r"виртуальн",
        r"видео\s*-?\s*арт",
        r"\b3d\b",
        r"\bvr\b",
        r"\bar\b",
        r"дополненн",
        r"пиксел",
        r"\bgame\s*art\b",
        r"саунд\s*-?\s*арт",
        r"интерактивн",
    ),
    "скульптура": (
        r"скульптур",
        r"изваян",
        r"барельеф",
        r"горельеф",
        r"монумент",
        r"\bстату(?:я|и|ю|ей|е|й)\b",
    ),
    "перформанс": (
        r"перформанс",
        r"перфоманс",
        r"перформатив",
        r"хеппенинг",
        r"\bperformance\b",
        r"ре-?энакт",
    ),
    "инсталляция": (
        r"инсталляц",
        r"site\s*-?\s*specific",
        r"иммерсивн",
    ),
    "графика": (
        r"\bграфик(?:а|и|е|у|ой|ов|ам|ами|ах)\b",
        r"графическ",
        r"гравюр",
        r"офорт",
        r"литограф",
        r"эстамп",
        r"рисун",
        r"акварел",
        r"пастел",
        r"скетч",
        r"иллюстрац",
        r"тушь",
    ),
}

_COMPILED_PATTERNS = {
    tag: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
    for tag, patterns in _TAG_PATTERNS.items()
}

# Жанр llm_genre, который сам по себе подтверждает тег.
_TAG_GENRES = {
    "графика": "графика",
}


def normalize_tag(tag) -> str:
    return " ".join(str(tag or "").replace("#", " ").split()).strip().lower()


def get_user_tags(user_id: int) -> set[str]:
    """Сохранённые интересы пользователя (set канонических тегов)."""
    if user_id is None:
        return set()
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT tag FROM user_tags WHERE user_id = :user_id"
                ),
                {"user_id": int(user_id)},
            ).all()
    except SQLAlchemyError as e:
        print(f"user_tags: ошибка чтения user={user_id}: {e}")
        return set()
    return {
        tag
        for tag in (normalize_tag(row[0]) for row in rows)
        if tag in TAG_OPTIONS
    }


def set_user_tags(user_id: int, tags) -> bool:
    """Полностью заменяет интересы пользователя выбранным набором."""
    if user_id is None:
        return False
    canonical = sorted(
        {
            tag
            for tag in (normalize_tag(item) for item in (tags or ()))
            if tag in TAG_OPTIONS
        }
    )
    try:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM user_tags WHERE user_id = :user_id"),
                {"user_id": int(user_id)},
            )
            for tag in canonical:
                conn.execute(
                    text(
                        "INSERT INTO user_tags (user_id, tag) "
                        "VALUES (:user_id, :tag) "
                        "ON CONFLICT (user_id, tag) DO NOTHING"
                    ),
                    {"user_id": int(user_id), "tag": tag},
                )
        return True
    except SQLAlchemyError as e:
        print(f"user_tags: ошибка сохранения user={user_id}: {e}")
        return False


def clear_user_tags(user_id: int) -> bool:
    """Убирает все интересы пользователя."""
    if user_id is None:
        return False
    try:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM user_tags WHERE user_id = :user_id"),
                {"user_id": int(user_id)},
            )
        return True
    except SQLAlchemyError as e:
        print(f"user_tags: ошибка очистки user={user_id}: {e}")
        return False


def _event_haystack(event: dict) -> str:
    parts = [
        event.get("title"),
        event.get("summary"),
        event.get("category"),
        event.get("llm_genre"),
        event.get("llm_event_type"),
        str(event.get("raw_text") or "")[:4000],
    ]
    return "\n".join(str(part or "") for part in parts).lower()


def match_event_tags(event: dict, selected_tags) -> list[str]:
    """Какие из выбранных тегов подходят событию (в порядке TAG_OPTIONS)."""
    selected = {
        tag
        for tag in (normalize_tag(item) for item in (selected_tags or ()))
        if tag in TAG_OPTIONS
    }
    if not selected:
        return []
    text_value = _event_haystack(event)
    genre = normalize_tag(event.get("llm_genre"))
    matched = []
    for tag in TAG_OPTIONS:
        if tag not in selected:
            continue
        if _TAG_GENRES.get(tag) and genre == _TAG_GENRES[tag]:
            matched.append(tag)
            continue
        if tag in text_value:
            matched.append(tag)
            continue
        if any(
            pattern.search(text_value)
            for pattern in _COMPILED_PATTERNS.get(tag, ())
        ):
            matched.append(tag)
    return matched
