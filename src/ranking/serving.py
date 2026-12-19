"""Стадия 3: Serving — что показать пользователю (VK-бот выдачи).

Сейчас выдача — все актуальные выставки в порядке дат (baseline).
Позже сюда встанет CatBoost: get_top_events() возьмёт пул из retrieval,
посчитает признаки и отсортирует по вероятности лайка; бот при этом
менять не придётся.
"""

import re
from datetime import date
from typing import Optional, Sequence

from galleries_config import SOURCE_NAMES, VK_GROUP_NAMES
from src.ranking.retrieval import baseline_rank, retrieve_candidates

_TITLE_NOISE_RE = re.compile(r"[^0-9a-zа-я]+")


def normalize_title(title: Optional[str]) -> str:
    """Нормализация заголовка для схлопывания дублей-перепостов."""
    text = (title or "").lower().replace("ё", "е")
    return _TITLE_NOISE_RE.sub("", text)


def gallery_name(event) -> str:
    """Название галереи/сообщества: domain для VK, source для сайтов."""
    source = event.get("source") or ""
    if source == "vk":
        source_id = event.get("source_id") or ""
        domain = source_id.split(":", 1)[0].strip()
        return VK_GROUP_NAMES.get(domain, domain or "VK")
    return SOURCE_NAMES.get(source, source or "Неизвестная галерея")


def _duplicate_priority(event) -> tuple:
    """Какой из дублей оставить: с известной датой конца и более свежий."""
    return (
        event.get("end_date") is not None,
        str(event.get("start_date") or ""),
        event.get("id") or 0,
    )


def dedupe_events(events: Sequence) -> list:
    """Схлопывает перепосты одной выставки по нормализованному заголовку."""
    best: dict[str, object] = {}
    for event in events:
        key = normalize_title(event.get("title")) or f"id:{event.get('id')}"
        current = best.get(key)
        if current is None or _duplicate_priority(event) > _duplicate_priority(current):
            best[key] = event
    return list(best.values())


def get_actual_events(limit: Optional[int] = None, today: Optional[date] = None):
    """Все актуальные выставки (дедуп + порядок retrieval/baseline).

    Актуальность и санити-фильтр дат — в retrieve_candidates():
    идущие сейчас или ещё не начавшиеся, с допущением «+1 месяц» для
    событий без end_date.
    """
    events = retrieve_candidates(limit=None, today=today)
    events = dedupe_events(events)
    events = baseline_rank(events, today=today)
    if limit is not None:
        events = events[:limit]
    return events


def get_top_events(limit: Optional[int] = None, today: Optional[date] = None):
    """Точка входа выдачи для бота.

    Сейчас — все актуальные (отсортированы по датам). Когда CatBoost будет
    обучен, здесь появится ранжирование пула по вероятности лайка.
    """
    return get_actual_events(limit=limit, today=today)
