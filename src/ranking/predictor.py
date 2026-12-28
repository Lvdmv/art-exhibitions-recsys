"""Инференс версионного CatBoost-ранкера (ленивая загрузка).

Модель загружается только при RANKER_ENABLED=True из
models/<RANKER_VERSION|registry.active_version>/model.cbm. Если флаг
выключен, версия не задана или файл/библиотека недоступны — возвращается
baseline (ранкер не влияет на выдачу и не роняет бота/сервер).

Признаки модели (фиксированный порядок):
    [is_contemporary, is_spb, has_date, similarity]
"""

from __future__ import annotations

import config
from src.ranking import model_registry
from src.ranking.serving import event_is_contemporary

FEATURES = ["is_contemporary", "is_spb", "has_date", "similarity"]
BASELINE_VERSION = "baseline"

_cached_version: str | None = None
_cached_model = None
_failed_versions: set[str] = set()


def _feature_row(event: dict, similarity=None) -> dict:
    if similarity is None:
        similarity = event.get("similarity")
    try:
        similarity = float(similarity) if similarity is not None else 0.0
    except (TypeError, ValueError):
        similarity = 0.0
    return {
        "is_contemporary": 1 if event_is_contemporary(event) else 0,
        "is_spb": (
            1 if event.get("city") == "Санкт-Петербург" else 0
        ),
        "has_date": 1 if event.get("start_date") else 0,
        "similarity": similarity,
    }


def _load_model(version: str):
    global _cached_model, _cached_version
    if version in _failed_versions:
        return None
    if _cached_version == version and _cached_model is not None:
        return _cached_model
    path = model_registry.model_path(version)
    if not path.exists():
        print(
            f"predictor: модель {version} не найдена ({path}); baseline.",
            flush=True,
        )
        _failed_versions.add(version)
        return None
    try:
        from catboost import CatBoostClassifier

        model = CatBoostClassifier()
        model.load_model(str(path))
    except Exception as e:
        print(
            f"predictor: не удалось загрузить {version} ({path}): {e}; baseline.",
            flush=True,
        )
        _failed_versions.add(version)
        return None
    _cached_version = version
    _cached_model = model
    print(f"predictor: загружена модель {version} ({path}).", flush=True)
    return model


def _resolve_enabled_version() -> str | None:
    if not bool(getattr(config, "RANKER_ENABLED", False)):
        return None
    version = model_registry.resolve_version()
    if not version:
        return None
    return version


def get_active_model_version() -> str:
    """Версия для объяснений/meta: "ranker_vN" или "baseline"."""
    version = _resolve_enabled_version()
    if not version:
        return BASELINE_VERSION
    if _load_model(version) is None:
        return BASELINE_VERSION
    return version


def is_ranker_active() -> bool:
    return get_active_model_version() != BASELINE_VERSION


def predict_batch(events, similarities=None) -> list[float] | None:
    """Оценки CatBoost для списка событий или None (fallback на baseline)."""
    version = _resolve_enabled_version()
    if not version:
        return None
    model = _load_model(version)
    if model is None:
        return None
    try:
        import pandas as pd

        sims = (
            list(similarities)
            if similarities is not None
            else [None] * len(events)
        )
        if len(sims) != len(events):
            raise ValueError("длины events и similarities не совпадают")
        rows = [
            _feature_row(dict(event), sims[idx])
            for idx, event in enumerate(events)
        ]
        if not rows:
            return []
        frame = pd.DataFrame(rows, columns=FEATURES)
        probs = model.predict_proba(frame)[:, 1]
        return [float(value) for value in probs]
    except Exception as e:
        print(
            f"predictor: ошибка инференса {version}: {e}; baseline.",
            flush=True,
        )
        return None


def predict_probability(event: dict, similarity: float | None = None) -> float:
    """Совместимость со старым интерфейсом: вероятность лайка.

    Если ранкер выключен/недоступен, возвращает 0.5 (нейтрально).
    """
    result = predict_batch([event], similarities=[similarity])
    if not result:
        return 0.5
    return float(result[0])
