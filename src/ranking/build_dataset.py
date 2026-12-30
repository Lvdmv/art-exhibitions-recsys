"""Сбор датасета ранкера с честным временным сплитом.

Правила:
  * expert_status (liked/skipped) — основной сигнал, вес 1.0;
  * тест — ТОЛЬКО экспертные метки после cutoff; LLM и sampled-негативы
    в тест не попадают никогда;
  * профиль пользователя (similarity) строится только по train-лайкам
    эксперта до cutoff — без утечки из теста;
  * v5: FEATURES = is_contemporary, is_spb, days_to_start_at_cutoff,
    similarity. days_to_start_at_cutoff возвращён после Gate 0 v5 (после
    записи 17 training_eligible дат в events: NaN в expert-train <20%,
    PSI <1.0 на всех срезах). is_active_at_cutoff исключён из FEATURES:
    importance в v4 был раздут за счёт состава train (sampled-негативы
    почти все active=1, LLM-строки почти все active=0), корреляция с
    экспертным target около нуля/отрицательная; признак остаётся в
    date_features/диагностике, но не подаётся в модель. date_missing_flag
    и expert_skip_penalty в FEATURES не входят (expert_skip_penalty —
    пост-ранговый штраф в feed.py); датные признаки считаются относительно
    даты cutoff среза (или сегодняшней даты для полной модели), без
    будущих данных;
  * LLM-псевдо-метки (like/skip, expert_status IS NULL, вес llm_weight,
    uncertain исключён) добавляются в train только для событий, созданных
    до cutoff; при появлении expert_status LLM-метка игнорируется;
  * sampled-негативы также берутся только из событий, созданных до cutoff;
    при включённых LLM-метках события с llm_status like/skip исключаются из
    sampled-пула (uncertain как метка не обучается, но может сэмплироваться
    как неразмеченный негатив);
  * hard negatives (pool_negatives=True): sampled-негативы только из
    актуального пула на дату cutoff, с датами и embedding, отсортированные
    по similarity к train-профилю (самые сложные негативы — первыми);
  * cap LLM-вклада: суммарный вес LLM-строк <= llm_cap_ratio * вес
    экспертных train-строк; при превышении LLM-строки детерминированно
    сабсэмплируются (seed). llm_cap_ratio <= 0 — без cap по весу;
  * v4: дополнительно 1:1 сэмплирование LLM-строк к экспертным train-строкам
    (LLM_MAX_ROWS_PER_EXPERT=1.0): не более expert_train LLM-строк.
"""

from __future__ import annotations

from datetime import date, datetime, time

import numpy as np
import pandas as pd
from sqlalchemy import text

from config import LLM_LABEL_WEIGHT, LLM_MAX_ROWS_PER_EXPERT
from src.database.db import engine
from src.ranking.features import date_features
from src.ranking.retrieval import (
    ASSUMED_DURATION_SQL,
    MAX_EVENT_AGE_SQL,
    MAX_EVENT_DURATION_SQL,
)
from src.ranking.serving import event_is_contemporary

FEATURES = [
    "is_contemporary",
    "is_spb",
    "days_to_start_at_cutoff",
    "similarity",
]
EXPERT_STATUSES = ("liked", "skipped")
LLM_STATUSES = ("like", "skip")


def cosine_similarity(vec1, vec2):
    """Косинусное сходство двух векторов."""
    vec1 = np.asarray(vec1, dtype=float)
    vec2 = np.asarray(vec2, dtype=float)
    return float(
        np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)
    )


def _as_embedding(value):
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return np.asarray(__import__("json").loads(value), dtype=float)
        except ValueError:
            return None
    return np.asarray(value, dtype=float)


def _build_profile(liked_rows):
    vectors = []
    for row in liked_rows:
        vec = _as_embedding(row["embedding"])
        if vec is not None:
            vectors.append(vec)
    if not vectors:
        return None
    profile = np.mean(vectors, axis=0)
    print(f"Профиль train-пользователя построен по {len(vectors)} лайкам.")
    return profile


def _similarity_for(row, profile) -> float:
    if profile is None:
        return 0.0
    vec = _as_embedding(row["embedding"])
    if vec is None:
        return 0.0
    return cosine_similarity(vec, profile)


def _row_features(
    row,
    profile,
    cutoff_date: date | None = None,
) -> dict:
    if cutoff_date is None:
        cutoff_date = date.today()
    date_feats = date_features(
        row.get("start_date"), row.get("end_date"), cutoff_date
    )
    return {
        "id": int(row["id"]),
        "event_id": int(row["id"]),
        "is_contemporary": 1 if event_is_contemporary(row) else 0,
        "is_spb": 1 if row["city"] == "Санкт-Петербург" else 0,
        "is_active_at_cutoff": date_feats["is_active_at_cutoff"],
        "days_to_start_at_cutoff": date_feats["days_to_start_at_cutoff"],
        "similarity": _similarity_for(row, profile),
        "category": row["category"],
        "llm_genre": row.get("llm_genre"),
        "city": row["city"],
        "start_date": row["start_date"],
        "end_date": row.get("end_date"),
    }


def _load_experts():
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT id, expert_status, category, llm_genre, city, start_date, end_date,
                   embedding, created_at,
                   COALESCE(labeled_at, created_at) AS ts
            FROM events
            WHERE expert_status IN ('liked', 'skipped')
            ORDER BY ts, id
        """)).mappings().all()
    return [dict(r) for r in rows]


def _load_llm_rows(cutoff):
    where = [
        "expert_status IS NULL",
        "llm_status IN ('like', 'skip')",
        "embedding IS NOT NULL",
    ]
    params = {}
    if cutoff is not None:
        where.append("created_at < :cutoff")
        params["cutoff"] = cutoff
    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT id, llm_status, llm_score, category, llm_genre, city,
                   start_date, end_date, embedding, created_at
            FROM events
            WHERE {' AND '.join(where)}
            ORDER BY created_at, id
        """), params).mappings().all()
    return [dict(r) for r in rows]


def _load_sampled_rows(
    cutoff,
    limit,
    pool_negatives,
    rng,
    exclude_llm_labeled: bool = False,
    profile=None,
):
    if limit <= 0:
        return []
    where = [
        "expert_status IS NULL",
        "embedding IS NOT NULL",
    ]
    # Когда LLM like/skip используются как строки train, те же события нельзя
    # одновременно сэмплировать как негативы. uncertain как метка не
    # обучается, но как неразмеченное событие может попасть в sampled-пул.
    if exclude_llm_labeled:
        where.append("(llm_status IS NULL OR llm_status NOT IN ('like', 'skip'))")
    params = {"limit": int(limit)}
    if cutoff is not None:
        where.append("created_at < :cutoff")
        params["cutoff"] = cutoff
    if pool_negatives:
        today = cutoff.date() if cutoff is not None else date.today()
        params["today"] = datetime.combine(today, time.min)
        # Актуальный пул на дату cutoff: идущие/будущие события с датами,
        # sanity по длительности и возрасту; "с датами" — start/end есть.
        where.append("(start_date IS NOT NULL OR end_date IS NOT NULL)")
        where.append(
            "(start_date >= :today OR COALESCE(end_date, "
            f"start_date + {ASSUMED_DURATION_SQL}) >= :today)"
        )
        where.append(
            f"(end_date IS NULL OR end_date <= start_date + {MAX_EVENT_DURATION_SQL})"
        )
        where.append(
            f"COALESCE(start_date, end_date) >= :today - {MAX_EVENT_AGE_SQL}"
        )
    # Детерминированная выборка в Python (seed), а не ORDER BY RANDOM().
    sql = f"""
        SELECT id, category, llm_genre, city, start_date, end_date, embedding, created_at
        FROM events
        WHERE {' AND '.join(where)}
        ORDER BY id
    """
    with engine.connect() as conn:
        rows = [dict(r) for r in conn.execute(text(sql), params).mappings().all()]
    if pool_negatives and profile is not None:
        # Hard negatives: самые похожие на train-профиль события пула,
        # которые всё ещё не размечены (expert_status IS NULL).
        scored = [
            (_similarity_for(row, profile), int(row["id"]), row)
            for row in rows
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [row for _score, _id, row in scored[: int(limit)]]
    if len(rows) <= limit:
        return rows
    chosen = rng.choice(len(rows), size=limit, replace=False)
    return [rows[idx] for idx in sorted(int(i) for i in chosen)]


def _parse_llm_rows(
    llm_raw,
    profile,
    llm_weight,
    expert_train_count,
    llm_cap_ratio,
    rng,
    cutoff_date=None,
    llm_max_rows_per_expert=None,
):
    """Собирает LLM-строки и применяет weight cap и 1:1 cap по числу строк."""
    records = []
    for row in llm_raw:
        features = _row_features(row, profile, cutoff_date)
        records.append({
            **features,
            "target": 1 if row["llm_status"] == "like" else 0,
            "ts": row["created_at"],
            "is_sampled": False,
            "label_source": "llm",
            "sample_weight": float(llm_weight),
            "llm_score": row["llm_score"],
            "llm_status": row["llm_status"],
        })
    if not records:
        return []
    before = len(records)
    if llm_cap_ratio and llm_cap_ratio > 0 and llm_weight > 0:
        max_weight = float(llm_cap_ratio) * float(expert_train_count)
        max_rows = int(max_weight / float(llm_weight))
        if len(records) > max_rows:
            if max_rows <= 0:
                records = []
            else:
                chosen = rng.choice(
                    len(records), size=max_rows, replace=False
                )
                records = [records[idx] for idx in sorted(int(i) for i in chosen)]
    if len(records) != before:
        print(
            f"LLM cap: {before} -> {len(records)} строк "
            f"(ratio={llm_cap_ratio}, weight={llm_weight}, "
            f"expert_train={expert_train_count}, "
            f"effective={len(records) * llm_weight:.1f} <= "
            f"{llm_cap_ratio * expert_train_count:.1f})"
        )
    if llm_max_rows_per_expert is None:
        llm_max_rows_per_expert = LLM_MAX_ROWS_PER_EXPERT
    if llm_max_rows_per_expert and llm_max_rows_per_expert > 0:
        row_cap = int(float(expert_train_count) * float(llm_max_rows_per_expert))
        if len(records) > row_cap:
            before_rows = len(records)
            if row_cap <= 0:
                records = []
            else:
                chosen = rng.choice(len(records), size=row_cap, replace=False)
                records = [records[idx] for idx in sorted(int(i) for i in chosen)]
            print(
                f"LLM row cap: {before_rows} -> {len(records)} строк "
                f"(max_rows_per_expert={llm_max_rows_per_expert}, "
                f"expert_train={expert_train_count})"
            )
    return records


def build_split(
    cutoff_time: datetime | None = None,
    *,
    neg_sample_ratio: int = 5,
    pool_negatives: bool = False,
    include_llm_labels: bool = False,
    llm_weight: float | None = None,
    llm_cap_ratio: float = 1.0,
    rng_seed: int = 42,
    split_name: str | None = None,
):
    """Собирает train/test для одного временного среза.

    cutoff_time=None: все экспертные метки идут в train (обучение финальной
    версии), test пустой. При cutoff_time: train — expert ts < cutoff,
    test — expert ts >= cutoff. Профиль similarity считается только по
    train-лайкам.
    """
    if llm_weight is None:
        llm_weight = LLM_LABEL_WEIGHT
    if llm_weight <= 0:
        include_llm_labels = False

    experts = _load_experts()
    if not experts:
        raise RuntimeError("Нет экспертных меток liked/skipped для обучения.")
    if cutoff_time is None:
        train_experts = experts
        test_experts = []
    else:
        train_experts = [r for r in experts if r["ts"] < cutoff_time]
        test_experts = [r for r in experts if r["ts"] >= cutoff_time]

    cutoff_date = (
        cutoff_time.date() if cutoff_time is not None else date.today()
    )

    profile = _build_profile(
        [r for r in train_experts if r["expert_status"] == "liked"]
    )

    train_records = []
    for row in train_experts:
        features = _row_features(row, profile, cutoff_date)
        train_records.append({
            **features,
            "target": 1 if row["expert_status"] == "liked" else 0,
            "ts": row["ts"],
            "is_sampled": False,
            "label_source": "expert",
            "sample_weight": 1.0,
            "llm_score": None,
            "llm_status": None,
            "expert_status": row["expert_status"],
            "created_at": row["created_at"],
        })

    test_records = []
    for row in test_experts:
        # Тестовые метки не участвуют в признаках (similarity — только
        # по train-профилю, is_active_at_cutoff — по датам события).
        features = _row_features(row, profile, cutoff_date)
        test_records.append({
            **features,
            "target": 1 if row["expert_status"] == "liked" else 0,
            "ts": row["ts"],
            "is_sampled": False,
            "label_source": "expert",
            "sample_weight": 1.0,
            "llm_score": None,
            "llm_status": None,
            "expert_status": row["expert_status"],
            "created_at": row["created_at"],
        })

    # Популярность эксперта в train (для baseline_rank); тестовые события
    # не могут иметь train-лайков, поэтому это честный cold-start baseline.
    train_like_counts = {}
    for row in train_experts:
        if row["expert_status"] == "liked":
            key = int(row["id"])
            train_like_counts[key] = train_like_counts.get(key, 0) + 1
    for rec in test_records:
        rec["expert_likes"] = 0
    for rec in train_records:
        rec["expert_likes"] = train_like_counts.get(int(rec["id"]), 0)

    rng = np.random.default_rng(int(rng_seed))
    expert_count_for_negatives = len(experts)
    limit = int(expert_count_for_negatives) * int(neg_sample_ratio)
    sampled_raw = _load_sampled_rows(
        cutoff_time,
        limit,
        pool_negatives,
        rng,
        exclude_llm_labeled=bool(include_llm_labels),
        profile=profile,
    )
    for row in sampled_raw:
        features = _row_features(row, profile, cutoff_date)
        train_records.append({
            **features,
            "target": 0,
            "ts": row["created_at"],
            "is_sampled": True,
            "label_source": "sampled",
            "sample_weight": 1.0,
            "llm_score": None,
            "llm_status": None,
            "expert_status": None,
            "created_at": row["created_at"],
        })

    llm_count = 0
    if include_llm_labels:
        llm_raw = _load_llm_rows(cutoff_time)
        llm_records = _parse_llm_rows(
            llm_raw,
            profile,
            llm_weight,
            len(train_experts),
            llm_cap_ratio,
            rng,
            cutoff_date=cutoff_date,
        )
        llm_count = len(llm_records)
        for rec in llm_records:
            rec["created_at"] = rec["ts"]
            rec["expert_status"] = None
        train_records.extend(llm_records)

    train_df = pd.DataFrame(train_records)
    test_df = pd.DataFrame(test_records)
    meta = {
        "split": split_name,
        "cutoff_time": cutoff_time.isoformat() if cutoff_time else None,
        "cutoff_date": cutoff_date.isoformat(),
        "expert_rows_total": len(experts),
        "expert_train": len(train_experts),
        "expert_test": len(test_experts),
        "expert_test_liked": sum(
            1 for r in test_experts if r["expert_status"] == "liked"
        ),
        "expert_test_skipped": sum(
            1 for r in test_experts if r["expert_status"] == "skipped"
        ),
        "sampled_train": len(sampled_raw),
        "llm_train": llm_count,
        "llm_weight": float(llm_weight) if include_llm_labels else 0.0,
        "llm_cap_ratio": float(llm_cap_ratio) if include_llm_labels else 0.0,
        "llm_max_rows_per_expert": (
            float(LLM_MAX_ROWS_PER_EXPERT) if include_llm_labels else 0.0
        ),
        "include_llm_labels": bool(include_llm_labels),
        "neg_sample_ratio": int(neg_sample_ratio),
        "pool_negatives": bool(pool_negatives),
        "hard_negatives": bool(pool_negatives),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "profile_likes": (
            sum(1 for r in train_experts if r["expert_status"] == "liked")
            if profile is not None else 0
        ),
    }
    if split_name:
        print(
            f"[{split_name}] cutoff={meta['cutoff_time']} | train={len(train_df)} "
            f"(expert={len(train_experts)}, sampled={len(sampled_raw)}, "
            f"llm={llm_count}) | test={len(test_df)} "
            f"(liked={meta['expert_test_liked']}, "
            f"skipped={meta['expert_test_skipped']})"
        )
    return train_df, test_df, meta


def build_dataset(
    neg_sample_ratio: int = 5,
    pool_negatives: bool = False,
    include_llm_labels: bool = False,
    llm_weight: float | None = None,
    llm_cap_ratio: float = 1.0,
    rng_seed: int = 42,
):
    """Полный train-датасет без временного разбиения (для финальной версии)."""
    train_df, _test_df, _meta = build_split(
        cutoff_time=None,
        neg_sample_ratio=neg_sample_ratio,
        pool_negatives=pool_negatives,
        include_llm_labels=include_llm_labels,
        llm_weight=llm_weight,
        llm_cap_ratio=llm_cap_ratio,
        rng_seed=rng_seed,
        split_name="full",
    )
    return train_df


def temporal_cutoffs(experts=None):
    """Границы временных срезов по labeled_at экспертных меток.

    Возвращает dict имя -> cutoff (naive datetime). Границы 60/40, 70/30,
    80/20 считаются по квантилям времени экспертной метки; плюс фикс.
    срез «до/после 22.12» (2026-12-22 00:00:00).
    """
    rows = experts if experts is not None else _load_experts()
    timestamps = sorted(r["ts"] for r in rows)
    cutoffs = {}
    if not timestamps:
        return cutoffs
    for name, frac in (("60/40", 0.6), ("70/30", 0.7), ("80/20", 0.8)):
        idx = min(len(timestamps) - 1, max(0, int(round(len(timestamps) * frac))))
        cutoffs[name] = timestamps[idx]
    cutoffs["before_after_22_12"] = datetime(2026, 12, 22, 0, 0, 0)
    return cutoffs
