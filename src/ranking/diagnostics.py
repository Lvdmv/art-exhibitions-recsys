"""Диагностика ранкера: EDA фичей, importance/SHAP, утечки и доп. метрики.

Запуск (из корня репозитория):
    python -m src.ranking.diagnostics
    python -m src.ranking.diagnostics --with-llm-labels --llm-weight 0.25
    python -m src.ranking.diagnostics --json-out models/diagnostics_v1.json

Что считает:
  * EDA каждого признака отдельно на train/test: пропуски, min/max/квантили,
    доли 0/1, константы, сдвиг train/test (mean/std, KS, PSI);
  * CatBoost feature importance и SHAP (mean|SHAP|, топ-5 событий) по каждому
    временному срезу и на полной модели;
  * проверки утечек: только train-профиль similarity, train-only expert_likes,
    отсутствие sampled/LLM в test, cutoff по created_at, отсутствие
    будущих time-features и LLM-признаков среди FEATURES, корреляции LLM-меток
    с признаками;
  * дополнительные метрики CatBoost/baselines: precision@10, recall@10, MRR, AUC;
  * сводка по БД: NULL summary/category/city/end_date, embedding_source, дубли,
    rejected, распределение llm_status.

Отчёт только диагностический: не меняет baseline, не включает ранкер в прод.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

import config
from config import LLM_LABEL_WEIGHT
from src.database.db import engine
from src.ranking import train_ranker as tr
from src.ranking.build_dataset import (
    FEATURES,
    _as_embedding,
    _load_experts,
    _row_features,
    build_dataset,
    build_split,
    cosine_similarity,
    temporal_cutoffs,
)
from src.ranking.features import date_features, to_date


def _numeric_stats(values) -> dict:
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    n = int(series.size)
    missing = int(series.isna().sum())
    valid = series.dropna().to_numpy(dtype=float)
    out = {
        "n": n,
        "missing": missing,
        "missing_pct": (
            round(100.0 * missing / n, 3) if n else 0.0
        ),
        "unique": int(np.unique(valid).size) if valid.size else 0,
        "is_constant": (
            bool(np.unique(valid).size <= 1) if valid.size else None
        ),
        "mean": None,
        "std": None,
        "min": None,
        "max": None,
        "quantiles": None,
        "share_zero": None,
        "share_one": None,
    }
    if valid.size:
        out.update({
            "mean": float(np.mean(valid)),
            "std": float(np.std(valid, ddof=0)),
            "min": float(np.min(valid)),
            "max": float(np.max(valid)),
            "quantiles": {
                "p0": float(np.quantile(valid, 0.0)),
                "p25": float(np.quantile(valid, 0.25)),
                "p50": float(np.quantile(valid, 0.50)),
                "p75": float(np.quantile(valid, 0.75)),
                "p100": float(np.quantile(valid, 1.0)),
            },
        })
        uniq = np.unique(valid)
        if uniq.size <= 2 and set(uniq.tolist()).issubset({0.0, 1.0}):
            out["share_zero"] = float(np.mean(valid == 0.0))
            out["share_one"] = float(np.mean(valid == 1.0))
    return out


def _ks_stat(train_values, test_values):
    a = np.sort(np.asarray(train_values, dtype=float))
    b = np.sort(np.asarray(test_values, dtype=float))
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if a.size == 0 or b.size == 0:
        return None
    grid = np.unique(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _psi(train_values, test_values, bins: int = 10):
    a = np.asarray(train_values, dtype=float)
    b = np.asarray(test_values, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if a.size == 0 or b.size == 0:
        return None
    uniq_a = np.unique(a)
    eps = 1e-6
    # Дискретные/бинарные признаки — по долям категорий.
    if (
        uniq_a.size <= 10
        and np.allclose(uniq_a, np.round(uniq_a))
        and float(np.min(uniq_a)) >= 0.0
        and float(np.max(uniq_a)) <= 10.0
    ):
        cats = sorted(set(uniq_a.tolist()) | set(np.unique(b).tolist()))
        total = 0.0
        for cat in cats:
            pa = max(float(np.mean(a == cat)), eps)
            pb = max(float(np.mean(b == cat)), eps)
            total += (pb - pa) * math.log(pb / pa)
        return float(total)
    edges = np.unique(np.quantile(a, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 2:
        return 0.0
    interior = edges[1:-1]

    def _dist(values):
        idx = np.searchsorted(interior, values, side="right")
        counts = np.bincount(idx, minlength=len(interior) + 1)
        return np.maximum(counts.astype(float) / values.size, eps)

    pa = _dist(a)
    pb = _dist(b)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def _feature_drift(train_series, test_series) -> dict:
    a = pd.to_numeric(pd.Series(train_series), errors="coerce").to_numpy(
        dtype=float
    )
    b = pd.to_numeric(pd.Series(test_series), errors="coerce").to_numpy(
        dtype=float
    )
    av = a[~np.isnan(a)]
    bv = b[~np.isnan(b)]
    mean_a = float(np.mean(av)) if av.size else None
    mean_b = float(np.mean(bv)) if bv.size else None
    std_a = float(np.std(av, ddof=0)) if av.size else None
    std_b = float(np.std(bv, ddof=0)) if bv.size else None
    return {
        "train_missing_pct": (
            round(100.0 * float(np.isnan(a).mean()), 3) if a.size else 0.0
        ),
        "test_missing_pct": (
            round(100.0 * float(np.isnan(b).mean()), 3) if b.size else 0.0
        ),
        "mean_diff_test_minus_train": (
            float(mean_b - mean_a)
            if mean_a is not None and mean_b is not None else None
        ),
        "std_ratio_test_over_train": (
            float(std_b / std_a)
            if std_a not in (None, 0.0) and std_b is not None else None
        ),
        "ks": _ks_stat(av, bv),
        "psi": _psi(av, bv),
        "train_constant": (
            bool(np.unique(av).size <= 1) if av.size else None
        ),
        "test_constant": (
            bool(np.unique(bv).size <= 1) if bv.size else None
        ),
    }


def _eda_features(df: pd.DataFrame, features=None) -> dict:
    feats = features or FEATURES
    return {
        feat: _numeric_stats(df[feat].to_numpy())
        for feat in feats
        if feat in df.columns
    }


def _label_summary(df: pd.DataFrame) -> dict:
    out = {"rows": int(len(df))}
    if len(df) == 0:
        return out
    if "label_source" in df.columns:
        out["by_source"] = {
            str(k): int(v)
            for k, v in df["label_source"].value_counts().items()
        }
    if "target" in df.columns:
        out["positives"] = int(df["target"].sum())
        out["target_mean"] = float(df["target"].mean())
        if "label_source" in df.columns:
            out["positives_by_source"] = {
                str(k): int(v)
                for k, v in df.groupby("label_source")["target"].sum().items()
            }
            out["rows_by_source"] = {
                str(k): int(v)
                for k, v in df["label_source"].value_counts().items()
            }
    return out


def _mean_profile(rows):
    vectors = []
    for row in rows:
        vec = _as_embedding(row.get("embedding"))
        if vec is not None:
            vectors.append(vec)
    if not vectors:
        return None
    return np.mean(vectors, axis=0)


def _cosine(vec, profile) -> float:
    if vec is None or profile is None:
        return 0.0
    return cosine_similarity(vec, profile)


def _model_importance_and_shap(model, frame: pd.DataFrame) -> dict:
    result = {
        "catboost_importance": {},
        "shap_mean_abs": None,
        "shap_top_events": [],
        "errors": [],
    }
    if frame is None or len(frame) == 0:
        result["errors"].append("empty frame")
        return result
    try:
        fi = model.get_feature_importance()
        result["catboost_importance"] = {
            str(feat): float(val) for feat, val in zip(FEATURES, fi)
        }
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"importance: {exc}")
    try:
        from catboost import Pool

        X = frame[FEATURES]
        pool = Pool(X)
        shap_vals = model.get_feature_importance(pool, type="ShapValues")
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= len(FEATURES):
            contrib = arr[:, : len(FEATURES)]
            mean_abs = np.mean(np.abs(contrib), axis=0)
            result["shap_mean_abs"] = {
                str(feat): float(val)
                for feat, val in zip(FEATURES, mean_abs)
            }
            preds = model.predict_proba(X)[:, 1]
            strength = np.sum(np.abs(contrib), axis=1)
            top_idx = np.argsort(-strength)[:5]
            top_events = []
            for idx in top_idx:
                i = int(idx)
                row = frame.iloc[i]
                top_events.append({
                    "id": int(row["id"]),
                    "target": (
                        int(row["target"]) if "target" in frame.columns else None
                    ),
                    "label_source": str(row.get("label_source")),
                    "pred": float(preds[i]),
                    "abs_shap_sum": float(strength[i]),
                    "shap": {
                        str(feat): float(contrib[i, j])
                        for j, feat in enumerate(FEATURES)
                    },
                })
            result["shap_top_events"] = top_events
        else:
            result["errors"].append(
                f"unexpected shap shape: {arr.shape}"
            )
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"shap: {exc}")
    return result


def _leakage_checks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta: dict,
    cutoff,
) -> dict:
    def _ids(df):
        return set(int(x) for x in df["id"].tolist()) if len(df) else set()

    train_ids = _ids(train_df)
    test_ids = _ids(test_df)
    sources = (
        train_df["label_source"].value_counts().to_dict()
        if "label_source" in train_df.columns else {}
    )
    sampled_df = (
        train_df[train_df["label_source"] == "sampled"]
        if "label_source" in train_df.columns else train_df.iloc[0:0]
    )
    llm_df = (
        train_df[train_df["label_source"] == "llm"]
        if "label_source" in train_df.columns else train_df.iloc[0:0]
    )
    sampled_ids = _ids(sampled_df)
    llm_ids = _ids(llm_df)
    checks = {
        "features": list(FEATURES),
        "future_time_features_present": [
            f for f in FEATURES
            if f in ("days_left", "days_to_start", "days_to_end", "days_left_at_cutoff")
        ],
        "non_train_predictive_features_present": [
            f for f in FEATURES
            if f in (
                "expert_likes", "matched_tags", "has_image", "source",
                "llm_score", "city_match", "collaborative_score", "llm_status",
            )
        ],
        "train_label_sources": {str(k): int(v) for k, v in sources.items()},
        "train_test_id_overlap": len(train_ids & test_ids),
        "test_label_sources": (
            sorted(set(test_df["label_source"].astype(str).tolist()))
            if len(test_df) and "label_source" in test_df.columns else []
        ),
        "test_llm_status_non_null": (
            int(test_df["llm_status"].notna().sum())
            if len(test_df) and "llm_status" in test_df.columns else 0
        ),
        "test_is_sampled_count": (
            int(test_df["is_sampled"].sum())
            if len(test_df) and "is_sampled" in test_df.columns else 0
        ),
        "sampled_llm_id_overlap": len(sampled_ids & llm_ids),
        "test_sampled_id_overlap": len(test_ids & sampled_ids),
        "test_llm_id_overlap": len(test_ids & llm_ids),
        "test_expert_likes_nonzero": (
            int((test_df["expert_likes"] != 0).sum())
            if len(test_df) and "expert_likes" in test_df.columns else 0
        ),
        "baseline_rank_test_degenerate_zero_expert_likes": (
            bool(
                len(test_df) and "expert_likes" in test_df.columns
                and (test_df["expert_likes"] == 0).all()
            )
        ),
    }
    if "label_source" in train_df.columns and "expert_likes" in train_df.columns:
        expert_train = train_df[train_df["label_source"] == "expert"]
        if len(expert_train):
            ok = True
            if "expert_status" in expert_train.columns:
                expected = (
                    expert_train["expert_status"] == "liked"
                ).astype(int).to_numpy()
                actual = expert_train["expert_likes"].astype(int).to_numpy()
                ok = bool(np.array_equal(expected, actual))
            checks["train_expert_likes_train_only_ok"] = ok
    if len(test_df) and "expert_skip_penalty" in test_df.columns:
        checks["test_expert_skip_penalty_nonzero"] = int(
            (pd.to_numeric(
                test_df["expert_skip_penalty"], errors="coerce"
            ).fillna(0.0) != 0).sum()
        )
    if len(llm_df) and "llm_status" in llm_df.columns:
        checks["llm_uncertain_rows_in_train"] = int(
            (llm_df["llm_status"] == "uncertain").sum()
        )
    if cutoff is not None and len(test_df):
        cutoff_day = cutoff.date() if hasattr(cutoff, "date") else cutoff
        mismatches = 0
        d2s_mismatches = 0
        checked_dates = 0
        for _, rec in test_df.iterrows():
            start = to_date(rec.get("start_date"))
            end = to_date(rec.get("end_date"))
            if start is None and end is None:
                continue
            feats = date_features(
                rec.get("start_date"), rec.get("end_date"), cutoff_day
            )
            expected = feats["is_active_at_cutoff"]
            actual = rec.get("is_active_at_cutoff")
            if actual is None or int(actual) != int(expected):
                mismatches += 1
            expected_d2s = feats["days_to_start_at_cutoff"]
            actual_d2s = rec.get("days_to_start_at_cutoff")
            if expected_d2s != expected_d2s:  # NaN
                if not (actual_d2s is None or actual_d2s != actual_d2s):
                    d2s_mismatches += 1
            elif actual_d2s is None or actual_d2s != actual_d2s or \
                    abs(float(actual_d2s) - float(expected_d2s)) > 1e-9:
                d2s_mismatches += 1
            checked_dates += 1
        checks["date_features_cutoff_mismatches"] = mismatches
        checks["days_to_start_cutoff_mismatches"] = d2s_mismatches
        checks["date_features_checked_rows"] = checked_dates
    if cutoff is not None:
        for name, frame in (("sampled", sampled_df), ("llm", llm_df)):
            if len(frame) and "created_at" in frame.columns:
                created = pd.to_datetime(frame["created_at"])
                checks[f"{name}_created_ge_cutoff"] = int(
                    (created >= cutoff).sum()
                )
            else:
                checks[f"{name}_created_ge_cutoff"] = 0
        experts = _load_experts()
        train_likes = [
            r for r in experts
            if r["ts"] < cutoff and r["expert_status"] == "liked"
        ]
        test_likes = [
            r for r in experts
            if r["ts"] >= cutoff and r["expert_status"] == "liked"
        ]
        prof_train = _mean_profile(train_likes)
        prof_all = _mean_profile(train_likes + test_likes)
        test_rows = [r for r in experts if r["ts"] >= cutoff]
        by_id = {int(r["id"]): r for r in test_rows}
        diffs = []
        max_match_err = 0.0
        checked = 0
        for _, rec in test_df.iterrows():
            row = by_id.get(int(rec["id"]))
            if row is None:
                continue
            vec = _as_embedding(row["embedding"])
            sim_honest = _cosine(vec, prof_train)
            sim_leaky = _cosine(vec, prof_all)
            diffs.append(abs(sim_honest - sim_leaky))
            max_match_err = max(
                max_match_err, abs(float(rec["similarity"]) - sim_honest)
            )
            checked += 1
        checks.update({
            "profile_likes_train": len(train_likes),
            "profile_test_likes_excluded": len(test_likes),
            "similarity_max_diff_if_test_likes_leaked": (
                float(max(diffs)) if diffs else 0.0
            ),
            "similarity_matches_train_only_profile_max_err": float(
                max_match_err
            ),
            "similarity_checked_rows": checked,
            "meta_profile_likes": int(meta.get("profile_likes") or 0),
        })
    return checks


def _leakage_full(full_df: pd.DataFrame) -> dict:
    def _ids(df):
        return set(int(x) for x in df["id"].tolist()) if len(df) else set()

    by_source = {}
    if "label_source" in full_df.columns:
        for src, grp in full_df.groupby("label_source"):
            by_source[str(src)] = _ids(grp)
    expert_ids = by_source.get("expert", set())
    sampled_ids = by_source.get("sampled", set())
    llm_ids = by_source.get("llm", set())
    return {
        "rows_by_source": {
            k: len(v) for k, v in by_source.items()
        },
        "expert_sampled_id_overlap": len(expert_ids & sampled_ids),
        "expert_llm_id_overlap": len(expert_ids & llm_ids),
        "sampled_llm_id_overlap": len(sampled_ids & llm_ids),
        "llm_rows_with_expert_status": (
            int(
                full_df.loc[
                    full_df["label_source"] == "llm", "expert_status"
                ].notna().sum()
            )
            if "label_source" in full_df.columns
            and "expert_status" in full_df.columns else 0
        ),
        "llm_target_matches_llm_status": (
            bool(
                (
                    (
                        full_df.loc[
                            full_df["label_source"] == "llm", "llm_status"
                        ] == "like"
                    ).astype(int).to_numpy()
                    == full_df.loc[
                        full_df["label_source"] == "llm", "target"
                    ].astype(int).to_numpy()
                ).all()
            )
            if "label_source" in full_df.columns
            and "llm_status" in full_df.columns
            and (full_df["label_source"] == "llm").any()
            else None
        ),
    }


def llm_label_diagnostics() -> dict:
    """Корреляции LLM like/skip с признаками (риск «утечки» через признаки)."""
    with engine.connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute(text("""
                SELECT id, llm_status, llm_score, summary, category, llm_genre, city,
                       start_date, end_date, embedding
                FROM events
                WHERE expert_status IS NULL
                  AND llm_status IN ('like', 'skip')
                  AND embedding IS NOT NULL
                ORDER BY id
            """)).mappings().all()
        ]
    experts = _load_experts()
    profile = _mean_profile(
        [r for r in experts if r["expert_status"] == "liked"]
    )
    records = []
    for row in rows:
        features = _row_features(
            row, profile, cutoff_date=date.today()
        )
        record = {
            "target": 1 if row["llm_status"] == "like" else 0,
            "llm_score": row["llm_score"],
            "has_summary": 1 if row["summary"] else 0,
            "summary_len": len(row["summary"] or ""),
        }
        for feat in FEATURES:
            record[feat] = features[feat]
        records.append(record)
    if not records:
        return {"rows": 0}
    frame = pd.DataFrame(records)
    corr = {}
    for col in (
        *FEATURES,
        "llm_score", "has_summary", "summary_len",
    ):
        if col not in frame.columns:
            continue
        values = pd.to_numeric(frame[col], errors="coerce")
        mask = values.notna()
        if int(mask.sum()) >= 3 and values[mask].nunique() > 1:
            corr[col] = float(
                np.corrcoef(
                    values[mask].astype(float),
                    frame.loc[mask, "target"].astype(float),
                )[0, 1]
            )
    return {
        "rows_like_skip": int(len(frame)),
        "like": int(frame["target"].sum()),
        "skip": int((1 - frame["target"]).sum()),
        "pearson_corr_with_llm_like": corr,
        "similarity_stats": _numeric_stats(frame["similarity"]),
        "llm_score_stats": _numeric_stats(frame["llm_score"]),
        "target_mean": float(frame["target"].mean()),
    }


def db_report() -> dict:
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT
                count(*) AS total,
                count(*) FILTER (WHERE summary IS NULL) AS summary_null,
                count(*) FILTER (WHERE category IS NULL) AS category_null,
                count(*) FILTER (WHERE city IS NULL) AS city_null,
                count(*) FILTER (WHERE start_date IS NULL) AS start_date_null,
                count(*) FILTER (WHERE end_date IS NULL) AS end_date_null,
                count(*) FILTER (WHERE embedding IS NULL) AS embedding_null,
                count(*) FILTER (WHERE embedding_source IS NULL)
                    AS embedding_source_null,
                count(*) FILTER (WHERE image_url IS NULL) AS image_url_null,
                count(*) FILTER (WHERE raw_text IS NULL) AS raw_text_null,
                count(*) FILTER (WHERE expert_status = 'liked')
                    AS expert_liked,
                count(*) FILTER (WHERE expert_status = 'skipped')
                    AS expert_skipped,
                count(*) FILTER (WHERE expert_status = 'rejected')
                    AS rejected,
                count(*) FILTER (WHERE expert_status IS NULL) AS expert_null,
                count(*) FILTER (WHERE expert_status IS NOT NULL
                    AND llm_status IS NOT NULL) AS expert_llm_overlap,
                count(*) FILTER (WHERE expert_status IS NULL
                    AND llm_status IS NOT NULL) AS llm_done,
                count(*) FILTER (WHERE expert_status IS NULL
                    AND llm_status = 'like') AS llm_like,
                count(*) FILTER (WHERE expert_status IS NULL
                    AND llm_status = 'skip') AS llm_skip,
                count(*) FILTER (WHERE expert_status IS NULL
                    AND llm_status = 'uncertain') AS llm_uncertain,
                count(*) FILTER (WHERE expert_status IS NULL
                    AND llm_status IS NULL) AS llm_remaining
            FROM events
        """)).mappings().one()
        emb_sources = conn.execute(text("""
            SELECT COALESCE(embedding_source, 'NULL') AS embedding_source,
                   count(*) AS n,
                   count(*) FILTER (WHERE embedding IS NULL) AS embedding_null,
                   count(*) FILTER (WHERE summary IS NULL) AS summary_null,
                   count(*) FILTER (WHERE category IS NULL) AS category_null
            FROM events
            GROUP BY 1 ORDER BY n DESC
        """)).mappings().all()
        dup_titles = conn.execute(text("""
            SELECT COALESCE(sum(c - 1), 0) AS extra_rows,
                   count(*) AS groups
            FROM (
                SELECT lower(btrim(title)) AS t, count(*) AS c
                FROM events
                WHERE title IS NOT NULL AND btrim(title) <> ''
                GROUP BY 1 HAVING count(*) > 1
            ) AS d
        """)).mappings().one()
        dup_urls = conn.execute(text("""
            SELECT COALESCE(sum(c - 1), 0) AS extra_rows,
                   count(*) AS groups
            FROM (
                SELECT url, count(*) AS c
                FROM events
                WHERE url IS NOT NULL AND btrim(url) <> ''
                GROUP BY 1 HAVING count(*) > 1
            ) AS d
        """)).mappings().one()
        llm_by_status = conn.execute(text("""
            SELECT COALESCE(llm_status, 'NULL') AS llm_status,
                   count(*) AS n,
                   count(*) FILTER (WHERE summary IS NOT NULL)
                       AS summary_present,
                   count(*) FILTER (WHERE category IS NOT NULL)
                       AS category_present,
                   count(*) FILTER (WHERE city IS NOT NULL) AS city_present,
                   round(avg(length(summary))) AS avg_summary_len
            FROM events
            WHERE expert_status IS NULL
            GROUP BY 1 ORDER BY n DESC
        """)).mappings().all()
    return {
        "events": dict(row),
        "embedding_source": [dict(r) for r in emb_sources],
        "duplicate_titles": dict(dup_titles),
        "duplicate_urls": dict(dup_urls),
        "llm_by_status": [dict(r) for r in llm_by_status],
    }


def _importance_summary(splits: dict) -> dict:
    summary = {}
    for key in ("catboost_importance", "shap_mean_abs"):
        per_feature = {}
        for feat in FEATURES:
            values = []
            for split in splits.values():
                block = split["importance"].get(key)
                if block and feat in block:
                    values.append(float(block[feat]))
            if not values:
                continue
            per_feature[feat] = {
                "mean": float(statistics.mean(values)),
                "min": float(min(values)),
                "max": float(max(values)),
                "std": (
                    float(statistics.stdev(values))
                    if len(values) > 1 else 0.0
                ),
            }
        summary[key] = per_feature
    return summary


def evaluate_with_diagnostics(
    *,
    include_llm_labels: bool,
    llm_weight: float,
    llm_cap_ratio: float,
    pool_negatives: bool = False,
    neg_sample_ratio: int = 5,
) -> dict:
    if llm_weight <= 0:
        include_llm_labels = False
    cutoffs = temporal_cutoffs()
    splits = {}
    for name, cutoff in cutoffs.items():
        train_df, test_df, meta = build_split(
            cutoff_time=cutoff,
            neg_sample_ratio=neg_sample_ratio,
            pool_negatives=pool_negatives,
            include_llm_labels=include_llm_labels,
            llm_weight=llm_weight,
            llm_cap_ratio=llm_cap_ratio,
            rng_seed=42,
            split_name=name,
        )
        if len(test_df) == 0 or len(train_df) == 0:
            print(f"[{name}] пустой train/test — срез пропущен")
            continue
        model = tr._train_model(train_df)
        preds = model.predict_proba(test_df[FEATURES])[:, 1]
        y_test = test_df["target"].to_numpy()
        order_cat = np.argsort(-np.asarray(preds), kind="stable")
        sim_order, rank_order, retrieval_order = tr._test_orders(test_df)
        metrics = {}
        for prefix, order in (
            ("catboost", order_cat),
            ("baseline_similarity", sim_order),
            ("baseline_rank", rank_order),
            ("baseline_retrieval", retrieval_order),
        ):
            metrics[f"{prefix}_ndcg10"] = tr._ndcg_at_k(
                y_test, order, k=10
            )
            for metric_name, value in tr._ranking_metrics(
                y_test, order
            ).items():
                metrics[f"{prefix}_{metric_name}"] = value
        best_baseline = max(
            metrics["baseline_similarity_ndcg10"],
            metrics["baseline_rank_ndcg10"],
            metrics["baseline_retrieval_ndcg10"],
        )
        metrics["delta_vs_best_baseline"] = (
            metrics["catboost_ndcg10"] - best_baseline
        )
        importance = _model_importance_and_shap(model, train_df)
        eda = {
            "train": _eda_features(train_df),
            "test": _eda_features(test_df),
            "drift": {
                feat: _feature_drift(train_df[feat], test_df[feat])
                for feat in FEATURES
                if feat in train_df.columns and feat in test_df.columns
            },
            "labels_train": _label_summary(train_df),
            "labels_test": _label_summary(test_df),
        }
        leakage = _leakage_checks(train_df, test_df, meta, cutoff)
        splits[name] = {
            "meta": {
                **meta,
                "cutoff_time": (
                    cutoff.isoformat()
                    if hasattr(cutoff, "isoformat") else cutoff
                ),
            },
            "metrics": metrics,
            "eda": eda,
            "importance": importance,
            "leakage": leakage,
        }
        fi_text = ", ".join(
            f"{k}={v:.1f}"
            for k, v in importance["catboost_importance"].items()
        )
        shap_text = (
            ", ".join(
                f"{k}={v:.4f}"
                for k, v in importance["shap_mean_abs"].items()
            )
            if importance.get("shap_mean_abs") else "n/a"
        )
        print(
            f"[{name}] CatBoost={metrics['catboost_ndcg10']:.4f} | "
            f"best_base_delta={metrics['delta_vs_best_baseline']:+.4f} | "
            f"P@10={metrics['catboost_precision10']:.3f} "
            f"R@10={metrics['catboost_recall10']:.3f} "
            f"MRR={metrics['catboost_mrr']:.3f} "
            f"AUC={metrics['catboost_auc']:.3f}"
        )
        print(f"[{name}] importance: {fi_text} | SHAP mean|v|: {shap_text}")

    full_df = build_dataset(
        neg_sample_ratio=neg_sample_ratio,
        pool_negatives=pool_negatives,
        include_llm_labels=include_llm_labels,
        llm_weight=llm_weight,
        llm_cap_ratio=llm_cap_ratio,
        rng_seed=42,
    )
    full_info = {
        "rows": int(len(full_df)),
        "labels": _label_summary(full_df),
        "eda": _eda_features(full_df),
        "importance": None,
        "leakage": _leakage_full(full_df),
    }
    if len(full_df) > 0:
        full_model = tr._train_model(full_df)
        full_info["importance"] = _model_importance_and_shap(
            full_model, full_df
        )
        fi_full = ", ".join(
            f"{k}={v:.1f}"
            for k, v in full_info["importance"]["catboost_importance"].items()
        )
        shap_full = full_info["importance"].get("shap_mean_abs") or {}
        print(
            "Full model importance: "
            + fi_full
            + " | SHAP mean|v|: "
            + ", ".join(f"{k}={v:.4f}" for k, v in shap_full.items())
        )
    return {
        "config": {
            "include_llm_labels": bool(include_llm_labels),
            "llm_weight": float(llm_weight) if include_llm_labels else 0.0,
            "llm_cap_ratio": (
                float(llm_cap_ratio) if include_llm_labels else 0.0
            ),
            "neg_sample_ratio": int(neg_sample_ratio),
            "pool_negatives": bool(pool_negatives),
            "features": list(FEATURES),
        },
        "splits": splits,
        "importance_summary": _importance_summary(splits),
        "full": full_info,
        "llm_label_diagnostics": llm_label_diagnostics(),
        "db_report": db_report(),
    }


def _print_db_report(report: dict) -> None:
    ev = report["events"]
    print(
        "БД: total={total} | NULL summary={summary_null} category="
        "{category_null} city={city_null} start_date={start_date_null} "
        "end_date={end_date_null} embedding={embedding_null}".format(**ev)
    )
    print(
        "БД: expert liked={expert_liked} skipped={expert_skipped} "
        "rejected={rejected} | llm done={llm_done} like={llm_like} "
        "skip={llm_skip} uncertain={llm_uncertain} remaining="
        "{llm_remaining} | overlap expert×llm={expert_llm_overlap}".format(
            **ev
        )
    )
    print("БД: embedding_source:", report["embedding_source"])
    print(
        "БД: дубли title groups={groups} extra_rows={extra_rows}; "
        "url groups={ugroups} extra_rows={uextra}".format(
            groups=report["duplicate_titles"]["groups"],
            extra_rows=report["duplicate_titles"]["extra_rows"],
            ugroups=report["duplicate_urls"]["groups"],
            uextra=report["duplicate_urls"]["extra_rows"],
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Диагностика ранкера: EDA, importance/SHAP, утечки, метрики"
    )
    parser.add_argument(
        "--with-llm-labels",
        action="store_true",
        help="включить LLM-псевдо-метки в train (как в train_ranker)",
    )
    parser.add_argument(
        "--llm-weight",
        type=float,
        default=LLM_LABEL_WEIGHT,
        help=f"вес LLM-меток (по умолчанию {LLM_LABEL_WEIGHT}; 0 — без LLM)",
    )
    parser.add_argument(
        "--llm-cap-ratio",
        type=float,
        default=1.0,
        help="cap суммарного веса LLM относительно экспертных train-строк",
    )
    parser.add_argument(
        "--hard-negatives",
        action="store_true",
        help="sampled-негативы только из актуального пула",
    )
    parser.add_argument(
        "--json-out",
        default="models/diagnostics.json",
        help="куда сохранить полный JSON-отчёт",
    )
    args = parser.parse_args()

    result = evaluate_with_diagnostics(
        include_llm_labels=args.with_llm_labels,
        llm_weight=args.llm_weight,
        llm_cap_ratio=args.llm_cap_ratio,
        pool_negatives=args.hard_negatives,
    )
    _print_db_report(result["db_report"])
    print("LLM-метки: корреляции с признаками:", result["llm_label_diagnostics"])
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Диагностика сохранена: {out_path}")


if __name__ == "__main__":
    main()
