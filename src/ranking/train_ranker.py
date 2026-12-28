"""Обучение и версионирование CatBoost-ранкера.

Оценка честная: временные срезы 60/40, 70/30, 80/20 (по labeled_at) и
«до/после 22.12»; профиль similarity считается только по train-лайкам,
тест — только экспертные метки (LLM и sampled в тест не попадают).
Baselines на том же test:
  * baseline_similarity — текущая content-based выдача (similarity+дата);
  * baseline_rank — cold-start порядок (популярность эксперта в train+дата);
  * baseline_retrieval — retrieval.baseline_rank (даты/effective_end).
Гейт промоута: CatBoost выше лучшего baseline на всех срезах (>= 3) и
средний прирост NDCG@10 >= RANKER_MIN_NDCG_GAIN (0.02).

Артефакты: models/<ranker_vN>/model.cbm, metadata.json, models/registry.json.
RANKER_ENABLED автоматически не включается. Повторное обучение:
  python -m src.ranking.train_ranker --auto  # только если +50 экспертных меток
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from datetime import date, datetime

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sqlalchemy import text

import config
from config import LLM_LABEL_WEIGHT
from src.database.db import engine
from src.ranking import model_registry
from src.ranking.build_dataset import (
    FEATURES,
    build_dataset,
    build_split,
    temporal_cutoffs,
)
from src.ranking.retrieval import baseline_rank

CATBOOST_PARAMS = {
    "iterations": 100,
    "depth": 3,
    "learning_rate": 0.1,
    "random_seed": 42,
    "thread_count": 1,
    "verbose": 0,
    "allow_writing_files": False,
}


def _expert_labeled_count() -> int:
    with engine.connect() as conn:
        return int(conn.execute(text("""
            SELECT count(*) FROM events
            WHERE expert_status IN ('liked', 'skipped')
        """)).scalar() or 0)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except Exception:
        return None


def _ndcg_at_k(y_true, order, k: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    ranked = y[np.asarray(order, dtype=int)][:k]
    if ranked.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, ranked.size + 2))
    dcg = float(np.sum((2.0 ** ranked - 1.0) * discounts))
    ideal = np.sort(y)[::-1][:k]
    if ideal.size == 0:
        return 0.0
    idcg = float(
        np.sum(
            (2.0 ** ideal - 1.0)
            / np.log2(np.arange(2, ideal.size + 2))
        )
    )
    return dcg / idcg if idcg > 0 else 0.0


def _auc_from_order(y_true, order) -> float:
    """ROC AUC по порядку ранжирования (без sklearn; ties по порядку)."""
    y = np.asarray(y_true, dtype=int)
    order = np.asarray(order, dtype=int)
    n = y.size
    pos = int(y.sum())
    neg = n - pos
    if pos == 0 or neg == 0:
        return 0.5
    # Позиции положительных в порядке выдачи (0 = лучший).
    pos_positions = [i for i, idx in enumerate(order) if y[idx] == 1]
    wins = 0.0
    for rank, p in enumerate(pos_positions):
        positives_after = len(pos_positions) - rank - 1
        negatives_after = (n - 1 - p) - positives_after
        wins += negatives_after
    return float(wins / (pos * neg))


def _ranking_metrics(y_true, order, k: int = 10) -> dict:
    """Precision@k, Recall@k, MRR (первый релевантный) и AUC."""
    y = np.asarray(y_true, dtype=int)
    order = np.asarray(order, dtype=int)
    ranked = y[order]
    n = ranked.size
    rel_total = int(y.sum())
    top = ranked[: min(k, n)]
    hits = int(top.sum())
    precision = float(hits / top.size) if top.size else 0.0
    recall = float(hits / rel_total) if rel_total else 0.0
    mrr = 0.0
    for pos, val in enumerate(ranked):
        if val == 1:
            mrr = 1.0 / float(pos + 1)
            break
    return {
        "precision10": precision,
        "recall10": recall,
        "mrr": mrr,
        "auc": _auc_from_order(y, order),
    }


def _test_orders(test_df: pd.DataFrame):
    """Порядки (индексы строк test_df) для двух baseline-выдач."""
    records = test_df.to_dict("records")
    n = len(records)

    # Текущая content-based выдача (feed.py): similarity DESC NULLS LAST,
    # start_date ASC NULLS LAST, id ASC.
    sim_index = list(range(n))
    sim_index.sort(key=lambda i: (
        0 if records[i].get("similarity") is not None else 1,
        -float(records[i].get("similarity") or 0.0),
        0 if records[i].get("start_date") is not None else 1,
        records[i].get("start_date") or datetime.max,
        int(records[i]["id"]),
    ))

    # Cold-start выдача: популярность эксперта (train) DESC, start_date ASC, id.
    rank_index = list(range(n))
    rank_index.sort(key=lambda i: (
        -int(records[i].get("expert_likes") or 0),
        0 if records[i].get("start_date") is not None else 1,
        records[i].get("start_date") or datetime.max,
        int(records[i]["id"]),
    ))

    # retrieval.baseline_rank(): даты/effective_end/id.
    retrieval_rows = [
        {
            "id": int(records[i]["id"]),
            "start_date": records[i].get("start_date"),
            "end_date": records[i].get("end_date"),
        }
        for i in range(n)
    ]
    ordered_retrieval = baseline_rank(retrieval_rows, today=date.today())
    id_to_idx = {int(records[i]["id"]): i for i in range(n)}
    retrieval_index = [
        id_to_idx[int(r["id"])] for r in ordered_retrieval
        if int(r["id"]) in id_to_idx
    ]
    return sim_index, rank_index, retrieval_index


def _metrics_summary(per_split: dict) -> dict:
    rankers = (
        "catboost",
        "baseline_similarity",
        "baseline_rank",
        "baseline_retrieval",
    )
    extra = []
    for ranker in rankers:
        extra.extend([
            f"{ranker}_precision10",
            f"{ranker}_recall10",
            f"{ranker}_mrr",
            f"{ranker}_auc",
        ])
    metric_names = [
        "catboost_ndcg10",
        "baseline_similarity_ndcg10",
        "baseline_rank_ndcg10",
        "baseline_retrieval_ndcg10",
        "delta_vs_similarity",
        "delta_vs_rank",
        "delta_vs_retrieval",
        "delta_vs_best_baseline",
        *extra,
    ]
    summary = {}
    for name in metric_names:
        values = [
            float(metrics[name])
            for metrics in per_split.values()
            if name in metrics
        ]
        if not values:
            continue
        summary[name] = {
            "mean": float(statistics.mean(values)),
            "min": float(min(values)),
            "max": float(max(values)),
            "std": (
                float(statistics.stdev(values))
                if len(values) > 1 else 0.0
            ),
        }
    return summary


def _train_model(train_df: pd.DataFrame):
    model = CatBoostClassifier(**CATBOOST_PARAMS)
    model.fit(
        train_df[FEATURES],
        train_df["target"],
        sample_weight=train_df["sample_weight"].astype(float).to_numpy(),
    )
    return model


def evaluate_temporal_splits(
    *,
    include_llm_labels: bool,
    llm_weight: float,
    llm_cap_ratio: float,
    neg_sample_ratio: int = 5,
    pool_negatives: bool = False,
) -> tuple[dict, dict]:
    """Обучает модель на каждом срезе и считает NDCG@10 на экспертных test."""
    cutoffs = temporal_cutoffs()
    per_split = {}
    split_meta = {}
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
        model = _train_model(train_df)
        preds = model.predict_proba(test_df[FEATURES])[:, 1]
        y_test = test_df["target"].to_numpy()
        order_cat = np.argsort(-np.asarray(preds), kind="stable")
        sim_order, rank_order, retrieval_order = _test_orders(test_df)

        catboost_ndcg = _ndcg_at_k(y_test, order_cat, k=10)
        sim_ndcg = _ndcg_at_k(y_test, sim_order, k=10)
        rank_ndcg = _ndcg_at_k(y_test, rank_order, k=10)
        retrieval_ndcg = _ndcg_at_k(y_test, retrieval_order, k=10)
        best_baseline = max(sim_ndcg, rank_ndcg, retrieval_ndcg)
        metrics = {
            "catboost_ndcg10": catboost_ndcg,
            "baseline_similarity_ndcg10": sim_ndcg,
            "baseline_rank_ndcg10": rank_ndcg,
            "baseline_retrieval_ndcg10": retrieval_ndcg,
            "delta_vs_similarity": catboost_ndcg - sim_ndcg,
            "delta_vs_rank": catboost_ndcg - rank_ndcg,
            "delta_vs_retrieval": catboost_ndcg - retrieval_ndcg,
            "delta_vs_best_baseline": catboost_ndcg - best_baseline,
        }
        for prefix, order in (
            ("catboost", order_cat),
            ("baseline_similarity", sim_order),
            ("baseline_rank", rank_order),
            ("baseline_retrieval", retrieval_order),
        ):
            for metric_name, value in _ranking_metrics(y_test, order).items():
                metrics[f"{prefix}_{metric_name}"] = value
        per_split[name] = metrics
        split_meta[name] = {
            **meta,
            "cutoff_time": (
                cutoff.isoformat() if hasattr(cutoff, "isoformat") else cutoff
            ),
        }
        print(
            f"[{name}] CatBoost={catboost_ndcg:.4f} | "
            f"baseline_sim={sim_ndcg:.4f} | baseline_rank={rank_ndcg:.4f} | "
            f"baseline_retrieval={retrieval_ndcg:.4f} | "
            f"delta_best={catboost_ndcg - best_baseline:+.4f}"
        )
        print(
            f"[{name}] P@10/R@10/MRR/AUC: "
            f"CatBoost="
            f"{metrics['catboost_precision10']:.3f}/"
            f"{metrics['catboost_recall10']:.3f}/"
            f"{metrics['catboost_mrr']:.3f}/"
            f"{metrics['catboost_auc']:.3f} | "
            f"sim={metrics['baseline_similarity_precision10']:.3f}/"
            f"{metrics['baseline_similarity_recall10']:.3f}/"
            f"{metrics['baseline_similarity_mrr']:.3f}/"
            f"{metrics['baseline_similarity_auc']:.3f} | "
            f"rank={metrics['baseline_rank_precision10']:.3f}/"
            f"{metrics['baseline_rank_recall10']:.3f}/"
            f"{metrics['baseline_rank_mrr']:.3f}/"
            f"{metrics['baseline_rank_auc']:.3f} | "
            f"retrieval={metrics['baseline_retrieval_precision10']:.3f}/"
            f"{metrics['baseline_retrieval_recall10']:.3f}/"
            f"{metrics['baseline_retrieval_mrr']:.3f}/"
            f"{metrics['baseline_retrieval_auc']:.3f}"
        )

    summary = _metrics_summary(per_split)
    if summary:
        s = summary
        print(
            "Сводка по срезам: "
            f"CatBoost mean={s['catboost_ndcg10']['mean']:.4f} "
            f"min={s['catboost_ndcg10']['min']:.4f} "
            f"std={s['catboost_ndcg10']['std']:.4f} | "
            f"baseline_sim mean={s['baseline_similarity_ndcg10']['mean']:.4f} | "
            f"baseline_rank mean={s['baseline_rank_ndcg10']['mean']:.4f} | "
            f"baseline_retrieval mean={s['baseline_retrieval_ndcg10']['mean']:.4f} | "
            f"delta_best mean={s['delta_vs_best_baseline']['mean']:+.4f} "
            f"min={s['delta_vs_best_baseline']['min']:+.4f}"
        )
    return per_split, {"summary": summary, "splits": split_meta}


def _gate(per_split: dict, summary: dict) -> dict:
    reasons = []
    if not per_split:
        reasons.append("нет ни одного временного среза")
    min_splits = int(getattr(config, "RANKER_MIN_SPLITS", 3))
    min_gain = float(getattr(config, "RANKER_MIN_NDCG_GAIN", 0.02))
    if len(per_split) < min_splits:
        reasons.append(
            f"срезов {len(per_split)} < RANKER_MIN_SPLITS={min_splits}"
        )
    worse = []
    for name, metrics in per_split.items():
        if metrics["delta_vs_best_baseline"] <= 0:
            worse.append(
                f"{name}: {metrics['delta_vs_best_baseline']:+.4f}"
            )
    if worse:
        reasons.append(
            "CatBoost не выше лучшего baseline на срезах: " + ", ".join(worse)
        )
    mean_delta = (
        summary.get("delta_vs_best_baseline", {}).get("mean", -1.0)
        if summary else -1.0
    )
    if mean_delta < min_gain:
        reasons.append(
            f"средний прирост {mean_delta:+.4f} < {min_gain:.2f}"
        )
    return {
        "min_ndcg_gain": min_gain,
        "min_splits": min_splits,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def _run(
    *,
    include_llm_labels: bool,
    llm_weight: float,
    llm_cap_ratio: float,
    pool_negatives: bool,
    eval_only: bool,
    auto: bool,
    auto_threshold: int,
    requested_version: str | None,
) -> int:
    if llm_weight <= 0:
        include_llm_labels = False
    expert_count = _expert_labeled_count()
    print(
        f"Экспертных меток в БД: {expert_count}; LLM-метки: "
        f"{'вкл' if include_llm_labels else 'выкл'} "
        f"(weight={llm_weight}, cap_ratio={llm_cap_ratio})."
    )

    if auto:
        registry = model_registry.load_registry()
        last_count = int(registry.get("last_trained_expert_count") or 0)
        if registry.get("versions") and expert_count - last_count < int(auto_threshold):
            print(
                f"Автопереобучение пропущено: новых экспертных меток "
                f"{expert_count - last_count} < {auto_threshold} "
                f"(последнее обучение на {last_count})."
            )
            return 0
        print(
            f"Автопереобучение: новых экспертных меток "
            f"{expert_count - last_count} >= {auto_threshold}."
        )

    per_split, eval_info = evaluate_temporal_splits(
        include_llm_labels=include_llm_labels,
        llm_weight=llm_weight,
        llm_cap_ratio=llm_cap_ratio,
        pool_negatives=pool_negatives,
    )
    summary = eval_info["summary"]
    gate = _gate(per_split, summary)
    print(
        "Гейт промоута: "
        f"{'PASSED' if gate['passed'] else 'FAILED'}"
        + (f" ({'; '.join(gate['reasons'])})" if gate["reasons"] else "")
    )

    if eval_only:
        print("eval-only: артефакты и registry не изменяются.")
        payload = {
            "expert_count": expert_count,
            "include_llm_labels": include_llm_labels,
            "llm_weight": llm_weight if include_llm_labels else 0.0,
            "llm_cap_ratio": llm_cap_ratio if include_llm_labels else 0.0,
            "metrics": eval_info,
            "gate": gate,
        }
        print("EVAL_JSON=" + json.dumps(payload, ensure_ascii=False, default=str))
        return 0

    # Финальная модель на всех экспертных метках (+ LLM при включении).
    print("Обучение финальной версии на полных данных...")
    train_df = build_dataset(
        neg_sample_ratio=5,
        pool_negatives=pool_negatives,
        include_llm_labels=include_llm_labels,
        llm_weight=llm_weight,
        llm_cap_ratio=llm_cap_ratio,
        rng_seed=42,
    )
    if train_df is None or len(train_df) == 0:
        print("Нет данных для обучения финальной модели.")
        return 1
    final_model = _train_model(train_df)
    feature_importance = {
        str(name): float(value)
        for name, value in zip(
            FEATURES, final_model.get_feature_importance()
        )
    }
    print(
        "Feature importance (финальная модель): "
        + ", ".join(
            f"{name}={value:.3f}"
            for name, value in feature_importance.items()
        )
    )

    registry = model_registry.load_registry()
    if requested_version:
        version = model_registry.validate_version(requested_version)
        if model_registry.find_version_entry(registry, version) is not None:
            print(f"Версия {version} уже существует в registry; выберите другую.")
            return 1
    else:
        version = model_registry.next_version(registry)
    vdir = model_registry.version_dir(version, create=True)
    model_file = vdir / "model.cbm"
    final_model.save_model(str(model_file))

    train_counts = (
        train_df["label_source"].value_counts().to_dict()
        if len(train_df) else {}
    )
    metadata = {
        "version": version,
        "created_at": model_registry.utc_now_iso(),
        "git_commit": _git_commit(),
        "artifact": str(model_file),
        "features": list(FEATURES),
        "feature_importance": feature_importance,
        "catboost_params": dict(CATBOOST_PARAMS),
        "expert_count": expert_count,
        "include_llm_labels": bool(include_llm_labels),
        "llm_weight": float(llm_weight) if include_llm_labels else 0.0,
        "llm_cap_ratio": (
            float(llm_cap_ratio) if include_llm_labels else 0.0
        ),
        "neg_sample_ratio": 5,
        "pool_negatives": bool(pool_negatives),
        "train_rows": int(len(train_df)),
        "train_counts": {
            "expert": int(train_counts.get("expert", 0)),
            "sampled": int(train_counts.get("sampled", 0)),
            "llm": int(train_counts.get("llm", 0)),
        },
        "splits": eval_info["splits"],
        "metrics": {
            "per_split": per_split,
            "summary": summary,
        },
        "baselines": {
            "baseline_similarity": "текущая content-based выдача: "
                                   "similarity(train-profile) DESC, "
                                   "start_date ASC NULLS LAST, id ASC",
            "baseline_rank": "cold-start: expert_likes(train) DESC, "
                             "start_date ASC NULLS LAST, id ASC",
            "baseline_retrieval": "retrieval.baseline_rank(): "
                                  "anchor/max(start_date,today), "
                                  "effective_end_date, id",
        },
        "gate": gate,
        "decision": "promoted" if gate["passed"] else "rejected",
        "notes": (
            "LLM-метки используются только в train (expert_status IS NULL, "
            "like/skip, вес llm_weight, cap), uncertain исключён; "
            "тест — только expert liked/skipped после cutoff; "
            "RANKER_ENABLED автоматически не включается."
        ),
    }
    model_registry.record_version(metadata)
    print(
        f"Сохранена версия {version}: {model_file}; "
        f"решение={metadata['decision']}; "
        f"active_version={model_registry.load_registry().get('active_version') or 'baseline'}"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение CatBoost-ранкера")
    parser.add_argument(
        "--hard-negatives",
        action="store_true",
        help="сэмплировать негативы только из актуального пула, а не из архива",
    )
    parser.add_argument(
        "--with-llm-labels",
        action="store_true",
        help="добавить llm_status like/skip (expert_status IS NULL) в train "
             "с пониженным весом (warm-start); uncertain исключён",
    )
    parser.add_argument(
        "--llm-weight",
        type=float,
        default=LLM_LABEL_WEIGHT,
        help=f"вес LLM-псевдо-меток (по умолчанию {LLM_LABEL_WEIGHT}; 0 — без LLM)",
    )
    parser.add_argument(
        "--llm-cap-ratio",
        type=float,
        default=1.0,
        help="cap суммарного веса LLM <= ratio * вес экспертных train-строк "
             "(сабсэмплирование; 0 — без cap; по умолчанию 1.0)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="только прогнать временные срезы и метрики, не сохранять модель",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="обучать новую версию только если с прошлого обучения "
             "появилось >= --auto-threshold экспертных меток",
    )
    parser.add_argument(
        "--auto-threshold",
        type=int,
        default=50,
        help="порог новых экспертных меток для --auto (по умолчанию 50)",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="явное имя версии (ranker_vN); по умолчанию следующий номер",
    )
    args = parser.parse_args()
    code = _run(
        include_llm_labels=args.with_llm_labels,
        llm_weight=args.llm_weight,
        llm_cap_ratio=args.llm_cap_ratio,
        pool_negatives=args.hard_negatives,
        eval_only=args.eval_only,
        auto=args.auto,
        auto_threshold=args.auto_threshold,
        requested_version=args.version,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
