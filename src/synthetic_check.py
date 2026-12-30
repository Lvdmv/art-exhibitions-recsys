"""Проверки пайплайна на синтетических пользователях (только отладка).

collab — обучает ItemKNN и ALS на синтетических like/click, оценивает
holdout-рекомендации (recall/hit/MRR@10) и печатает примеры.
ranker — строит признаки как в predictor (4 фичи), обучает CatBoost на
синтетических like/click vs skip, оценивает AUC/NDCG на отложенных
синтетических пользователях; модель не сохраняется никуда.

Запуск:
    python -m src.synthetic_check collab
    python -m src.synthetic_check ranker
    python -m src.synthetic_check all
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import ndcg_score, roc_auc_score
from sqlalchemy import text

import config
from src.database.db import engine
from src.ranking import retrieval
from src.ranking.build_dataset import FEATURES
from src.ranking.collab import ALSModel, ItemKNNModel
from src.ranking.features import date_features
from src.ranking.serving import event_is_contemporary

_POSITIVE_ACTIONS = ("like", "click")


def check_collab_gate() -> dict:
    """Проверка гейта collaborative: флаг, число реальных пользователей,
    синтетика не смешивается с реальными, fallback при выключенном флаге."""
    with engine.connect() as conn:
        real_users = conn.execute(text("""
            SELECT count(DISTINCT user_id)
            FROM user_interactions
            WHERE is_synthetic = FALSE
        """)).scalar() or 0
        synthetic_users = conn.execute(text("""
            SELECT count(DISTINCT user_id)
            FROM user_interactions
            WHERE is_synthetic = TRUE
        """)).scalar() or 0
        sample_user = conn.execute(text("""
            SELECT user_id
            FROM user_interactions
            WHERE is_synthetic = FALSE
            ORDER BY user_id
            LIMIT 1
        """)).scalar()
    enabled = bool(getattr(config, "COLLAB_ENABLED", False))
    min_users = int(getattr(config, "COLLAB_MIN_REAL_USERS", 3))
    result = None
    if sample_user is not None:
        result = retrieval.retrieve_collaborative_candidates(
            int(sample_user), limit=5
        )
    print(
        f"Гейт collaborative: COLLAB_ENABLED={enabled}, "
        f"COLLAB_MIN_REAL_USERS={min_users}, реальных пользователей={real_users}, "
        f"синтетических пользователей={synthetic_users}, "
        f"кандидатов для user={sample_user}: "
        f"{len(result) if result else 0}"
        + (
            " (выключен/недостаточно реальных — fallback на content-based)"
            if result is None
            else ""
        )
    )
    return {
        "enabled": enabled,
        "min_real_users": min_users,
        "real_users": int(real_users),
        "synthetic_users": int(synthetic_users),
        "candidates": len(result) if result else 0,
    }


def _load_synthetic_interactions():
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT ui.user_id, ui.event_id, ui.action, ui.meta,
                   e.category, e.llm_genre, e.city, e.start_date, e.end_date,
                   e.embedding
            FROM user_interactions ui
            JOIN events e ON e.id = ui.event_id
            WHERE ui.is_synthetic = TRUE
              AND ui.source = 'synthetic'
              AND ui.action IN ('like', 'click', 'skip')
            ORDER BY ui.user_id, ui.event_id, ui.action
        """)).mappings().all()
    return [dict(r) for r in rows]


def _as_vec(value):
    if value is None:
        return None
    if isinstance(value, str):
        return np.asarray(json.loads(value), dtype=float)
    return np.asarray(value, dtype=float)


def check_collab(limit_k: int = 10, seed: int = 42) -> dict:
    rows = _load_synthetic_interactions()
    if not rows:
        print("Нет синтетических действий. Сначала: python -m src.synthetic_users")
        return {}

    positives = defaultdict(dict)  # user -> {event: weight}
    all_items = set()
    for row in rows:
        all_items.add(int(row["event_id"]))
        if row["action"] in _POSITIVE_ACTIONS:
            positives[int(row["user_id"])][int(row["event_id"])] = 1.0
    users = sorted(positives)
    if not users:
        print("Нет положительных синтетических действий (like/click).")
        return {}

    # Holdout: ~20% позитивов каждого пользователя (как минимум 1, если >=2).
    train_by_user = {}
    test_by_user = {}
    rng = random.Random(seed)
    for user_id in users:
        items = sorted(positives[user_id])
        if len(items) >= 2:
            n_test = max(1, round(len(items) * 0.2))
            test_items = set(rng.sample(items, n_test))
        else:
            test_items = set()
        train_items = {i: 1.0 for i in items if i not in test_items}
        if train_items:
            train_by_user[user_id] = train_items
            if test_items:
                test_by_user[user_id] = test_items

    train_rows = [
        (user_id, event_id, weight)
        for user_id, items in train_by_user.items()
        for event_id, weight in items.items()
    ]
    candidate_ids = set(all_items)
    # Добавляем другие события, чтобы рекомендации не были только из истории.
    with engine.connect() as conn:
        extra = conn.execute(text("""
            SELECT id FROM events
            WHERE embedding IS NOT NULL
              AND (expert_status IS NULL OR expert_status <> 'rejected')
        """)).scalars().all()
    candidate_ids.update(int(i) for i in extra)
    candidate_ids = sorted(candidate_ids)

    print(
        f"Синтетика: действий={len(rows)}, пользователей={len(users)}, "
        f"позитивов={sum(len(v) for v in positives.values())}, "
        f"train_users={len(train_by_user)}, test_users={len(test_by_user)}, "
        f"кандидатов={len(candidate_ids)}."
    )

    def evaluate(name, recommend_fn):
        hits = 0
        total = 0
        users_hit = 0
        rr_sum = 0.0
        invalid = 0
        for user_id, test_items in test_by_user.items():
            train_items = train_by_user[user_id]
            recs = recommend_fn(user_id, train_items)
            rec_ids = [int(r["id"]) for r in recs]
            if any(rid in train_items for rid in rec_ids):
                invalid += 1
            for item in test_items:
                total += 1
                if item in rec_ids[:limit_k]:
                    hits += 1
            if any(item in rec_ids[:limit_k] for item in test_items):
                users_hit += 1
                rr_sum += 1.0 / (
                    1 + next(
                        idx for idx, rid in enumerate(rec_ids)
                        if rid in test_items
                    )
                )
        recall = hits / total if total else 0.0
        user_hit_rate = users_hit / len(test_by_user) if test_by_user else 0.0
        mrr = rr_sum / len(test_by_user) if test_by_user else 0.0
        print(
            f"  {name}: recall@{limit_k}={recall:.3f} "
            f"({hits}/{total}), hit_users@{limit_k}={user_hit_rate:.3f} "
            f"({users_hit}/{len(test_by_user)}), MRR@{limit_k}={mrr:.3f}, "
            f"утечка train-событий в топ={invalid}"
        )
        return {
            "recall": recall,
            "hit_users": user_hit_rate,
            "mrr": mrr,
            "invalid": invalid,
        }

    t0 = time.perf_counter()
    knn = ItemKNNModel(top_k=80).fit(train_rows)
    knn_fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    knn_metrics = evaluate(
        "ItemKNN",
        lambda user_id, train_items: knn.recommend(
            train_items,
            candidate_ids,
            exclude_ids=set(train_items),
            limit=limit_k,
        ),
    )
    knn_rec_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    als = ALSModel(factors=12, iterations=10, seed=seed).fit(train_rows)
    als_fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    als_metrics = evaluate(
        "ALS",
        lambda user_id, train_items: als.recommend(
            user_id,
            candidate_ids,
            exclude_ids=set(train_items),
            limit=limit_k,
        ),
    )
    als_rec_s = time.perf_counter() - t0
    print(
        f"  Время: ItemKNN fit={knn_fit_s:.3f}s rec={knn_rec_s:.3f}s; "
        f"ALS fit={als_fit_s:.3f}s rec={als_rec_s:.3f}s"
    )

    sample_user = next(iter(test_by_user), None)
    if sample_user is not None:
        print(
            f"  Пример для user_id={sample_user}: "
            f"test={sorted(test_by_user[sample_user])}, "
            f"ItemKNN={[r['id'] for r in knn.recommend(train_by_user[sample_user], candidate_ids, exclude_ids=set(train_by_user[sample_user]), limit=5)]}, "
            f"ALS={[r['id'] for r in als.recommend(sample_user, candidate_ids, exclude_ids=set(train_by_user[sample_user]), limit=5)]}"
        )
    return {
        "users": len(users),
        "test_users": len(test_by_user),
        "knn": knn_metrics,
        "als": als_metrics,
        "knn_fit_s": knn_fit_s,
        "als_fit_s": als_fit_s,
    }


def check_ranker() -> dict:
    rows = _load_synthetic_interactions()
    if not rows:
        print("Нет синтетических действий. Сначала: python -m src.synthetic_users")
        return {}

    embeddings = {}
    by_user = defaultdict(list)
    for row in rows:
        user_id = int(row["user_id"])
        event_id = int(row["event_id"])
        vec = _as_vec(row["embedding"])
        if vec is not None:
            embeddings[event_id] = vec
        by_user[user_id].append(row)

    data = []
    for user_id, user_rows in by_user.items():
        positive_vecs = [
            embeddings[int(r["event_id"])]
            for r in user_rows
            if r["action"] in _POSITIVE_ACTIONS
            and int(r["event_id"]) in embeddings
        ]
        if not positive_vecs:
            continue
        sum_vec = np.sum(positive_vecs, axis=0)
        for row in user_rows:
            event_id = int(row["event_id"])
            vec = embeddings.get(event_id)
            if vec is None:
                continue
            # Для позитивов исключаем сам вектор из профиля (leave-one-out),
            # чтобы similarity не была тривиально высокой.
            if row["action"] in _POSITIVE_ACTIONS and len(positive_vecs) > 1:
                profile = (sum_vec - vec) / (len(positive_vecs) - 1)
            else:
                profile = sum_vec / len(positive_vecs)
            denom = (np.linalg.norm(vec) * np.linalg.norm(profile)) + 1e-8
            similarity = float(np.dot(vec, profile) / denom)
            data.append({
                "user_id": user_id,
                "event_id": event_id,
                "is_contemporary": 1 if event_is_contemporary(row) else 0,
                "is_spb": 1 if row["city"] == "Санкт-Петербург" else 0,
                **date_features(
                    row["start_date"], row.get("end_date"), date.today()
                ),
                "similarity": similarity,
                "target": 1 if row["action"] in _POSITIVE_ACTIONS else 0,
                "weight": 1.0 if row["action"] == "like" else (
                    0.5 if row["action"] == "click" else 1.0
                ),
                "action": row["action"],
            })

    df = pd.DataFrame(data)
    if df.empty:
        print("Не удалось собрать синтетический датасет (нет эмбеддингов).")
        return {}

    test_users = {u for u in df["user_id"].unique() if int(u) % 5 == 0}
    train_df = df[~df["user_id"].isin(test_users)]
    test_df = df[df["user_id"].isin(test_users)]
    if test_df.empty or train_df.empty:
        # fallback: по строкам (детерминированно)
        mask = (df["event_id"] + df["user_id"]) % 5 == 0
        train_df, test_df = df[~mask], df[mask]

    features = list(FEATURES)
    model = CatBoostClassifier(iterations=100, depth=3, verbose=0)
    model.fit(
        train_df[features],
        train_df["target"],
        sample_weight=train_df["weight"].astype(float),
    )
    preds = model.predict_proba(test_df[features])[:, 1]
    y_test = test_df["target"].to_numpy()
    auc = roc_auc_score(y_test, preds) if len(set(y_test)) > 1 else float("nan")
    ndcgs = []
    for user_id, group in test_df.assign(_pred=preds).groupby("user_id"):
        y = group["target"].to_numpy()
        if len(set(y)) < 2:
            continue
        ndcgs.append(
            ndcg_score([y], [group["_pred"].to_numpy()], k=10)
        )
    ndcg = float(np.mean(ndcgs)) if ndcgs else float("nan")
    print(
        f"Синтетический датасет: строк={len(df)}, train={len(train_df)} "
        f"(users={train_df['user_id'].nunique()}), test={len(test_df)} "
        f"(users={test_df['user_id'].nunique()})."
    )
    print(
        f"  CatBoost (фичи v5, как в predictor): AUC={auc:.3f}, "
        f"NDCG@10={ndcg:.3f} (групп оценено {len(ndcgs)})."
    )
    return {
        "rows": len(df),
        "train": len(train_df),
        "test": len(test_df),
        "auc": auc,
        "ndcg10": ndcg,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Проверки collaborative и ранкера на синтетике"
    )
    parser.add_argument("command", choices=("collab", "ranker", "all"))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    if args.command in ("collab", "all"):
        check_collab_gate()
        check_collab(limit_k=args.k)
    if args.command in ("ranker", "all"):
        check_ranker()
