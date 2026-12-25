"""Collaborative-фильтрация (ItemKNN и простой ALS) для проверок на синтетике.

Не подключена к продовой выдаче: retrieval.retrieve_collaborative_candidates
пока возвращает None. Здесь — чистые реализации на numpy/scipy, чтобы
прогонять пайплайн collaborative на синтетических пользователях/действиях
и оценивать hit-rate/MRR без влияния на реальных пользователей.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import sparse


def _collect_matrix(rows):
    """rows: (user_id, event_id, weight). Возвращает user_ids, item_ids, R."""
    user_ids = sorted({int(u) for u, _, _ in rows})
    item_ids = sorted({int(i) for _, i, _ in rows})
    u_index = {u: k for k, u in enumerate(user_ids)}
    i_index = {i: k for k, i in enumerate(item_ids)}
    r = np.zeros((len(user_ids), len(item_ids)), dtype=float)
    for user_id, event_id, weight in rows:
        if float(weight) <= 0:
            continue
        r[u_index[int(user_id)], i_index[int(event_id)]] += float(weight)
    return user_ids, item_ids, u_index, i_index, r


class ItemKNNModel:
    """Item-based kNN по косинусному сходству позитивных действий."""

    def __init__(self, top_k: int | None = 80):
        self.top_k = top_k
        self.item_ids: list[int] = []
        self.item_index: dict[int, int] = {}
        self.user_index: dict[int, int] = {}
        self.similarity: np.ndarray | None = None

    def fit(self, rows):
        user_ids, item_ids, u_index, i_index, r = _collect_matrix(rows)
        self.item_ids = item_ids
        self.item_index = i_index
        self.user_index = u_index
        if not item_ids:
            self.similarity = np.zeros((0, 0))
            return self

        # Бинарное «взаимодействовал» + нормировка по предметам (cosine).
        binary = sparse.csr_matrix((r > 0).astype(float))
        norms = np.sqrt(np.asarray(binary.multiply(binary).sum(axis=0))).ravel()
        norms[norms == 0] = 1.0
        normalized = binary @ sparse.diags(1.0 / norms)
        sim = (normalized.T @ normalized).toarray()
        np.fill_diagonal(sim, 0.0)
        if self.top_k and self.top_k < sim.shape[1]:
            k = int(self.top_k)
            cutoff = np.partition(sim, -k, axis=1)[:, -k]
            sim = np.where(sim >= cutoff[:, None], sim, 0.0)
        self.similarity = sim
        return self

    def recommend(
        self,
        user_items: dict[int, float],
        candidate_ids,
        exclude_ids=(),
        limit: int = 10,
    ):
        if self.similarity is None or not len(self.item_ids):
            return []
        exclude = {int(i) for i in exclude_ids}
        weights = np.zeros(len(self.item_ids), dtype=float)
        known = False
        for event_id, weight in user_items.items():
            idx = self.item_index.get(int(event_id))
            if idx is not None and float(weight) > 0:
                weights[idx] += float(weight)
                known = True
        if not known:
            return []
        scores = self.similarity @ weights
        candidates = set(int(i) for i in candidate_ids)
        ranked = []
        for idx, event_id in enumerate(self.item_ids):
            if event_id not in candidates or event_id in exclude:
                continue
            score = float(scores[idx])
            if score > 0:
                ranked.append((score, event_id))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            {"id": event_id, "collaborative_score": score}
            for score, event_id in ranked[: max(int(limit), 0)]
        ]


class ALSModel:
    """Простой implicit ALS (Hu-Koren-Volinsky) на numpy для небольших данных."""

    def __init__(
        self,
        factors: int = 12,
        iterations: int = 10,
        regularization: float = 0.1,
        alpha: float = 1.0,
        seed: int = 42,
    ):
        self.factors = int(factors)
        self.iterations = int(iterations)
        self.regularization = float(regularization)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.user_ids: list[int] = []
        self.item_ids: list[int] = []
        self.user_index: dict[int, int] = {}
        self.item_index: dict[int, int] = {}
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, rows):
        user_ids, item_ids, u_index, i_index, r = _collect_matrix(rows)
        self.user_ids = user_ids
        self.item_ids = item_ids
        self.user_index = u_index
        self.item_index = i_index
        n_users = len(user_ids)
        n_items = len(item_ids)
        k = self.factors
        if not n_users or not n_items:
            self.user_factors = np.zeros((n_users, k))
            self.item_factors = np.zeros((n_items, k))
            return self

        r_bin = (r > 0).astype(float)
        rng = np.random.default_rng(self.seed)
        x = rng.normal(0.0, 0.1, size=(n_users, k))
        y = rng.normal(0.0, 0.1, size=(n_items, k))
        reg_eye = self.regularization * np.eye(k)
        alpha = self.alpha
        reg = self.regularization

        for _ in range(self.iterations):
            yty = y.T @ y
            for u in range(n_users):
                pos = np.flatnonzero(r_bin[u] > 0)
                if not len(pos):
                    x[u] = 0.0
                    continue
                y_pos = y[pos]
                a = yty + alpha * (y_pos.T @ y_pos) + reg_eye
                b = (1.0 + alpha) * y_pos.sum(axis=0)
                x[u] = np.linalg.solve(a, b)

            xtx = x.T @ x
            for i in range(n_items):
                pos = np.flatnonzero(r_bin[:, i] > 0)
                if not len(pos):
                    y[i] = 0.0
                    continue
                x_pos = x[pos]
                a = xtx + alpha * (x_pos.T @ x_pos) + reg_eye
                b = (1.0 + alpha) * x_pos.sum(axis=0)
                y[i] = np.linalg.solve(a, b)

        self.user_factors = x
        self.item_factors = y
        return self

    def recommend(
        self,
        user_id: int,
        candidate_ids,
        exclude_ids=(),
        limit: int = 10,
    ):
        if self.user_factors is None:
            return []
        u_idx = self.user_index.get(int(user_id))
        if u_idx is None:
            return []
        scores = self.item_factors @ self.user_factors[u_idx]
        exclude = {int(i) for i in exclude_ids}
        candidates = set(int(i) for i in candidate_ids)
        ranked = []
        for idx, event_id in enumerate(self.item_ids):
            if event_id not in candidates or event_id in exclude:
                continue
            score = float(scores[idx])
            if score > 0:
                ranked.append((score, event_id))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            {"id": event_id, "collaborative_score": score}
            for score, event_id in ranked[: max(int(limit), 0)]
        ]
