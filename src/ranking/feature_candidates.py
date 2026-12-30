"""Кандидатные признаки фичеинжиниринга ранкера (v5+) и их Gate 0.

Группы (порядок приоритета A -> B -> C):
  A. Производные эмбеддингов: sim_to_expert_likes_{mean,max,std},
     sim_to_expert_skips_mean, sim_to_my_{likes,skips}_mean,
     sim_to_hard_negatives_max, sim_text_vs_image, KMeans cluster_id/size.
     Все профили/кластеры строятся ТОЛЬКО по train до cutoff; test-метки
     и действия после cutoff не используются.
  B. Лаговые/временные (days_since_created_at_cutoff, days_to_end_at_cutoff,
     event_age_bucket, is_new_at_cutoff_7/14/30) и train-only агрегаты
     (gallery/city/event_type like_rate_train, gallery_n_train,
     gallery_avg_similarity_train). Лаги маскируются в NaN, если событие
     создано >= cutoff (в temporal-сплите по labeled_at такие test-строки
     есть — это фиксируется в отчёте Gate 0). Агрегаты считаются только по
     экспертным train-меткам до cutoff, для train-строк — leave-one-out.
  C. Качество карточки: has_image, has_date, has_description,
     text_len_bucket, n_sources, is_vk_source, is_site_source.

Модуль не меняет БД и не включает признаки в FEATURES автоматически:
сначала каждый кандидат проходит Gate 0 (PSI, missing, const test,
утечки, важность), затем прошедшие можно добавлять в FEATURES.

Итог Gate 0 (4 временных среза, v5 base NDCG@10 mean=0.7360):
  * A (прошли формально): sim_to_expert_likes_{mean,max,std},
    sim_to_expert_skips_mean, sim_to_hard_negatives_max (PSI 0.11-0.65,
    missing 0, test-const нет, утечек нет: LOO train, test target flip
    diff=0). Подмножество A_sim5 даёт mean NDCG@10=0.7861 (+0.0501 к base,
    min_delta -0.3975) -> лучший кандидат для v6. KMeans cluster_id/size
    k=20..50 проходят PSI/const, но ухудшают NDCG (A_sim5+clusters 0.7672,
    clusters-only 0.6603) -> не продвигать. sim_to_my_* FAIL (missing 100%
    на 60/40 и before_after); sim_text_vs_image FAIL (PSI 5.4-7.2).
  * B (отброшены): все лаги FAIL (test created>=cutoff -> missing 8-41%,
    missing_diff >0.15, future availability; days_since PSI 2.54);
    gallery_like_rate_train WARN (PSI 1.60); city_like_rate_train FAIL
    (PSI 3.53), event_type_like_rate_train FAIL (PSI 3.47). Формально
    прошли gallery_n_train (PSI 0.67) и gallery_avg_similarity_train
    (PSI 0.43), но B_acc2 ухудшает NDCG (0.5842) -> не продвигать.
  * C (отброшены): has_date FAIL (test-константа 1 на всех срезах, PSI
    3.09); n_sources PASS, но константа (std=0) и importance=0; остальные
    (has_image, has_description, text_len_bucket, is_vk_source/
    is_site_source) проходят формально (PSI 0.05-0.59), но C_acc ухудшает
    NDCG (0.6923 < 0.7360), is_site_source — дубль is_vk_source, а
    has_description разрежен в train (std 0.066 vs test 0.234) -> не
    продвигать.
  * Проверка отсутствия утечки test-метки (переворот target в test):
    max_abs_diff=0.0 для всех A/B/C на всех срезах.
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

GROUP_A_FEATURES = [
    "sim_to_expert_likes_mean",
    "sim_to_expert_likes_max",
    "sim_to_expert_likes_std",
    "sim_to_expert_skips_mean",
    "sim_to_my_likes_mean",
    "sim_to_my_skips_mean",
    "sim_to_hard_negatives_max",
    "sim_text_vs_image",
]
KMEANS_KS = (20, 30, 40, 50)
GROUP_B_FEATURES = [
    "days_since_created_at_cutoff",
    "days_to_end_at_cutoff",
    "event_age_bucket",
    "is_new_at_cutoff_7",
    "is_new_at_cutoff_14",
    "is_new_at_cutoff_30",
    "gallery_like_rate_train",
    "city_like_rate_train",
    "event_type_like_rate_train",
    "gallery_n_train",
    "gallery_avg_similarity_train",
]
GROUP_C_FEATURES = [
    "has_image",
    "has_date",
    "has_description",
    "text_len_bucket",
    "n_sources",
    "is_vk_source",
    "is_site_source",
]

# Итог Gate 0: единственный кандидат, прошедший и формальный Gate 0, и
# групповой прирост NDCG (@10 mean +0.0501 к base v5 на 4 срезах).
GATE0_RECOMMENDED_V6 = [
    "sim_to_expert_likes_mean",
    "sim_to_expert_likes_max",
    "sim_to_expert_likes_std",
    "sim_to_expert_skips_mean",
    "sim_to_hard_negatives_max",
]
# Формально прошли PSI/missing/const, но не продвигать (см. docstring).
GATE0_PASSED_NOT_PROMOTED = [
    "cluster_id_k20", "cluster_size_k20",
    "cluster_id_k30", "cluster_size_k30",
    "cluster_id_k40", "cluster_size_k40",
    "cluster_id_k50", "cluster_size_k50",
    "gallery_n_train", "gallery_avg_similarity_train",
    "has_image", "has_description", "text_len_bucket",
    "is_vk_source", "is_site_source",
]


def kmeans_feature_names(ks=KMEANS_KS) -> list[str]:
    out = []
    for k in ks:
        out.append(f"cluster_id_k{k}")
        out.append(f"cluster_size_k{k}")
    return out


def as_embedding(value):
    """Приводит vector/text к np.ndarray или None (как _as_embedding)."""
    if value is None:
        return None
    try:
        if value != value:  # NaN / NaT
            return None
    except Exception:
        pass
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            arr = np.asarray(json.loads(text), dtype=float)
        except Exception:
            try:
                arr = np.asarray(
                    [float(x) for x in text.strip("[]{}").split(",") if x.strip()],
                    dtype=float,
                )
            except Exception:
                return None
    else:
        try:
            arr = np.asarray(value, dtype=float)
        except Exception:
            return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr.reshape(-1)


def _meta_embedding(meta: dict, event_id: int, key: str):
    row = meta.get(int(event_id)) or {}
    return as_embedding(row.get(key))


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _sim_stats_against_ids(
    event_ids, event_vectors, target_ids, target_vectors
):
    """mean/max/std косинуса event к target-эмбеддингам.

    Собственный event исключается из target-набора (leave-one-out): иначе
    train-строка, входящая в train-профиль likes/skips/hard-negatives,
    получала бы косинус 1.0 сама с собой (утечка метки в train-признак).
    """
    n = len(event_vectors)
    mean = np.full(n, np.nan, dtype=float)
    mx = np.full(n, np.nan, dtype=float)
    std = np.full(n, np.nan, dtype=float)
    pairs = [
        (int(tid), vec)
        for tid, vec in zip(target_ids, target_vectors)
        if vec is not None
    ]
    if not pairs:
        return mean, mx, std
    t_ids = [p[0] for p in pairs]
    T = _normalize_rows(np.vstack([p[1] for p in pairs]))
    valid = [i for i, v in enumerate(event_vectors) if v is not None]
    if not valid:
        return mean, mx, std
    E = _normalize_rows(np.vstack([event_vectors[i] for i in valid]))
    sims = E @ T.T
    id_to_col = {}
    for col, tid in enumerate(t_ids):
        id_to_col.setdefault(tid, col)
    for pos, i in enumerate(valid):
        row = sims[pos]
        col = id_to_col.get(int(event_ids[i]))
        if col is not None:
            row = row.copy()
            row[col] = np.nan
        vals = row[~np.isnan(row)]
        if vals.size:
            mean[i] = float(vals.mean())
            mx[i] = float(vals.max())
            std[i] = float(vals.std(ddof=0))
    return mean, mx, std


def _sim_mean_against_ids(event_ids, event_vectors, target_ids, target_vectors):
    return _sim_stats_against_ids(
        event_ids, event_vectors, target_ids, target_vectors
    )[0]


def _cross_modal_similarity(
    train_text, train_image, text_vectors, image_vectors, alpha: float = 1.0
):
    """Кросс-модальное согласие карточки: текст 384 -> CLIP 512 (train-only).

    Текстовый (MiniLM, 384) и визуальный (CLIP, 512) эмбеддинги лежат в
    разных пространствах, прямой косинус невозможен. На train-парах
    (только строки, где есть оба эмбеддинга) обучается ridge-отображение
    text -> image; признак — косинус предсказанного image-вектора с
    фактическим CLIP-вектором события. Без image_embedding — NaN.
    """
    out = np.full(len(text_vectors), np.nan, dtype=float)
    pairs = [
        (t, im)
        for t, im in zip(train_text, train_image)
        if t is not None and im is not None
    ]
    if len(pairs) < 10:
        return out
    X = np.vstack([_normalize_rows(p[0][None, :])[0] for p in pairs])
    Y = np.vstack([_normalize_rows(p[1][None, :])[0] for p in pairs])
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    d = Xc.shape[1]
    gram = Xc.T @ Xc + float(alpha) * np.eye(d)
    try:
        W = np.linalg.solve(gram, Xc.T @ Yc)
    except np.linalg.LinAlgError:
        W = np.linalg.pinv(gram) @ Xc.T @ Yc
    for i, (t, im) in enumerate(zip(text_vectors, image_vectors)):
        if t is None or im is None or t.size != X.shape[1] or im.size != Y.shape[1]:
            continue
        tn = _normalize_rows(t[None, :])[0]
        pred = (tn[None, :] - x_mean) @ W + y_mean
        pred = pred.reshape(-1)
        imn = _normalize_rows(im[None, :])[0]
        denom = float(np.linalg.norm(pred) * np.linalg.norm(imn))
        if denom <= 0:
            continue
        out[i] = float(np.dot(pred, imn) / denom)
    return out


def _event_vectors(df: pd.DataFrame, meta: dict, key: str):
    return [
        _meta_embedding(meta, int(eid), key)
        for eid in df["id"].tolist()
    ]


def _train_label_vectors(train_df: pd.DataFrame, meta: dict, target: int):
    """Возвращает (ids, vectors) train-expert меток заданного класса."""
    if len(train_df) == 0 or "label_source" not in train_df.columns:
        return [], []
    mask = (train_df["label_source"] == "expert") & (
        pd.to_numeric(train_df["target"], errors="coerce") == target
    )
    ids = [int(x) for x in train_df.loc[mask, "id"].tolist()]
    vecs = [_meta_embedding(meta, eid, "embedding") for eid in ids]
    return ids, vecs


def add_group_a_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    meta: dict,
    cutoff,
    my_like_embeddings=(),
    my_skip_embeddings=(),
    cluster_ks=KMEANS_KS,
    seed: int = 42,
):
    """Добавляет группу A (производные text/image эмбеддингов)."""
    train = train_df.copy()
    test = test_df.copy()

    like_ids, like_vecs = _train_label_vectors(train, meta, 1)
    skip_ids, skip_vecs = _train_label_vectors(train, meta, 0)
    if "label_source" in train.columns:
        hard_ids = [
            int(x) for x in train.loc[
                train["label_source"] == "sampled", "id"
            ].tolist()
        ]
    else:
        hard_ids = []
    hard_vecs = [_meta_embedding(meta, eid, "embedding") for eid in hard_ids]
    my_like_pairs = [
        (int(p[0]), p[1]) for p in my_like_embeddings if p[1] is not None
    ]
    my_skip_pairs = [
        (int(p[0]), p[1]) for p in my_skip_embeddings if p[1] is not None
    ]
    my_like_ids = [p[0] for p in my_like_pairs]
    my_like_vecs = [p[1] for p in my_like_pairs]
    my_skip_ids = [p[0] for p in my_skip_pairs]
    my_skip_vecs = [p[1] for p in my_skip_pairs]
    train_text_all = _event_vectors(train, meta, "embedding")
    train_image_all = _event_vectors(train, meta, "image_embedding")
    for df in (train, test):
        event_ids = [int(x) for x in df["id"].tolist()]
        event_vecs = _event_vectors(df, meta, "embedding")
        image_vecs = _event_vectors(df, meta, "image_embedding")
        mean, mx, std = _sim_stats_against_ids(
            event_ids, event_vecs, like_ids, like_vecs
        )
        df["sim_to_expert_likes_mean"] = mean
        df["sim_to_expert_likes_max"] = mx
        df["sim_to_expert_likes_std"] = std
        df["sim_to_expert_skips_mean"] = _sim_mean_against_ids(
            event_ids, event_vecs, skip_ids, skip_vecs
        )
        df["sim_to_my_likes_mean"] = _sim_mean_against_ids(
            event_ids, event_vecs, my_like_ids, my_like_vecs
        )
        df["sim_to_my_skips_mean"] = _sim_mean_against_ids(
            event_ids, event_vecs, my_skip_ids, my_skip_vecs
        )
        df["sim_to_hard_negatives_max"] = _sim_stats_against_ids(
            event_ids, event_vecs, hard_ids, hard_vecs
        )[1]
        df["sim_text_vs_image"] = _cross_modal_similarity(
            train_text_all, train_image_all, event_vecs, image_vecs
        )

    # KMeans: fit только на train-эмбеддингах до cutoff, test — predict.
    try:
        from sklearn.cluster import KMeans
    except Exception:
        KMeans = None
    train_vecs = _event_vectors(train, meta, "embedding")
    test_vecs = _event_vectors(test, meta, "embedding")
    train_valid = [i for i, v in enumerate(train_vecs) if v is not None]
    test_valid = [i for i, v in enumerate(test_vecs) if v is not None]
    for k in cluster_ks:
        id_col = f"cluster_id_k{k}"
        size_col = f"cluster_size_k{k}"
        train_ids = np.full(len(train), np.nan, dtype=float)
        test_ids = np.full(len(test), np.nan, dtype=float)
        train_sizes = np.full(len(train), np.nan, dtype=float)
        test_sizes = np.full(len(test), np.nan, dtype=float)
        if KMeans is not None and len(train_valid) >= k:
            X_train = np.vstack([train_vecs[i] for i in train_valid])
            km = KMeans(
                n_clusters=int(k),
                random_state=int(seed),
                n_init=10,
            )
            labels_train = km.fit_predict(X_train)
            sizes = np.bincount(labels_train, minlength=int(k))
            for pos, idx in enumerate(train_valid):
                lab = int(labels_train[pos])
                train_ids[idx] = float(lab)
                train_sizes[idx] = float(sizes[lab])
            if test_valid:
                X_test = np.vstack([test_vecs[i] for i in test_valid])
                labels_test = km.predict(X_test)
                for pos, idx in enumerate(test_valid):
                    lab = int(labels_test[pos])
                    test_ids[idx] = float(lab)
                    test_sizes[idx] = float(sizes[lab])
        train[id_col] = train_ids
        train[size_col] = train_sizes
        test[id_col] = test_ids
        test[size_col] = test_sizes
    return train, test


def _gallery_key(meta_row: dict | None, fallback_source: str | None = None) -> str:
    row = meta_row or {}
    source = str(row.get("source") or fallback_source or "unknown")
    source_id = str(row.get("source_id") or "")
    if source == "vk" and ":" in source_id:
        return f"vk:{source_id.split(':', 1)[0]}"
    return source


def _event_type_key(meta_row: dict | None) -> str:
    row = meta_row or {}
    llm_type = row.get("llm_event_type")
    if llm_type is not None and str(llm_type).strip():
        return str(llm_type).strip()
    category = row.get("category")
    if category is not None and str(category).strip():
        return str(category).strip()
    return "unknown"


def _age_bucket(age):
    if pd.isna(age):
        return np.nan
    if age <= 0:
        return 0.0
    if age <= 7:
        return 1.0
    if age <= 14:
        return 2.0
    if age <= 30:
        return 3.0
    if age <= 60:
        return 4.0
    return 5.0


def add_group_b_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    meta: dict,
    cutoff,
    smoothing: float = 5.0,
):
    """Добавляет группу B (лаги/возраст + train-only агрегаты)."""
    train = train_df.copy()
    test = test_df.copy()
    cutoff_ts = pd.Timestamp(cutoff)
    cutoff_day = cutoff_ts.date()
    if isinstance(cutoff_day, date) is False:
        cutoff_day = cutoff_ts.date()

    for df in (train, test):
        created = pd.to_datetime(df["created_at"], errors="coerce")
        available = created.notna() & (created < cutoff_ts)
        age = (cutoff_ts.normalize() - created.dt.normalize()).dt.days.astype(float)
        age = age.where(available, np.nan)
        df["days_since_created_at_cutoff"] = age
        df["event_age_bucket"] = age.map(_age_bucket).astype(float)
        for threshold in (7, 14, 30):
            flag = pd.Series(np.nan, index=df.index, dtype=float)
            mask = available & age.notna()
            flag.loc[mask] = (age.loc[mask] <= threshold).astype(float)
            df[f"is_new_at_cutoff_{threshold}"] = flag

        end_dates = pd.to_datetime(df.get("end_date"), errors="coerce")
        d2e = (end_dates.dt.normalize() - cutoff_ts.normalize()).dt.days.astype(float)
        df["days_to_end_at_cutoff"] = d2e.where(available & end_dates.notna(), np.nan)

    # Train-only агрегаты по экспертным меткам train до cutoff.
    if "label_source" in train.columns:
        exp_mask = train["label_source"] == "expert"
    else:
        exp_mask = pd.Series(True, index=train.index)
    exp_train = train.loc[exp_mask]
    prior = (
        float(pd.to_numeric(exp_train["target"], errors="coerce").mean())
        if len(exp_train) else 0.5
    )
    if not np.isfinite(prior):
        prior = 0.5

    def _keys(df: pd.DataFrame, kind: str) -> pd.Series:
        if kind == "city":
            return df["city"].fillna("unknown").astype(str)
        values = []
        for eid in df["id"].tolist():
            row = meta.get(int(eid)) or {}
            if kind == "gallery":
                values.append(_gallery_key(row))
            else:
                values.append(_event_type_key(row))
        return pd.Series(values, index=df.index, dtype=str)

    exp_keys = {
        "gallery": _keys(exp_train, "gallery"),
        "city": _keys(exp_train, "city"),
        "event_type": _keys(exp_train, "event_type"),
    }
    exp_targets = pd.to_numeric(exp_train["target"], errors="coerce").fillna(0.0)
    stats = {}
    for kind, keys in exp_keys.items():
        counts = keys.value_counts().to_dict()
        likes = exp_targets.groupby(keys).sum().to_dict()
        stats[kind] = (counts, likes)

    for is_train, df in ((True, train), (False, test)):
        # LOO применяется ТОЛЬКО к train-expert строкам: статистики
        # посчитаны по train-меткам, и собственная метка train-строки не
        # должна в них входить. Для test-строк (даже с label_source=expert)
        # используются полные train-статистики, без вычитания их target —
        # иначе в признак протекает тестовая метка.
        is_exp_row = (
            (df["label_source"] == "expert")
            if (is_train and "label_source" in df.columns)
            else pd.Series(False, index=df.index)
        )
        row_targets = pd.to_numeric(
            df.get("target", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )
        for kind, col_name, n_col in (
            ("gallery", "gallery_like_rate_train", "gallery_n_train"),
            ("city", "city_like_rate_train", None),
            ("event_type", "event_type_like_rate_train", None),
        ):
            keys = _keys(df, kind)
            counts, likes = stats[kind]
            rates = []
            ns = []
            for idx, key in keys.items():
                n = int(counts.get(key, 0))
                liked = float(likes.get(key, 0.0))
                if bool(is_exp_row.loc[idx]):
                    n_eff = max(n - 1, 0)
                    liked_eff = max(
                        liked - float(row_targets.loc[idx] or 0.0), 0.0
                    ) if pd.notna(row_targets.loc[idx]) else liked
                else:
                    n_eff = n
                    liked_eff = liked
                rate = (
                    (liked_eff + smoothing * prior)
                    / (n_eff + smoothing)
                    if n_eff + smoothing > 0 else prior
                )
                rates.append(float(rate))
                ns.append(float(n_eff))
            df[col_name] = rates
            if n_col is not None:
                df[n_col] = ns

    # gallery_avg_similarity_train: средняя similarity train-строк по галерее
    # (label-free; test использует только train-галереи, fallback — global mean).
    sim = pd.to_numeric(train["similarity"], errors="coerce")
    global_sim = float(sim.mean()) if sim.notna().any() else 0.0
    gallery_train = _keys(train, "gallery")
    gallery_means = sim.groupby(gallery_train).mean().to_dict()
    for df in (train, test):
        keys = _keys(df, "gallery")
        df["gallery_avg_similarity_train"] = [
            float(gallery_means.get(key, global_sim)) for key in keys
        ]

    return train, test


def add_group_c_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    meta: dict,
    n_sources_map: dict | None = None,
):
    """Добавляет группу C (качество карточки, без меток/времени)."""
    train = train_df.copy()
    test = test_df.copy()
    n_sources_map = n_sources_map or {}

    for df in (train, test):
        has_image = []
        has_date = []
        has_description = []
        text_len_bucket = []
        n_sources = []
        is_vk = []
        is_site = []
        for idx, eid in enumerate(df["id"].tolist()):
            row = meta.get(int(eid)) or {}
            image_url = row.get("image_url")
            has_image.append(1.0 if image_url and str(image_url).strip() else 0.0)
            start = row.get("start_date")
            end = row.get("end_date")
            if start is None:
                try:
                    if start != start:
                        start = None
                except Exception:
                    pass
            if end is None:
                try:
                    if end != end:
                        end = None
                except Exception:
                    pass
            has_date.append(1.0 if (start is not None or end is not None) else 0.0)
            desc = row.get("description")
            has_description.append(
                1.0 if desc and str(desc).strip() else 0.0
            )
            text_value = (
                row.get("raw_text")
                or row.get("description")
                or row.get("summary")
                or row.get("title")
                or ""
            )
            length = len(str(text_value))
            if length < 200:
                bucket = 0.0
            elif length < 500:
                bucket = 1.0
            elif length < 1500:
                bucket = 2.0
            else:
                bucket = 3.0
            text_len_bucket.append(bucket)
            n_sources.append(float(n_sources_map.get(int(eid), 1)))
            src = str(row.get("source") or "")
            is_vk.append(1.0 if src == "vk" else 0.0)
            is_site.append(0.0 if src == "vk" else 1.0)
        df["has_image"] = has_image
        df["has_date"] = has_date
        df["has_description"] = has_description
        df["text_len_bucket"] = text_len_bucket
        df["n_sources"] = n_sources
        df["is_vk_source"] = is_vk
        df["is_site_source"] = is_site
    return train, test
