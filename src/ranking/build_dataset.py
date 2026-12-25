from datetime import date, datetime, time

import pandas as pd
import numpy as np
import json
from sqlalchemy import text
from config import LLM_LABEL_WEIGHT
from src.database.db import engine
from src.ranking.retrieval import ASSUMED_DURATION_SQL, MAX_EVENT_DURATION_SQL


def cosine_similarity(vec1, vec2):
    """Считает косинусное сходство между двумя векторами."""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)


def build_dataset(
    neg_sample_ratio: int = 5,
    pool_negatives: bool = False,
    include_llm_labels: bool = False,
    llm_weight: float | None = None,
):
    """Собирает датасет ранкера.

    Основные метки — expert_status (liked/skipped), вес 1.0. Псевдо-метки
    llm_status (like/skip) добавляются только при include_llm_labels=True и
    только для событий с expert_status IS NULL, с пониженным весом
    (warm-start); события с экспертной меткой llm_status не переопределяют.
    """
    if llm_weight is None:
        llm_weight = LLM_LABEL_WEIGHT

    # 1. Берем размеченные экспертом данные
    with engine.begin() as conn:
        labeled_rows = conn.execute(text("""
            SELECT id, expert_status, category, city, start_date, embedding, created_at
            FROM events 
            WHERE expert_status IN ('liked', 'skipped')
            ORDER BY created_at
        """)).mappings().all()

    print(f"Найдено {len(labeled_rows)} экспертно размеченных записей.")
    if len(labeled_rows) == 0:
        return None

    # 2. Считаем профиль пользователя (средний вектор лайков)
    liked_vecs = []
    for row in labeled_rows:
        if row['expert_status'] == 'liked' and row['embedding']:
            vec = json.loads(row['embedding']) if isinstance(row['embedding'], str) else row['embedding']
            liked_vecs.append(vec)

    if liked_vecs:
        user_profile = np.mean(liked_vecs, axis=0)
        print("Профиль пользователя построен.")
    else:
        user_profile = None
        print("Нет лайков. Профиль не построен.")

    dataset = []
    for row in labeled_rows:
        # Считаем similarity
        if user_profile is not None and row['embedding']:
            emb = json.loads(row['embedding']) if isinstance(row['embedding'], str) else row['embedding']
            similarity = cosine_similarity(emb, user_profile)
        else:
            similarity = 0.0

        dataset.append({
            "event_id": row['id'],
            "is_contemporary": 1 if row['category'] == 'Современное искусство' else 0,
            "is_spb": 1 if row['city'] == 'Санкт-Петербург' else 0,
            "has_date": 1 if row['start_date'] else 0,
            "similarity": similarity,  # <-- НОВЫЙ ПРИЗНАК
            "target": 1 if row['expert_status'] == 'liked' else 0,
            "created_at": row['created_at'],
            "is_sampled": False,
            "label_source": "expert",
            "sample_weight": 1.0,
            "llm_score": None,
        })

    # 2b. Псевдо-метки LLM — только для событий без expert_status и
    # пониженным весом (warm-start, не вместо эксперта).
    if include_llm_labels:
        with engine.begin() as conn:
            llm_rows = conn.execute(text("""
                SELECT id, llm_status, llm_score, category, city,
                       start_date, embedding, created_at
                FROM events
                WHERE expert_status IS NULL
                  AND llm_status IN ('like', 'skip')
                  AND embedding IS NOT NULL
                ORDER BY created_at, id
            """)).mappings().all()
        print(
            f"Найдено {len(llm_rows)} LLM-псевдо-меток "
            f"(вес={llm_weight})."
        )
        for row in llm_rows:
            if user_profile is not None and row['embedding']:
                emb = json.loads(row['embedding']) if isinstance(row['embedding'], str) else row['embedding']
                similarity = cosine_similarity(emb, user_profile)
            else:
                similarity = 0.0
            dataset.append({
                "event_id": row['id'],
                "is_contemporary": 1 if row['category'] == 'Современное искусство' else 0,
                "is_spb": 1 if row['city'] == 'Санкт-Петербург' else 0,
                "has_date": 1 if row['start_date'] else 0,
                "similarity": similarity,
                "target": 1 if row['llm_status'] == 'like' else 0,
                "created_at": row['created_at'],
                "is_sampled": False,
                "label_source": "llm",
                "sample_weight": float(llm_weight),
                "llm_score": row['llm_score'],
            })

    # 3. Негативное сэмплирование (опционально)
    if neg_sample_ratio > 0:
        limit = len(labeled_rows) * neg_sample_ratio
        with engine.begin() as conn:
            if pool_negatives:
                # Hard negatives: только актуальный пул (как в retrieval.py),
                # чтобы модель училась различать близких кандидатов выдачи.
                today_dt = datetime.combine(date.today(), time.min)
                unlabeled_rows = conn.execute(text(f"""
                    SELECT id, category, city, start_date, embedding
                    FROM events
                    WHERE expert_status IS NULL
                      AND llm_status IS NULL
                      AND embedding IS NOT NULL
                      AND (
                          start_date >= :today
                          OR COALESCE(end_date, start_date + {ASSUMED_DURATION_SQL}) >= :today
                      )
                      AND (
                          end_date IS NULL
                          OR end_date <= start_date + {MAX_EVENT_DURATION_SQL}
                      )
                    ORDER BY RANDOM()
                    LIMIT :limit
                """), {"limit": limit, "today": today_dt}).mappings().all()
            else:
                unlabeled_rows = conn.execute(text("""
                    SELECT id, category, city, start_date, embedding
                    FROM events
                    WHERE expert_status IS NULL
                      AND llm_status IS NULL
                      AND embedding IS NOT NULL
                    ORDER BY RANDOM()
                    LIMIT :limit
                """), {"limit": limit}).mappings().all()

        neg_source = "актуальный пул (hard negatives)" if pool_negatives else "архив"
        print(f"Добавлено {len(unlabeled_rows)} негативов ({neg_source}).")

        for row in unlabeled_rows:
            if user_profile is not None and row['embedding']:
                emb = json.loads(row['embedding']) if isinstance(row['embedding'], str) else row['embedding']
                similarity = cosine_similarity(emb, user_profile)
            else:
                similarity = 0.0

            dataset.append({
                "event_id": row['id'],
                "is_contemporary": 1 if row['category'] == 'Современное искусство' else 0,
                "is_spb": 1 if row['city'] == 'Санкт-Петербург' else 0,
                "has_date": 1 if row['start_date'] else 0,
                "similarity": similarity,
                "target": 0,
                "created_at": None,
                "is_sampled": True,
                "label_source": "sampled",
                "sample_weight": 1.0,
                "llm_score": None,
            })

    df = pd.DataFrame(dataset)
    print(f"Итоговый датасет: {len(df)} записей.")
    return df
