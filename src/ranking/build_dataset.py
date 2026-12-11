import pandas as pd
import numpy as np
import json
from sqlalchemy import text
from src.database.db import engine


def cosine_similarity(vec1, vec2):
    """Считает косинусное сходство между двумя векторами."""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-8)


def build_dataset(neg_sample_ratio: int = 5):
    # 1. Берем размеченные данные
    with engine.begin() as conn:
        labeled_rows = conn.execute(text("""
            SELECT id, expert_status, category, city, start_date, embedding, created_at
            FROM events 
            WHERE expert_status IN ('liked', 'skipped')
            ORDER BY created_at
        """)).mappings().all()

    print(f"Найдено {len(labeled_rows)} размеченных записей.")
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
            "is_sampled": False
        })

    # 3. Негативное сэмплирование (опционально)
    if neg_sample_ratio > 0:
        with engine.begin() as conn:
            unlabeled_rows = conn.execute(text("""
                SELECT id, category, city, start_date, embedding
                FROM events 
                WHERE expert_status IS NULL 
                  AND embedding IS NOT NULL
                ORDER BY RANDOM()
                LIMIT :limit
            """), {"limit": len(labeled_rows) * neg_sample_ratio}).mappings().all()

        print(f"Добавлено {len(unlabeled_rows)} случайных негативов.")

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
                "is_sampled": True
            })

    df = pd.DataFrame(dataset)
    print(f"Итоговый датасет: {len(df)} записей.")
    return df