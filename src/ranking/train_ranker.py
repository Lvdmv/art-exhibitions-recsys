import argparse

import pandas as pd
import pickle
import numpy as np
from src.ranking.build_dataset import build_dataset
from catboost import CatBoostClassifier
from sklearn.metrics import ndcg_score

def train(pool_negatives: bool = False):
    df = build_dataset(neg_sample_ratio=5, pool_negatives=pool_negatives)
    if df is None:
        return

    # Разделяем на реальные (с created_at) и сэмплированные
    real_df = df[df['created_at'].notna()].sort_values('created_at')
    sampled_df = df[df['created_at'].isna()]

    # Временное разделение реальных данных (80% train, 20% test)
    split_idx = int(len(real_df) * 0.8)
    train_real = real_df.iloc[:split_idx]
    test_real = real_df.iloc[split_idx:]

    # Train: реальные (80%) + все сэмплированные негативы
    train_df = pd.concat([train_real, sampled_df], ignore_index=True)
    test_df = test_real

    print(f"Train: {len(train_df)} записей (из них {len(sampled_df)} сэмплированных).")
    print(f"Test: {len(test_df)} записей (только реальные метки).")

    X_train = train_df[['is_contemporary', 'is_spb', 'has_date', 'similarity']]
    y_train = train_df['target']
    X_test = test_df[['is_contemporary', 'is_spb', 'has_date', 'similarity']]
    y_test = test_df['target']

    # Обучаем CatBoost
    model = CatBoostClassifier(iterations=100, depth=3, verbose=0)
    model.fit(X_train, y_train)

    # Предсказания CatBoost
    catboost_preds = model.predict_proba(X_test)[:, 1]

    # Бейзлайн: эвристика (is_spb)
    baseline_preds = X_test['similarity'].values

    # NDCG@10
    catboost_ndcg = ndcg_score([y_test], [catboost_preds], k=10)
    baseline_ndcg = ndcg_score([y_test], [baseline_preds], k=10)

    print(f"CatBoost NDCG@10: {catboost_ndcg:.4f}")
    print(f"Baseline NDCG@10: {baseline_ndcg:.4f}")

    with open('ranker_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    print("Модель сохранена в ranker_model.pkl.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение CatBoost-ранкера")
    parser.add_argument(
        "--hard-negatives",
        action="store_true",
        help="сэмплировать негативы только из актуального пула, а не из архива",
    )
    args = parser.parse_args()
    train(pool_negatives=args.hard_negatives)