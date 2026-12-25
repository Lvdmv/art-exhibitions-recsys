import argparse

import pandas as pd
import pickle
import numpy as np
from config import LLM_LABEL_WEIGHT
from src.ranking.build_dataset import build_dataset
from catboost import CatBoostClassifier
from sklearn.metrics import ndcg_score

def train(
    pool_negatives: bool = False,
    include_llm_labels: bool = False,
    llm_weight: float = LLM_LABEL_WEIGHT,
):
    df = build_dataset(
        neg_sample_ratio=5,
        pool_negatives=pool_negatives,
        include_llm_labels=include_llm_labels,
        llm_weight=llm_weight,
    )
    if df is None:
        return

    # Экспертные метки — основной сигнал; временное 80/20 только по ним.
    expert_df = df[df['label_source'] == 'expert'].sort_values('created_at')
    sampled_df = df[df['label_source'] == 'sampled']
    llm_df = df[df['label_source'] == 'llm']

    split_idx = int(len(expert_df) * 0.8)
    train_expert = expert_df.iloc[:split_idx]
    test_expert = expert_df.iloc[split_idx:]

    train_parts = [train_expert, sampled_df]
    if len(llm_df):
        train_parts.append(llm_df)
    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = test_expert

    print(
        f"Train: {len(train_df)} записей "
        f"(expert={len(train_expert)}, sampled={len(sampled_df)}, "
        f"llm={len(llm_df)}, вес llm={llm_weight})."
    )
    print(
        f"Test: {len(test_df)} записей (только экспертные метки; "
        "LLM-псевдо-метки в оценку не входят)."
    )

    X_train = train_df[['is_contemporary', 'is_spb', 'has_date', 'similarity']]
    y_train = train_df['target']
    sample_weight = train_df['sample_weight'].astype(float).to_numpy()
    X_test = test_df[['is_contemporary', 'is_spb', 'has_date', 'similarity']]
    y_test = test_df['target']

    # Обучаем CatBoost (LLM-метки идут с пониженным весом)
    model = CatBoostClassifier(iterations=100, depth=3, verbose=0)
    model.fit(X_train, y_train, sample_weight=sample_weight)

    # Предсказания CatBoost
    catboost_preds = model.predict_proba(X_test)[:, 1]

    # Бейзлайн: эвристика (similarity)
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
    parser.add_argument(
        "--with-llm-labels",
        action="store_true",
        help="добавить llm_status like/skip для событий без expert_status "
             "с пониженным весом (warm-start)",
    )
    parser.add_argument(
        "--llm-weight",
        type=float,
        default=LLM_LABEL_WEIGHT,
        help=f"вес LLM-псевдо-меток (по умолчанию {LLM_LABEL_WEIGHT})",
    )
    args = parser.parse_args()
    train(
        pool_negatives=args.hard_negatives,
        include_llm_labels=args.with_llm_labels,
        llm_weight=args.llm_weight,
    )
