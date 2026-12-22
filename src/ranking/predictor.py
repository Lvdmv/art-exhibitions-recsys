import pickle
import pandas as pd
import os

# Загружаем модель один раз при старте
MODEL_PATH = 'ranker_model.pkl'
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("Модель CatBoost загружена.")
else:
    model = None
    print("Модель не найдена. Будет использоваться только Retrieval.")


def predict_probability(event: dict, similarity: float | None = None) -> float:
    """Предсказывает вероятность лайка для одной выставки.

    Признаки должны совпадать с train_ranker.py:
    [is_contemporary, is_spb, has_date, similarity].
    similarity можно передать явно или положить в event["similarity"];
    если её нет — используется 0.0.
    """
    if model is None:
        return 0.5  # Если модели нет, возвращаем нейтральное значение

    # Считаем признаки (так же, как при обучении)
    is_contemporary = 1 if event.get('category') == 'Современное искусство' else 0
    is_spb = 1 if event.get('city') == 'Санкт-Петербург' else 0
    has_date = 1 if event.get('start_date') else 0
    if similarity is None:
        similarity = event.get('similarity')
    similarity = float(similarity) if similarity is not None else 0.0

    # Создаем DataFrame для модели
    X = pd.DataFrame([{
        "is_contemporary": is_contemporary,
        "is_spb": is_spb,
        "has_date": has_date,
        "similarity": similarity,
    }])

    # Предсказываем вероятность
    prob = model.predict_proba(X)[0][1]
    return prob