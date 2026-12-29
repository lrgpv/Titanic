"""Главный скрипт проекта Titanic.
Готовит данные, оценивает модели с лучшими параметрами на кросс-валидации,
сохраняет таблицу результатов и делает сабмит выбранной модели.
Параметры и набор моделейзадаются в src/config.py."""

import json
import subprocess
import sys
from functools import partial

import pandas as pd
from sklearn.ensemble import VotingClassifier

from src.config import (BEST_PARAMS, CAT_FEATURES, DATA_DIR, DNN_RESULT_PATH, FINAL_MODEL,
                        MODELS_TO_RUN, PROJECT_DIR, RESULTS_DIR, RUN_DNN,
                        SUBMISSIONS_DIR, TARGET)
from src.models import (build_logreg_regularized, build_knn, build_tree, build_forest,
                        build_xgboost, build_lightgbm, build_catboost, make_base_estimators)
from src.preprocessing import clean_data, encode_one_hot, encode_ordinal
from src.validation import evaluate_cv, make_cv


def build_soft_voting():
    """Мягкое голосование лучших моделей"""
    return VotingClassifier(estimators=make_base_estimators(BEST_PARAMS), voting='soft')


# Ключ модели → (название в таблице, функция-конструктор, версия данных)
MODEL_SPECS = {
    'linear': ('ElasticNet', build_logreg_regularized, 'ohe'),
    'knn': ('KNN', build_knn, 'ohe'),
    'tree': ('DecisionTree', build_tree, 'ord'),
    'forest': ('RandomForest', build_forest, 'ord'),
    'xgboost': ('XGBoost', build_xgboost, 'ord'),
    'lightgbm': ('LightGBM', build_lightgbm, 'ord'),
    'catboost': ('CatBoost', partial(build_catboost, cat_features=CAT_FEATURES), 'cat'),
    'voting': ('Voting (soft)', build_soft_voting, 'ohe')
}


def prepare_data():
    """Загружает исходные данные  готовит три версии признаков для разных моделей"""
    train_raw = pd.read_csv(DATA_DIR / 'train.csv')
    test_raw = pd.read_csv(DATA_DIR / 'test.csv')
    
    train_df, test_df, test_ids = clean_data(train_raw, test_raw)
    train_ohe, test_ohe = encode_one_hot(train_df, test_df)
    train_ord, test_ord = encode_ordinal(train_df, test_df)
    
    datasets = {}
    for data_key, (train, test) in {'ohe': (train_ohe, test_ohe),
                                    'ord': (train_ord, test_ord),
                                    'cat': (train_df, test_df)}.items():
        X_train = train.drop(columns=TARGET)
        datasets[data_key] = (X_train, test[X_train.columns])
    
    return datasets, train_df[TARGET], test_ids


def make_model(model_key):
    """Создает необученную можель по ключу с лучшими параметрами из config"""
    _, builder, _ = MODEL_SPECS[model_key]
    return builder(**BEST_PARAMS.get(model_key, {}))


def evaluate_models(datasets, y, cv):
    """Оценивает модели из MODELS_TO_RUN на кросс-валидации"""
    rows = []
    for model_key in MODELS_TO_RUN:
        name, _, data_key = MODEL_SPECS[model_key]
        X_train, _ = datasets[data_key]
        score, std, _ = evaluate_cv(partial(make_model, model_key), X_train, y, cv, verbose=False)
        print(f'{name:<16} {score:.4f} ± {std:.4f}')
        rows.append({'model': name, 'accuracy': score, 'std': std})
    return rows


def evaluate_dnn():
    """Оценивает нейросеть в отдельном процессе Python и возвращает ее результат"""
    subprocess.run([sys.executable, '-m', 'src.run_dnn'], check=True, cwd=PROJECT_DIR)
    with open(DNN_RESULT_PATH) as file:
        dnn_result = json.load(file)
    print(f'{dnn_result["model"]:<16} {dnn_result["accuracy"]:.4f} ± {dnn_result["std"]:.4f}')
    return dnn_result


def make_submission(datasets, y, test_ids):
    """Обучает FINAL_MODEL на всем train, предсказывает test и сохраняет сабмит"""
    name, _, data_key = MODEL_SPECS[FINAL_MODEL]
    X_train, X_test = datasets[data_key]
    
    model = make_model(FINAL_MODEL).fit(X_train, y)
    predictions = model.predict(X_test).astype(int)
    
    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    submission_path = SUBMISSIONS_DIR / f'submission_{FINAL_MODEL}.csv'
    pd.DataFrame({'PassengerId': test_ids, 'Survived': predictions}).to_csv(submission_path, index=False)
    return name, submission_path


def main():
    """Запускает весь pipeline"""
    datasets, y, test_ids = prepare_data()
    cv = make_cv()
    
    print('Accuracy на кросс-валидации (5 фолдов):')
    rows = evaluate_models(datasets, y, cv)
    if RUN_DNN:
        rows.append(evaluate_dnn())
    
    results = pd.DataFrame(rows).sort_values('accuracy', ascending=False).reset_index(drop=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / 'main_results.csv', index=False)
    print('\nИтоговая таблица:')
    print(results.round(4).to_string(index=False))
    
    name, submission_path = make_submission(datasets, y, test_ids)
    print(f'\nСабмит модели {name} сохранен: {submission_path}')


if __name__ == '__main__':
    main()