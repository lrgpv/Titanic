"""Схемы валидации, кросс-валидация, перебор параметров и out-of-fold прогнозы"""

from functools import partial
from itertools import product

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import N_SPLITS, RANDOM_STATE # type: ignore


def make_cv():
    """Общая схема валидации"""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def evaluate_holdout(build_model, X, y, test_size = 0.2, random_state = RANDOM_STATE):
    """Оценивает модель на одном разбиении: 80% на обучение и 20% на валидацию. Возвращает Accuracy на валидационной выборке."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    model = build_model()
    model.fit(X_train, y_train)
    return accuracy_score(y_val, model.predict(X_val))


def evaluate_cv(build_model, X, y, cv, verbose=True):
    """Оценивает модель на кросс-валидации. Возвращает среднюю Accuracy, ее разброс и список Accuracy по фолдам."""
    fold_scores = []
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        model = build_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        val_pred = model.predict(X.iloc[val_idx])
        score = accuracy_score(y.iloc[val_idx], model.predict(X.iloc[val_idx]))
        fold_scores.append(score)
        if verbose:
            print(f'Фолд {fold}: {score:.4f}')
    mean_score, std_score = np.mean(fold_scores), np.std(fold_scores)
    if verbose:
        print(f'Средняя Accuracy по фолдам: {mean_score:.4f} ± {std_score:.4f}')
    return mean_score, std_score, fold_scores


def run_grid(model_name, build_model_fn, param_grid, X, y, cv, results):
    """Перебирает все сочетания параметров и записывает результаты кросс-валидации"""
    param_names = list(param_grid)
    for values in product(*param_grid.values()):
        params = dict(zip(param_names, values))
        build_model = partial(build_model_fn, **params)
        score, std, _ = evaluate_cv(build_model, X, y, cv, verbose=False)
        print(f'{model_name} {params}: {score:.4f} ± {std:.4f}')
        results.append({'model': model_name, 'validation': f'{N_SPLITS}-fold CV',
                      'params': params, 'accuracy': score, 'std': std})

     
def get_oof_proba(build_model, X, y, cv):
    """Вероятность выживания для каждого пассажира от модели, которая его не видела"""
    oof_proba = np.zeros(len(y))
    for train_idx, val_idx in cv.split(X, y):
        model = build_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_proba[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return oof_proba


def oof_fold_scores(scores, y, cv, threshold=0.5):
    """Accuracy по каждому фолду для готовых out-of-fold оценок"""
    return [accuracy_score(y.iloc[val_idx], (scores[val_idx] >= threshold).astype(int)) 
            for _, val_idx in cv.split(y,y)]