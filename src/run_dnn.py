"""Оценка лучшей нейросети на кросс-валидаци. 
Запускается из main.py отдельным процессом: 
на macOS PyTorch конфликтует с XGBoost и LightGBM из-за разных копий OpenMP.
Здесь нельзя импортировать src.models"""

import json
from functools import partial

import pandas as pd

from src.config import BEST_PARAMS, DATA_DIR, DNN_RESULT_PATH, TARGET # type: ignore
from src.dnn import DNN_BASE, build_dnn # type: ignore
from src.preprocessing import clean_data, encode_one_hot  # type: ignore
from src.validation import evaluate_cv, make_cv # type: ignore


def main():
    """Готовит данные, оценивает лучшую нейросеть и сохранеят результат в JSON"""
    train_raw = pd.read_csv(DATA_DIR / 'train.csv')
    test_raw = pd.read_csv(DATA_DIR / 'test.csv')
    train_df, test_df, _ = clean_data(train_raw, test_raw)
    train_ohe, _ = encode_one_hot(train_df, test_df)
    
    y = train_ohe[TARGET]
    X = train_ohe.drop(columns=TARGET)
    
    params = {**DNN_BASE, **BEST_PARAMS['dnn']}
    score, std, _ = evaluate_cv(partial(build_dnn, **params), X, y, make_cv(), verbose=False)
    
    DNN_RESULT_PATH.parent.mkdir(exist_ok=True)
    with open(DNN_RESULT_PATH, 'w') as file:
        json.dump({'model': "DNN", 'accuracy': float(score), 'std': float(std)}, file)


if __name__ == '__main__':
    main()