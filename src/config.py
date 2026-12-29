"""Общие настойки проекта: пути, константы, лучшие найденные параметры моделей"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / 'data'
PROCESSED_DIR = DATA_DIR / 'processed'
RESULTS_DIR = PROJECT_DIR / 'results'

TARGET = 'Survived'
RANDOM_STATE = 42
N_SPLITS = 5
CAT_FEATURES = ['Sex', 'Embarked', 'Title']

BEST_PARAMS = {
    'linear': {'l1_ratio': 0.8, 'C': 0.1},
    'knn': {'n_neighbors': 7, 'metric': 'manhattan', 'weights': 'uniform'},
    'tree': {'max_depth': 5, 'min_samples_leaf': 10, 'criterion': 'entropy'},
    'forest': {'max_depth': 5, 'min_samples_leaf': 1, 'max_features': None, 'n_estimators': 350},
    'xgboost': {'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 3, 
                'subsample': 0.4, 'colsample_bytree': 0.8},
    'lightgbm': {'n_estimators': 200, 'learning_rate': 0.05, 'num_leaves': 8, 
                 'min_child_samples': 10, 'subsample': 0.4, 'colsample_bytree': 0.8},
    'catboost': {'iterations': 200, 'learning_rate': 0.1, 'depth': 4, 'l2_leaf_reg': 5},
    'dnn': {'hidden_sizes': (64, 32), 'optimizer': 'rmsprop'}
}

SUBMISSIONS_DIR = PROJECT_DIR / 'submissions'
DNN_RESULT_PATH = RESULTS_DIR / 'main_dnn_result.json'

MODELS_TO_RUN = ['linear', 'knn', 'tree', 'forest', 'xgboost', 'lightgbm', 'catboost', 'voting']

RUN_DNN = True

FINAL_MODEL = 'forest'