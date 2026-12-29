"""Конструкторы классических моделей и бустингов"""

import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from src.config import RANDOM_STATE # type: ignore


def build_logreg():
    """Логистическая регресиия"""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def build_logreg_regularized(l1_ratio, C):
    """Логистическая регресиия с заданным типом и силой регуляризации"""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, l1_ratio=l1_ratio, solver='saga', max_iter=5000))


def build_knn (n_neighbors, weights, metric):
    """KNN с масштабированием признаков"""
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, metric=metric))


def build_tree(max_depth, min_samples_leaf, criterion):
    """Решающее дерево с заданными ограничениями"""
    return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, 
                                  criterion=criterion, random_state=RANDOM_STATE)

    
def build_forest(max_depth, min_samples_leaf, max_features, n_estimators=300):
    """Случайный лес с заданными параметрами"""
    return RandomForestClassifier(n_estimators=n_estimators,
                                  max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf,
                                  max_features=max_features,
                                  random_state=RANDOM_STATE,
                                  n_jobs=-1)


def build_xgboost(n_estimators, learning_rate, max_depth, subsample, colsample_bytree):
    return XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                         subsample=subsample, colsample_bytree=colsample_bytree,
                         random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)


def build_lightgbm(n_estimators, learning_rate, num_leaves, min_child_samples, subsample, colsample_bytree):
    return LGBMClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                          num_leaves=num_leaves, min_child_samples=min_child_samples,
                          subsample=subsample, subsample_freq=1,
                          colsample_bytree=colsample_bytree, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)


def build_catboost(iterations, learning_rate, depth, l2_leaf_reg, cat_features=None):
    return CatBoostClassifier(iterations=iterations, learning_rate=learning_rate,
                              depth=depth, l2_leaf_reg=l2_leaf_reg, cat_features=cat_features,
                              random_seed=RANDOM_STATE, thread_count=-1,
                              verbose=0, allow_writing_files=False)


def make_base_estimators(best_params):
    """Новые необученные копии лучших моделей для VotingClassifier и StackingClassifier"""
    return [
        ('elasticnet', build_logreg_regularized(**best_params['linear'])),
        ('knn', build_knn(**best_params['knn'])),
        ('forest', build_forest(**best_params['forest'])),
        ('xgboost', build_xgboost(**best_params['xgboost'])),
        ('lightgbm', build_lightgbm(**best_params['lightgbm'])),
        ('catboost', build_catboost(**best_params['catboost'])),
    ]