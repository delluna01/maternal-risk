"""Model definitions, hyper-parameter search spaces and tuning helpers."""
from __future__ import annotations

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import RANDOM_STATE
from .preprocessing import make_preprocessor

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def model_specs():
    """name -> (estimator, needs_scaling, search space, n_iter)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, solver="liblinear", random_state=RANDOM_STATE),
            True,
            {"clf__C": loguniform(1e-3, 1e2), "clf__penalty": ["l1", "l2"],
             "clf__class_weight": [None, "balanced"]}, 20),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            False,
            {"clf__max_depth": randint(2, 12), "clf__min_samples_leaf": randint(5, 80),
             "clf__criterion": ["gini", "entropy"], "clf__class_weight": [None, "balanced"]}, 25),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            False,
            {"clf__n_estimators": randint(100, 300), "clf__max_depth": randint(4, 20),
             "clf__min_samples_leaf": randint(1, 20), "clf__max_features": ["sqrt", 0.3, 0.5],
             "clf__class_weight": [None, "balanced_subsample"]}, 12),
        "XGBoost": (
            XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1, tree_method="hist"),
            False,
            {"clf__n_estimators": randint(100, 400), "clf__max_depth": randint(2, 7),
             "clf__learning_rate": loguniform(0.01, 0.3), "clf__subsample": uniform(0.6, 0.4),
             "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 10),
             "clf__reg_lambda": loguniform(0.1, 20)}, 20),
    }


def build_pipeline(estimator, X, scale: bool, strategy: str = "median") -> Pipeline:
    return Pipeline([("prep", make_preprocessor(X, scale=scale, strategy=strategy)), ("clf", estimator)])


def tune(name: str, X_train, y_train, scoring: str = "roc_auc"):
    """Randomised search with stratified 5-fold CV on the TRAINING set only."""
    est, scale, space, n_iter = model_specs()[name]
    search = RandomizedSearchCV(build_pipeline(est, X_train, scale), space, n_iter=n_iter, scoring=scoring,
                                cv=CV, random_state=RANDOM_STATE, n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    return search
