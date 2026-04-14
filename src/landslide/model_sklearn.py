"""scikit-learn LogisticRegression — fit, cross-validation, evaluation."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score


def fit_sklearn(
    X_train: np.ndarray, y_train: np.ndarray, seed: int = 42
) -> LogisticRegression:
    """Fit an L2-regularized logistic regression suitable for prediction."""
    # NOTE: L2 regularization is the default in sklearn; specifying it
    # explicitly triggers a deprecation warning in sklearn>=1.8.
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def evaluate(
    model: LogisticRegression, X_test: np.ndarray, y_test: np.ndarray
) -> Dict:
    """Return a metrics dictionary plus ROC arrays for plotting."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "fpr": fpr,
        "tpr": tpr,
    }


def cross_validate_auc(
    model: LogisticRegression, X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42
) -> np.ndarray:
    """k-fold stratified ROC-AUC cross-validation."""
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
