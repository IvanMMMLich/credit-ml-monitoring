"""Расчёт метрик оценки модели."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """Считает accuracy, precision, recall, F1, ROC-AUC и confusion matrix.

    Положительный класс — 1 (good).
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """Считает метрики на данных с помощью обученной модели."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return compute_metrics(y, y_pred, y_prob)
