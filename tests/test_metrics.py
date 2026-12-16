"""Тесты расчёта метрик. Сеть не используется."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.monitoring import metrics


def test_compute_metrics_keys():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.1, 0.8, 0.2])
    result = metrics.compute_metrics(y_true, y_pred, y_prob)
    assert set(result) == {"accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"}


def test_perfect_predictions():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.1, 0.8, 0.2])
    result = metrics.compute_metrics(y_true, y_pred, y_prob)
    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["roc_auc"] == 1.0
    np.testing.assert_array_equal(result["confusion_matrix"], [[2, 0], [0, 2]])


def test_known_confusion_matrix():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 1])
    y_prob = np.array([0.7, 0.4, 0.3, 0.6])
    result = metrics.compute_metrics(y_true, y_pred, y_prob)
    np.testing.assert_array_equal(result["confusion_matrix"], [[1, 1], [1, 1]])
    assert result["accuracy"] == 0.5


def test_evaluate_with_tiny_catboost_model():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"f_num": rng.integers(0, 100, 60), "f_cat": rng.choice(["a", "b"], 60)})
    y = pd.Series((X["f_num"] > 50).astype(int))
    model = CatBoostClassifier(random_seed=42, verbose=0, allow_writing_files=False, iterations=10)
    model.fit(X, y, cat_features=["f_cat"])
    result = metrics.evaluate(model, X, y)
    assert result["accuracy"] > 0.8
