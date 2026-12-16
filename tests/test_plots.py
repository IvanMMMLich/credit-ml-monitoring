"""Тесты построения графиков. Сеть не используется."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import plots

METRICS = {
    "accuracy": 0.77,
    "precision": 0.79,
    "recall": 0.90,
    "f1": 0.84,
    "roc_auc": 0.78,
    "confusion_matrix": np.array([[40, 50], [20, 190]]),
}


@pytest.fixture()
def train_df():
    rng = np.random.default_rng(42)
    n = 80
    return pd.DataFrame(
        {
            "checking_status": rng.choice(list(plots.CHECKING_STATUS_RU), n),
            "purpose": rng.choice(list(plots.PURPOSE_RU), n),
            "credit_history": rng.choice(list(plots.CREDIT_HISTORY_RU), n),
            "housing": rng.choice(list(plots.HOUSING_RU), n),
            "age": rng.integers(19, 70, n),
            "duration": rng.integers(4, 48, n),
            "credit_amount": rng.integers(500, 15000, n),
            "installment_commitment": rng.integers(1, 5, n),
            "target": rng.integers(0, 2, n),
        }
    )


def test_reorient_confusion_matrix():
    cm = plots._reorient_confusion_matrix([[40, 50], [20, 190]])
    np.testing.assert_array_equal(cm, [[190, 50], [20, 40]])


def test_metrics_comparison(tmp_path):
    path = tmp_path / "metrics_comparison.png"
    plots.plot_metrics_comparison(METRICS, METRICS, path, n_clean=300, n_drifted=180)
    assert path.exists()
    assert path.stat().st_size > 0


def test_confusion_matrices(tmp_path):
    path = tmp_path / "confusion_matrices.png"
    plots.plot_confusion_matrices(
        METRICS["confusion_matrix"],
        METRICS["confusion_matrix"],
        path,
        n_clean=300,
        n_drifted=180,
    )
    assert path.exists()
    assert path.stat().st_size > 0


def test_feature_importance_with_unknown_feature(tmp_path):
    importance_df = pd.DataFrame(
        {
            "feature": ["checking_status", "purpose", "unknown_feature"],
            "importance": [15.0, 9.8, 5.0],
        }
    )
    path = tmp_path / "feature_importance.png"
    plots.plot_feature_importance(importance_df, path)
    assert path.exists()
    assert path.stat().st_size > 0


def test_eda_categorical(tmp_path, train_df):
    path = tmp_path / "eda_categorical.png"
    plots.plot_eda_categorical(train_df, path)
    assert path.exists()
    assert path.stat().st_size > 0


def test_eda_numeric(tmp_path, train_df):
    path = tmp_path / "eda_numeric.png"
    plots.plot_eda_numeric(train_df, path)
    assert path.exists()
    assert path.stat().st_size > 0
