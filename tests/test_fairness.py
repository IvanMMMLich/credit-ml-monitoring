"""Тесты fairness-анализа. Сеть не используется."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import fairness


@pytest.fixture()
def example():
    """Male: y=[1,1,0,0], pred=[1,1,1,0]; female: y=[1,1,0,0], pred=[1,0,0,0]."""
    y_true = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    sex = pd.Series(["male"] * 4 + ["female"] * 4)
    return y_true, y_pred, sex


def test_group_metrics_exact_values(example):
    y_true, y_pred, sex = example
    groups = fairness.compute_group_metrics(y_true, y_pred, sex)
    male = groups["male"]
    assert male["n"] == 4
    assert male["actual_good"] == 2
    assert male["actual_bad"] == 2
    assert male["selection_rate"] == pytest.approx(0.75)
    assert male["tpr"] == pytest.approx(1.0)
    assert male["fpr"] == pytest.approx(0.5)
    assert male["f1"] == pytest.approx(0.8)
    female = groups["female"]
    assert female["selection_rate"] == pytest.approx(0.25)
    assert female["tpr"] == pytest.approx(0.5)
    assert female["fpr"] == pytest.approx(0.0)
    assert female["f1"] == pytest.approx(2 / 3)


def test_disparities_order_male_minus_female(example):
    y_true, y_pred, sex = example
    groups = fairness.compute_group_metrics(y_true, y_pred, sex)
    disparities = fairness.compute_disparities(groups)
    assert disparities["order"] == "male - female"
    assert disparities["demographic_parity_difference"] == pytest.approx(0.5)
    assert disparities["equal_opportunity_difference"] == pytest.approx(0.5)


def test_zero_denominators_give_none(example):
    y_true = pd.Series([0, 0])
    y_pred = np.array([0, 0])
    sex = pd.Series(["male", "male"])
    groups = fairness.compute_group_metrics(y_true, y_pred, sex)
    male = groups["male"]
    assert male["tpr"] is None
    assert male["fpr"] == pytest.approx(0.0)
    assert male["selection_rate"] == pytest.approx(0.0)
    assert male["f1"] == pytest.approx(0.0)
    disparities = fairness.compute_disparities(groups)
    assert disparities["equal_opportunity_difference"] is None
