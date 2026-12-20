"""Тесты модуля переобучения PyCaret. Реальный PyCaret не запускается."""

from unittest import mock

import pandas as pd
import pytest

from src.automl import retrain
from src.common import data


def test_load_min_f1_staging_from_config():
    # порог согласован с порогом алерта Prometheus (baseline F1 0.8444 × 0.9)
    assert retrain.load_min_f1_staging() == 0.76


def test_fingerprint_df_deterministic():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert retrain._fingerprint_df(df) == retrain._fingerprint_df(df)
    other = pd.DataFrame({"a": [1, 2, 4], "b": ["x", "y", "z"]})
    assert retrain._fingerprint_df(df) != retrain._fingerprint_df(other)


def test_build_split_report_no_overlap_and_sizes():
    df = pd.DataFrame({"age": list(range(300)), "target": [1] * 210 + [0] * 90})
    reference = pd.DataFrame({"age": list(range(700)), "target": [1] * 490 + [0] * 210})
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(df)
    report = retrain.build_split_report(
        reference, df, retrain_input, ab_holdout, retrain_drifted, ab_drifted
    )
    assert report["n_retrain_input"] == 180
    assert report["n_ab_holdout"] == 120
    assert report["n_retrain_drifted"] == 108
    assert report["n_ab_drifted"] == 72
    assert report["no_overlap"]["retrain_vs_ab_clean"] is True
    assert report["no_overlap"]["retrain_vs_ab_drifted"] is True
    assert report["random_state"] == 42


def test_run_automl_propagates_pycaret_error():
    """Ошибка PyCaret не маскируется ложным успехом."""
    train_df = pd.DataFrame({"age": [1, 2, 3], "target": [1, 0, 1]})
    with (
        mock.patch("pycaret.classification.setup", side_effect=RuntimeError("pycaret boom")),
        pytest.raises(RuntimeError, match="pycaret boom"),
    ):
        retrain.run_automl(train_df)


def test_run_automl_compare_models_error_propagates():
    train_df = pd.DataFrame({"age": [1, 2, 3], "target": [1, 0, 1]})
    with (
        mock.patch("pycaret.classification.setup"),
        mock.patch("pycaret.classification.compare_models", side_effect=RuntimeError("cmp boom")),
        pytest.raises(RuntimeError, match="cmp boom"),
    ):
        retrain.run_automl(train_df)
