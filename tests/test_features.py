"""Тесты подготовки признаков. Сеть не используется."""

import pandas as pd

from src.monitoring import features


def make_synth_df() -> pd.DataFrame:
    """Синтетический DataFrame в формате после transform."""
    return pd.DataFrame(
        {
            "age": [25, 30, 45, 50],
            "credit_amount": [1000, 2000, 3000, 4000],
            "checking_status": ["A", "B", "A", "C"],
            "personal_status": ["male sing", "female div/dep/mar", "male sing", "female sing"],
            "sex": ["male", "female", "male", "female"],
            "target": [1, 0, 1, 0],
        }
    )


def test_prepare_features_excludes_target_and_sex():
    df = make_synth_df()
    X, _, _ = features.prepare_features(df)
    assert "target" not in X.columns
    assert "sex" not in X.columns
    assert "age" in X.columns
    assert "checking_status" in X.columns


def test_y_is_target():
    df = make_synth_df()
    _, y, _ = features.prepare_features(df)
    assert y.tolist() == df["target"].tolist()


def test_cat_features_by_dtype():
    df = make_synth_df()
    _, _, cat_features = features.prepare_features(df)
    assert "checking_status" in cat_features
    assert "age" not in cat_features
    assert "credit_amount" not in cat_features
    assert "sex" not in cat_features
