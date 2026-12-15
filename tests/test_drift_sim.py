"""Тесты имитации дрейфа. Сеть не используется."""

import pandas as pd
from pandas.testing import assert_frame_equal

from src.common import drift_sim


def make_current(n_good: int = 210, n_bad: int = 90) -> pd.DataFrame:
    """Синтетический current в формате после transform и split."""
    rows = []
    for i in range(n_good + n_bad):
        rows.append({"age": 20 + i % 50, "target": 1 if i < n_good else 0})
    return pd.DataFrame(rows)


def test_clean_equals_original():
    df = make_current()
    clean, _ = drift_sim.simulate_drift(df)
    assert_frame_equal(clean, df)


def test_original_unchanged():
    df = make_current()
    before = df.copy()
    drift_sim.simulate_drift(df)
    assert_frame_equal(df, before)


def test_age_shifted_by_five_in_drifted_only():
    df = make_current()
    clean, drifted = drift_sim.simulate_drift(df)
    merged = drifted[["age"]].join(clean[["age"]], rsuffix="_clean")
    assert (merged["age"] == merged["age_clean"] + 5).all()


def test_class_balance_in_drifted():
    df = make_current()
    _, drifted = drift_sim.simulate_drift(df)
    assert drifted["target"].value_counts().to_dict() == {0: 90, 1: 90}
    assert drifted["target"].mean() == 0.5


def test_drifted_size_after_undersampling():
    df = make_current()
    _, drifted = drift_sim.simulate_drift(df)
    assert len(drifted) == 180


def test_undersampling_without_duplicates():
    df = make_current()
    _, drifted = drift_sim.simulate_drift(df)
    assert drifted.index.is_unique
