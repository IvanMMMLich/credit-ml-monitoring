"""Тесты PSI и KS. Airflow не импортируется, сеть не используется."""

import numpy as np
import pandas as pd

from src.common import data, drift_sim
from src.drift import psi_ks


def test_psi_identical_distributions_zero():
    rng = np.random.default_rng(42)
    series = pd.Series(rng.normal(size=500))
    assert psi_ks.psi(series, series) == 0.0


def test_psi_shift_increases_psi():
    rng = np.random.default_rng(42)
    reference = pd.Series(rng.normal(0.0, 1.0, 1000))
    same = pd.Series(rng.normal(0.0, 1.0, 1000))
    shifted = pd.Series(rng.normal(2.0, 1.0, 1000))
    assert psi_ks.psi(reference, shifted) > psi_ks.psi(reference, same)


def test_psi_zero_shares_no_nan_inf():
    reference = pd.Series(np.arange(100.0))
    current = pd.Series(np.arange(100.0, 200.0))  # полностью вне диапазона reference
    value = psi_ks.psi(reference, current)
    assert np.isfinite(value)


def test_psi_constant_feature():
    reference = pd.Series([5.0] * 100)
    current = pd.Series([5.0] * 50)
    assert psi_ks.psi(reference, current) == 0.0


def test_psi_repeated_quantiles():
    reference = pd.Series([0.0] * 60 + [1.0] * 40)
    current = pd.Series([0.0] * 30 + [1.0] * 70)
    assert np.isfinite(psi_ks.psi(reference, current))


def test_psi_nan_dropped_per_documented_rule():
    reference = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0])
    current = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, np.nan])
    value = psi_ks.psi(reference, current)
    assert np.isfinite(value)
    assert value == psi_ks.psi(reference.dropna(), current.dropna())


def test_strict_threshold_rule():
    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0.0, 1.0, 500))
    current = pd.Series(rng.normal(0.5, 1.0, 500))
    psi_value = psi_ks.psi(reference, current)
    ref_df = pd.DataFrame({"x": reference})
    cur_df = pd.DataFrame({"x": current})
    # порог ровно равен PSI -> дрейфа нет (правило строгое: PSI > threshold)
    equal = psi_ks.compute_metrics(ref_df, cur_df, ["x"], psi_value)
    assert not bool(equal.loc[0, "psi_exceeds"])
    # порог чуть меньше PSI -> дрейф есть
    below = psi_ks.compute_metrics(ref_df, cur_df, ["x"], psi_value - 1e-9)
    assert bool(below.loc[0, "psi_exceeds"])


def test_ks_returns_statistic_and_p_value():
    rng = np.random.default_rng(42)
    reference = pd.Series(rng.normal(0.0, 1.0, 300))
    current = pd.Series(rng.normal(1.0, 1.0, 300))
    result = psi_ks.ks_test(reference, current)
    assert set(result) == {"statistic", "p_value"}
    assert 0.0 <= result["statistic"] <= 1.0
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["p_value"] < 0.05  # сдвинутые выборки значимо различаются


def test_numeric_feature_columns_excludes_target_and_sex():
    df = pd.DataFrame({"age": [1], "target": [1], "sex": ["male"], "note": ["x"]})
    assert psi_ks.numeric_feature_columns(df) == ["age"]


def test_clean_and_drifted_from_existing_functions():
    rng = np.random.default_rng(42)
    rows = [
        {
            "class": "1" if i < 700 else "2",
            "age": int(rng.integers(20, 70)),
            "personal_status": "male div/dep/mar" if i % 2 == 0 else "female sing",
            "credit_amount": 1000 + i,
        }
        for i in range(1000)
    ]
    df = data.transform(pd.DataFrame(rows))
    reference, current = data.split(df)
    clean, drifted = drift_sim.simulate_drift(current)

    assert len(reference) == 700
    assert len(clean) == len(current) == 300
    assert len(drifted) == 180
    assert drifted["target"].value_counts().to_dict() == {0: 90, 1: 90}

    psi_clean_age = psi_ks.psi(reference["age"], clean["age"])
    psi_drifted_age = psi_ks.psi(reference["age"], drifted["age"])
    assert psi_drifted_age > psi_clean_age


def test_save_reports_writes_json_and_csv(tmp_path):
    reference = pd.DataFrame({"age": np.arange(100.0)})
    current = pd.DataFrame({"age": np.arange(100.0) + 5})
    summary, metrics = psi_ks.run_variant(reference, current, "drifted", threshold=0.2)
    summary_path, features_path = psi_ks.save_reports(
        "drifted", summary, metrics, reports_dir=tmp_path
    )
    assert summary_path.name == "drift_drifted_summary.json"
    assert features_path.name == "drift_drifted_features.csv"
    assert summary_path.exists()
    assert features_path.exists()
    assert list(metrics.columns) == [
        "feature",
        "psi",
        "ks_statistic",
        "ks_p_value",
        "psi_exceeds",
    ]


def test_save_reports_json_ends_with_single_newline(tmp_path):
    reference = pd.DataFrame({"age": np.arange(100.0)})
    current = pd.DataFrame({"age": np.arange(100.0) + 5})
    summary, metrics = psi_ks.run_variant(reference, current, "clean", threshold=0.2)
    summary_path, _ = psi_ks.save_reports("clean", summary, metrics, reports_dir=tmp_path)
    text = summary_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert not text.endswith("\n\n")
