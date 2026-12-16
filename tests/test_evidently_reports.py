"""Тесты отчётов Evidently. Сеть не используется."""

import json

import numpy as np
import pandas as pd
import pytest

from src.drift import evidently_reports

FEATURE_COLS = ["num_stable", "num_shift", "cat_stable"]
DRIFT_SHARE = 0.15


@pytest.fixture()
def synth_frames():
    rng = np.random.default_rng(42)
    n = 150
    train = pd.DataFrame(
        {
            "num_stable": rng.normal(0, 1, n),
            "num_shift": rng.normal(0, 1, n),
            "cat_stable": rng.choice(["a", "b"], n),
            "target": rng.integers(0, 2, n),
        }
    )
    current = train.copy()
    current["num_shift"] = rng.normal(1.5, 1, n)
    return train, current


def test_build_snapshot_summarize_and_html(synth_frames, tmp_path):
    train, current = synth_frames
    snapshot = evidently_reports.build_snapshot(train, current, FEATURE_COLS, DRIFT_SHARE)
    html_path = tmp_path / "report.html"
    # evidently 0.7.23: save_html принимает только str, не pathlib.Path.
    snapshot.save_html(str(html_path))
    assert html_path.stat().st_size > 0

    summary = evidently_reports.summarize(
        snapshot.dict(), FEATURE_COLS, train, current, DRIFT_SHARE
    )
    assert summary["n_reference"] == len(train)
    assert summary["n_current"] == len(current)
    assert [c["name"] for c in summary["columns"]] == FEATURE_COLS
    shifted = next(c for c in summary["columns"] if c["name"] == "num_shift")
    stable = next(c for c in summary["columns"] if c["name"] == "num_stable")
    assert shifted["drifted"] is True
    assert stable["drifted"] is False
    assert summary["drifted_count"] == 1.0
    assert 0.0 <= summary["drifted_share"] <= 1.0
    assert summary["target"]["name"] == "target"
    assert summary["dataset_drift_share_threshold"] == DRIFT_SHARE
    assert summary["dataset_drift_detected"] is True
    # Нестрогое сравнение evidently: при равенстве вердикт остаётся detected.
    equal_summary = evidently_reports.summarize(
        snapshot.dict(), FEATURE_COLS, train, current, summary["drifted_share"]
    )
    assert equal_summary["dataset_drift_detected"] is True
    json.dumps(summary)


def test_extra_columns_excluded_from_report(synth_frames):
    train, current = synth_frames
    train = train.assign(sex="male")
    current = current.assign(sex="male")
    snapshot = evidently_reports.build_snapshot(train, current, FEATURE_COLS, DRIFT_SHARE)
    summary = evidently_reports.summarize(
        snapshot.dict(), FEATURE_COLS, train, current, DRIFT_SHARE
    )
    assert all(c["name"] != "sex" for c in summary["columns"])
    assert summary["target"]["name"] == "target"
