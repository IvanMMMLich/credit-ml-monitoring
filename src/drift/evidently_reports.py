"""Отчёты Evidently для чистых и дрейфовых данных."""

import json
from pathlib import Path

import pandas as pd
import yaml
from evidently import Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset
from evidently.presets.drift import ValueDrift

from src.common import data, drift_sim
from src.monitoring import features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw5"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

TARGET_COLUMN = "target"


def load_drift_share() -> float:
    """Порог Dataset Drift из config.yaml (drift.evidently_drift_share)."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return float(cfg["drift"]["evidently_drift_share"])


def build_snapshot(
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: list[str],
    drift_share: float,
) -> Snapshot:
    """Отчёт: дрейф признаков из feature_cols и целевой переменной отдельно."""
    columns = feature_cols + [TARGET_COLUMN]
    report = Report(
        metrics=[
            DataDriftPreset(columns=feature_cols, drift_share=drift_share),
            ValueDrift(column=TARGET_COLUMN),
        ]
    )
    return report.run(
        current_data=current_df[columns],
        reference_data=train_df[columns],
    )


def summarize(
    snapshot_json: dict,
    feature_cols: list[str],
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    drift_share: float,
) -> dict:
    """Машинно-читаемая сводка: доля дрейфа и результаты по каждой колонке."""
    entries: dict[str, dict] = {}
    target: dict | None = None
    drifted_count = 0.0
    drifted_share = 0.0
    for metric in snapshot_json["metrics"]:
        config = metric["config"]
        metric_type = config["type"]
        if metric_type.endswith("ValueDrift"):
            column = config["column"]
            p_value = metric["value"]
            kind = "numeric" if pd.api.types.is_numeric_dtype(train_df[column]) else "categorical"
            entry = {
                "name": column,
                "kind": kind,
                "method": config["method"],
                "p_value": p_value,
                "threshold": config["threshold"],
                "drifted": bool(p_value < config["threshold"]),
            }
            if column == TARGET_COLUMN:
                target = entry
            else:
                entries[column] = entry
        elif metric_type.endswith("DriftedColumnsCount"):
            drifted_count = metric["value"]["count"]
            drifted_share = metric["value"]["share"]
    return {
        "n_reference": len(train_df),
        "n_current": len(current_df),
        "drifted_count": drifted_count,
        "drifted_share": drifted_share,
        "dataset_drift_share_threshold": drift_share,
        # Семантика evidently: dataset_drift = share >= drift_share
        # (evidently/legacy/calculations/data_drift.py, нестрогое сравнение).
        "dataset_drift_detected": bool(drifted_share >= drift_share),
        "columns": [entries[name] for name in feature_cols],
        "target": target,
    }


def main() -> None:
    """Полный цикл: загрузка, два прогона Evidently, HTML и сводки JSON."""
    df = data.transform(data.load_credit_g())
    train_df, current = data.split(df)
    clean, drifted = drift_sim.simulate_drift(current)

    X_train, _, _ = features.prepare_features(train_df)
    feature_cols = list(X_train.columns)
    drift_share = load_drift_share()
    print(f"Признаков в анализе: {len(feature_cols)}; sex среди признаков: {'sex' in feature_cols}")
    print(f"Порог Dataset Drift (config.yaml): {drift_share}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, current_df in (("clean", clean), ("drift", drifted)):
        snapshot = build_snapshot(train_df, current_df, feature_cols, drift_share)
        html_path = REPORTS_DIR / f"evidently_{name}.html"
        # evidently 0.7.23: save_html принимает только str, не pathlib.Path.
        snapshot.save_html(str(html_path))
        summary = summarize(snapshot.dict(), feature_cols, train_df, current_df, drift_share)
        summary_path = REPORTS_DIR / f"evidently_{name}_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        drifted_names = [c["name"] for c in summary["columns"] if c["drifted"]]
        print(f"\n{name} current (n={summary['n_current']}):")
        print(
            f"  Дрейфующих признаков: {summary['drifted_count']:.0f}"
            f" из {len(feature_cols)} (доля {summary['drifted_share']:.1%})"
        )
        print(f"  Список: {drifted_names}")
        print(
            f"  Dataset Drift: detected={summary['dataset_drift_detected']}"
            f" (порог {summary['dataset_drift_share_threshold']})"
        )
        print(
            f"  target: p={summary['target']['p_value']:.4f},"
            f" drifted={summary['target']['drifted']}"
        )
        print(f"  Сохранено: {html_path.name}, {summary_path.name}")


if __name__ == "__main__":
    main()
