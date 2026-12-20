"""PSI и KS-тест для числовых признаков (шаг 7).

PSI (Population Stability Index) считается по квантильным бинам reference
(по умолчанию 10 бинов). Дрейф фиксируется, если PSI хотя бы одного
числового признака строго больше порога (config.yaml, drift.psi_threshold).
KS-тест (scipy.stats.ks_2samp) — дополнительная диагностика и на решение
о дрейфе не влияет.

Правила обработки пограничных случаев:
- NaN отбрасываются в каждой выборке независимо, по каждому признаку;
- нулевые доли бинов заменяются EPS, чтобы log не давал -inf/NaN;
- повторяющиеся квантили схлопываются (np.unique), константный признак
  даёт PSI = 0;
- если после отбрасывания NaN какая-то выборка пуста, PSI = 0.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw4"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

EPS = 1e-6
N_BINS = 10
TARGET_COLUMN = "target"
FAIRNESS_COLUMN = "sex"


def load_psi_threshold() -> float:
    """Порог PSI из config.yaml (drift.psi_threshold)."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return float(cfg["drift"]["psi_threshold"])


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    """Числовые признаки модели: все числовые колонки кроме target и sex."""
    return [
        column
        for column in df.columns
        if column not in (TARGET_COLUMN, FAIRNESS_COLUMN)
        and pd.api.types.is_numeric_dtype(df[column])
    ]


def _clean(values: pd.Series) -> np.ndarray:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return array[~np.isnan(array)]


def _bin_indices(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.clip(idx, 0, edges.size - 2)


def psi(reference: pd.Series, current: pd.Series, n_bins: int = N_BINS) -> float:
    """PSI по квантильным бинам reference."""
    ref = _clean(reference)
    cur = _clean(current)
    if ref.size == 0 or cur.size == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        return 0.0
    n_actual = edges.size - 1
    ref_share = np.bincount(_bin_indices(ref, edges), minlength=n_actual)[:n_actual] / ref.size
    cur_share = np.bincount(_bin_indices(cur, edges), minlength=n_actual)[:n_actual] / cur.size
    ref_share = np.where(ref_share == 0.0, EPS, ref_share)
    cur_share = np.where(cur_share == 0.0, EPS, cur_share)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_test(reference: pd.Series, current: pd.Series) -> dict:
    """Двухвыборочный KS-тест: statistic и p_value."""
    result = ks_2samp(_clean(reference), _clean(current))
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def compute_metrics(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    threshold: float,
) -> pd.DataFrame:
    """Таблица по признакам: psi, ks_statistic, ks_p_value, psi_exceeds."""
    rows = []
    for column in columns:
        psi_value = psi(reference[column], current[column])
        ks = ks_test(reference[column], current[column])
        rows.append(
            {
                "feature": column,
                "psi": psi_value,
                "ks_statistic": ks["statistic"],
                "ks_p_value": ks["p_value"],
                "psi_exceeds": bool(psi_value > threshold),
            }
        )
    return pd.DataFrame(rows)


def build_summary(
    variant: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    metrics: pd.DataFrame,
    threshold: float,
) -> dict:
    """Сводка запуска: размеры, максимальный PSI, дрейфующие признаки, ветка."""
    drifted_features = metrics.loc[metrics["psi_exceeds"], "feature"].tolist()
    drift_detected = bool(drifted_features)
    max_row = metrics.loc[metrics["psi"].idxmax()]
    return {
        "variant": variant,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "psi_threshold": threshold,
        "max_psi": float(max_row["psi"]),
        "max_psi_feature": str(max_row["feature"]),
        "drifted_features": drifted_features,
        "drift_detected": drift_detected,
        "branch": "retrain_automl" if drift_detected else "no_drift_end",
    }


def run_variant(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    variant: str,
    threshold: float | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Полный расчёт варианта: (summary, metrics по признакам)."""
    if threshold is None:
        threshold = load_psi_threshold()
    columns = numeric_feature_columns(reference)
    metrics = compute_metrics(reference, current, columns, threshold)
    summary = build_summary(variant, reference, current, metrics, threshold)
    return summary, metrics


def save_reports(
    variant: str,
    summary: dict,
    metrics: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    """Сохраняет summary JSON и features CSV; возвращает пути."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / f"drift_{variant}_summary.json"
    features_path = reports_dir / f"drift_{variant}_features.csv"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics.to_csv(features_path, index=False)
    return summary_path, features_path
