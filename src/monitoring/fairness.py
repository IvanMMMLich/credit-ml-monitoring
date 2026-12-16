"""Fairness-анализ базовой модели по полу."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.common import data, drift_sim
from src.monitoring import features, plots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_v1.cbm"
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw5"

TARGET_COLUMN = "target"
SEX_COLUMN = "sex"
GROUPS = ("male", "female")

CAVEAT = (
    "Различия описательны; размеры групп невелики, "
    "вывод о дискриминации по одним лишь различиям не делается"
)


def load_model(path: Path = MODEL_PATH) -> CatBoostClassifier:
    """Загружает сохранённую модель CatBoost."""
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def compute_group_metrics(y_true: pd.Series, y_pred: np.ndarray, sex: pd.Series) -> dict[str, dict]:
    """Метрики по группам: размер, фактические good/bad, selection rate, TPR, FPR, F1."""
    result: dict[str, dict] = {}
    for group in GROUPS:
        mask = (sex == group).to_numpy()
        y = np.asarray(y_true)[mask]
        p = np.asarray(y_pred)[mask]
        n = int(mask.sum())
        good = int((y == 1).sum())
        bad = int((y == 0).sum())
        pred_good = int((p == 1).sum())
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        selection_rate = pred_good / n if n else None
        tpr = tp / good if good else None
        fpr = fp / bad if bad else None
        if pred_good == 0:
            f1 = 0.0
        else:
            precision = tp / pred_good
            recall = tp / good if good else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[group] = {
            "n": n,
            "actual_good": good,
            "actual_bad": bad,
            "selection_rate": selection_rate,
            "tpr": tpr,
            "fpr": fpr,
            "f1": f1,
        }
    return result


def compute_disparities(groups: dict[str, dict]) -> dict:
    """Различия в зафиксированном порядке вычитания: male - female."""
    male = groups["male"]
    female = groups["female"]

    def diff(key: str) -> float | None:
        values = (male[key], female[key])
        if any(value is None for value in values):
            return None
        return values[0] - values[1]

    return {
        "order": "male - female",
        "demographic_parity_difference": diff("selection_rate"),
        "equal_opportunity_difference": diff("tpr"),
    }


def main() -> None:
    """Полный цикл: модель, предсказания, fairness-метрики, отчёты."""
    df = data.transform(data.load_credit_g())
    train_df, current = data.split(df)
    clean, drifted = drift_sim.simulate_drift(current)

    model = load_model()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict = {"order": "male - female", "caveat": CAVEAT, "group_sizes": {}}
    rows: list[dict] = []
    panels: dict[str, tuple] = {}
    for name, current_df in (("clean", clean), ("drift", drifted)):
        X, _, _ = features.prepare_features(current_df)
        y_true = current_df[TARGET_COLUMN]
        sex = current_df[SEX_COLUMN]
        y_pred = model.predict(X)
        groups = compute_group_metrics(y_true, y_pred, sex)
        disparities = compute_disparities(groups)
        summary[name] = {
            "groups": groups,
            "demographic_parity_difference": disparities["demographic_parity_difference"],
            "equal_opportunity_difference": disparities["equal_opportunity_difference"],
        }
        summary["group_sizes"][name] = {group: groups[group]["n"] for group in GROUPS}
        panels[name] = (groups, disparities, len(current_df))
        for group in GROUPS:
            metrics = groups[group]
            rows.append(
                {
                    "dataset": name,
                    "group": group,
                    "n": metrics["n"],
                    "actual_good": metrics["actual_good"],
                    "actual_bad": metrics["actual_bad"],
                    "selection_rate": metrics["selection_rate"],
                    "tpr": metrics["tpr"],
                    "fpr": metrics["fpr"],
                    "f1": metrics["f1"],
                }
            )

    pd.DataFrame(rows).to_csv(REPORTS_DIR / "fairness.csv", index=False)
    (REPORTS_DIR / "fairness_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plots.plot_fairness(panels, REPORTS_DIR / "fairness.png", CAVEAT)

    for name, (groups, disparities, n) in panels.items():
        print(f"\n{name} current (n={n}):")
        print(
            f"  {'group':<7} {'n':>4} {'good':>5} {'bad':>4}"
            f" {'sel_rate':>9} {'TPR':>7} {'FPR':>7} {'F1':>7}"
        )
        for group in GROUPS:
            metrics = groups[group]
            print(
                f"  {group:<7} {metrics['n']:>4} {metrics['actual_good']:>5}"
                f" {metrics['actual_bad']:>4} {metrics['selection_rate']:>9.3f}"
                f" {metrics['tpr']:>7.3f} {metrics['fpr']:>7.3f} {metrics['f1']:>7.3f}"
            )
        print(f"  DP diff (male-female): {disparities['demographic_parity_difference']:+.3f}")
        print(f"  EO diff (male-female): {disparities['equal_opportunity_difference']:+.3f}")
    print(f"\nОтчёты сохранены: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
