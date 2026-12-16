"""Обучение базовой модели CatBoost и оценка на чистых и дрейфовых данных."""

from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

from src.common import data, drift_sim
from src.monitoring import features, metrics, plots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_v1.cbm"
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw5"

METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def train(X_train: pd.DataFrame, y_train: pd.Series, cat_features: list[str]) -> CatBoostClassifier:
    """Обучает CatBoost с дефолтными параметрами и random_seed=42."""
    model = CatBoostClassifier(random_seed=42, verbose=0, allow_writing_files=False)
    model.fit(X_train, y_train, cat_features=cat_features)
    return model


def _save_metrics(result: dict, path: Path) -> None:
    rows = {k: v for k, v in result.items() if k != "confusion_matrix"}
    pd.DataFrame({"metric": list(rows), "value": list(rows.values())}).to_csv(path, index=False)


def _save_confusion_matrix(result: dict, path: Path) -> None:
    cm = pd.DataFrame(
        result["confusion_matrix"],
        index=["true_bad", "true_good"],
        columns=["pred_bad", "pred_good"],
    )
    cm.to_csv(path)


def main() -> None:
    """Полный цикл: загрузка, обучение, оценка, сохранение модели и отчётов."""
    df = data.transform(data.load_credit_g())
    train_df, current = data.split(df)
    clean, drifted = drift_sim.simulate_drift(current)

    print(
        f"Размеры выборок: train={len(train_df)}, current={len(current)}, "
        f"чистый current={len(clean)}, дрейфовый current={len(drifted)}"
    )

    X_train, y_train, cat_features = features.prepare_features(train_df)
    model = train(X_train, y_train, cat_features)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_clean, y_clean, _ = features.prepare_features(clean)
    X_drifted, y_drifted, _ = features.prepare_features(drifted)
    baseline = metrics.evaluate(model, X_clean, y_clean)
    drifted_result = metrics.evaluate(model, X_drifted, y_drifted)

    _save_metrics(baseline, REPORTS_DIR / "metrics_baseline.csv")
    _save_metrics(drifted_result, REPORTS_DIR / "metrics_drifted.csv")
    _save_confusion_matrix(baseline, REPORTS_DIR / "confusion_matrix_baseline.csv")
    _save_confusion_matrix(drifted_result, REPORTS_DIR / "confusion_matrix_drifted.csv")

    importance = model.get_feature_importance(prettified=True)
    importance_df = importance.rename(
        columns={"Feature Id": "feature", "Importances": "importance"}
    )
    importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    plots.plot_metrics_comparison(
        baseline,
        drifted_result,
        REPORTS_DIR / "metrics_comparison.png",
        n_clean=len(clean),
        n_drifted=len(drifted),
    )
    plots.plot_confusion_matrices(
        baseline["confusion_matrix"],
        drifted_result["confusion_matrix"],
        REPORTS_DIR / "confusion_matrices.png",
        n_clean=len(clean),
        n_drifted=len(drifted),
    )
    plots.plot_feature_importance(importance_df, REPORTS_DIR / "feature_importance.png")
    plots.plot_eda_categorical(train_df, REPORTS_DIR / "eda_categorical.png")
    plots.plot_eda_numeric(train_df, REPORTS_DIR / "eda_numeric.png")

    for name, result in (
        ("baseline (чистый current)", baseline),
        ("drifted current", drifted_result),
    ):
        print(f"\n{name}:")
        for key in METRIC_KEYS:
            print(f"  {key}: {result[key]:.4f}")

    print("\nТоп-10 важных признаков:")
    for _, row in importance_df.nlargest(10, "importance").iterrows():
        print(f"  {row['feature']}: {row['importance']:.2f}")

    print(f"\nМодель сохранена: {MODEL_PATH}")
    print(f"Отчёты сохранены: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
