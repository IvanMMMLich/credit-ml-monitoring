"""Переобучение модели B через PyCaret (ДЗ 4 / шаг 8).

Пайплайн: reference=700 + retrain drifted=108 → PyCaret setup /
compare_models(sort="F1") / finalize_model / save_model в models/.
A/B holdout (120 строк) в PyCaret НЕ передаётся — он independence-набор для
последующего A/B-тестирования.

Отчёты в reports/hw4/: data_split.json, automl_models.csv, automl_summary.json.
Метрика для порога Staging — holdout F1 лучшей модели на внутреннем 30%
holdout PyCaret (модель отобрана на 70%, holdout не участвовал в обучении).
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from src.common import data
from src.monitoring import features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw4"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

SESSION_ID = 42
EXPERIMENT_NAME = "credit_g_automl"
MODEL_STEM = "automl_b"  # models/automl_b.pkl


def load_min_f1_staging() -> float:
    """Минимальный F1 для Staging из config.yaml (mlflow.min_f1_staging)."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return float(cfg["mlflow"]["min_f1_staging"])


def _fingerprint_df(df: pd.DataFrame) -> str:
    """SHA-256 канонического CSV-представления DataFrame (стабилен между запусками)."""
    return hashlib.sha256(df.to_csv().encode("utf-8")).hexdigest()


def _class_share(frame: pd.DataFrame) -> dict:
    counts = frame["target"].value_counts(normalize=True)
    return {str(int(k)): round(float(v), 4) for k, v in sorted(counts.items())}


def build_split_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    retrain_input: pd.DataFrame,
    ab_holdout: pd.DataFrame,
    retrain_drifted: pd.DataFrame,
    ab_drifted: pd.DataFrame,
    random_state: int = 42,
) -> dict:
    """data_split.json: размеры, random_state, доли классов, отпечатки, отсутствие пересечения."""
    clean_overlap = sorted(set(retrain_input.index) & set(ab_holdout.index))
    drifted_overlap = sorted(set(retrain_drifted.index) & set(ab_drifted.index))
    return {
        "random_state": random_state,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "n_retrain_input": int(len(retrain_input)),
        "n_ab_holdout": int(len(ab_holdout)),
        "n_retrain_drifted": int(len(retrain_drifted)),
        "n_ab_drifted": int(len(ab_drifted)),
        "class_share": {
            "current": _class_share(current),
            "retrain_input": _class_share(retrain_input),
            "ab_holdout": _class_share(ab_holdout),
            "retrain_drifted": _class_share(retrain_drifted),
            "ab_drifted": _class_share(ab_drifted),
        },
        "fingerprints": {
            "retrain_input": _fingerprint_df(retrain_input),
            "ab_holdout": _fingerprint_df(ab_holdout),
            "retrain_drifted": _fingerprint_df(retrain_drifted),
            "ab_drifted": _fingerprint_df(ab_drifted),
        },
        "no_overlap": {
            "retrain_vs_ab_clean": not clean_overlap,
            "retrain_vs_ab_drifted": not drifted_overlap,
            "clean_overlap_indices": clean_overlap[:10],
            "drifted_overlap_indices": drifted_overlap[:10],
        },
    }


def _patch_pycaret_mlflow_logger() -> None:
    """Совместимость PyCaret 3.3.2 с mlflow 2.22.5 при log_experiment=True.

    PyCaret-логгер обращается к mlflow `_active_run_stack` как к списку
    (.copy()/.append()/.clear()), а в mlflow 2.22.5 это ThreadLocalVariable
    (обёртка над списком без list-методов) — setup падает с AttributeError.
    Заменяем два контекст-менеджера версиями через .get()/.set(); версии
    pycaret/mlflow не меняются, остальной код PyCaret не затрагивается.
    """
    from contextlib import contextmanager, suppress

    import pycaret.loggers.mlflow_logger as mll
    from mlflow.tracking.fluent import _active_run_stack

    @contextmanager
    def set_active_mlflow_run(run):
        stack = _active_run_stack.get()
        stack.append(run)
        try:
            yield
        finally:
            with suppress(ValueError):
                stack.remove(run)

    @contextmanager
    def clean_active_mlflow_run():
        stack = _active_run_stack.get()
        old_run_stack = stack.copy()
        stack.clear()
        try:
            yield
        finally:
            active_run = stack[-1] if stack else None
            stack.clear()
            stack.extend(old_run_stack)
            if active_run is not None:
                stack.append(active_run)

    mll.set_active_mlflow_run = set_active_mlflow_run
    mll.clean_active_mlflow_run = clean_active_mlflow_run


def run_automl(train_df: pd.DataFrame) -> dict:
    """Цикл PyCaret на train_df: setup, compare_models(sort=F1), finalize_model.

    Возвращает лучшую модель, финальный pipeline, leaderboard и F1
    (кросс-валидация и внутренний holdout PyCaret). Ошибки PyCaret не
    маскируются — пробрасываются наружу.
    """
    import pycaret.classification as pc
    import pycaret.classification.functional as pc_func
    from sklearn.metrics import f1_score

    _patch_pycaret_mlflow_logger()

    pc.setup(
        train_df,
        target="target",
        session_id=SESSION_ID,
        log_experiment=True,
        experiment_name=EXPERIMENT_NAME,
        html=False,
        verbose=False,
        n_jobs=1,
    )
    best = pc.compare_models(sort="F1")
    leaderboard = pc.get_leaderboard().sort_values("F1", ascending=False).reset_index(drop=True)
    final_model = pc.finalize_model(best)

    # Holdout F1: лучшая модель (обучалась на 70%) на внутреннем 30% holdout.
    # compare_models возвращает raw-estimator, обученный на transformed-признаках.
    exp = pc_func._CURRENT_EXPERIMENT
    holdout_f1 = float(f1_score(exp.y_test, best.predict(exp.X_test_transformed)))

    # Алиас PyCaret лучшей модели (например "lr"). Колонка "Model" лидерборда
    # содержит объект модели (Pipeline), а не алиас, поэтому берём алиас из
    # библиотеки моделей; если недоступен — отображаемое имя из лидерборда.
    best_alias = None
    try:
        from pycaret.utils.generic import get_model_id

        best_alias = get_model_id(best, getattr(exp, "_all_models_internal", {}))
    except Exception:
        best_alias = None
    if not best_alias:
        best_alias = str(leaderboard.iloc[0]["Model Name"])

    return {
        "best": best,
        "final_model": final_model,
        "leaderboard": leaderboard,
        "holdout_f1": holdout_f1,
        "cv_f1": float(leaderboard.iloc[0]["F1"]),
        "best_class": type(best).__name__,
        "best_alias": best_alias,
    }


def retrain(save_reports: bool = True) -> dict:
    """Полный цикл переобучения. Возвращает summary dict (для XCom)."""
    import pycaret.classification as pc

    df = data.transform(data.load_credit_g())
    reference, current = data.split(df)
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(current)

    # Обучающий набор: reference + retrain drifted. A/B holdout НЕ входит.
    combined = pd.concat([reference, retrain_drifted])
    X, y, _ = features.prepare_features(combined)
    train_df = X.assign(target=y)
    train_fingerprint = _fingerprint_df(train_df)

    result = run_automl(train_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{MODEL_STEM}.pkl"
    # save_model пишет {model_name}.pkl в переданный путь (абсолютный — в models/).
    pc.save_model(result["final_model"], str(model_path.with_suffix("")), verbose=False)
    model_fingerprint = hashlib.sha256(model_path.read_bytes()).hexdigest()

    min_f1 = load_min_f1_staging()
    summary = {
        "best_model_class": result["best_class"],
        "best_model_alias": result["best_alias"],
        "cv_f1": result["cv_f1"],
        "holdout_f1": result["holdout_f1"],
        "min_f1_staging": min_f1,
        "staging_threshold_passed": bool(result["holdout_f1"] >= min_f1),
        "n_reference": int(len(reference)),
        "n_retrain_drifted": int(len(retrain_drifted)),
        "n_train": int(len(train_df)),
        "train_fingerprint": train_fingerprint,
        "model_path": str(model_path),
        "model_fingerprint": model_fingerprint,
        "session_id": SESSION_ID,
        "experiment_name": EXPERIMENT_NAME,
    }

    if save_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        result["leaderboard"].to_csv(REPORTS_DIR / "automl_models.csv", index=False)
        split_report = build_split_report(
            reference, current, retrain_input, ab_holdout, retrain_drifted, ab_drifted
        )
        (REPORTS_DIR / "data_split.json").write_text(
            json.dumps(split_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (REPORTS_DIR / "automl_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return summary
