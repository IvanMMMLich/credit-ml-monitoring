"""Регистрация кандидата (модель B) в MLflow Registry со стадией Staging (шаг 8).

Отличается от register_model.py (CatBoost A → Production): здесь регистрируется
sklearn-pipeline из PyCaret через mlflow.sklearn (флейвор, который впоследствии
сможет загрузить Flask). Идемпотентность — по отпечатку файла модели и
обучающего набора: повторный запуск с теми же данными не создаёт новую версию.

Кандидат переводится в Staging только если holdout F1 >= mlflow.min_f1_staging;
иначе версия создаётся, но в Staging не переводится (честный результат).
Версия 1 (Production) и Archived на этом шаге не изменяются.
Ошибки MLflow не маскируются — пробрасываются наружу.
"""

import hashlib
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from mlflow import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DEFAULT_TRACKING_URI = "http://localhost:5001"
FINGERPRINT_PARAM = "candidate_fingerprint"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_min_f1_staging() -> float:
    """Минимальный F1 для Staging из config.yaml (mlflow.min_f1_staging)."""
    return float(load_config()["mlflow"]["min_f1_staging"])


def load_registered_model_name() -> str:
    """Имя зарегистрированной модели из config.yaml (mlflow.registered_model_name)."""
    return load_config()["mlflow"]["registered_model_name"]


def candidate_fingerprint(model_path: Path, train_fingerprint: str) -> str:
    """Отпечаток кандидата = SHA-256(байты файла модели + отпечаток обучающего набора)."""
    h = hashlib.sha256()
    h.update(model_path.read_bytes())
    h.update(train_fingerprint.encode("utf-8"))
    return h.hexdigest()


def find_version_with_fingerprint(client, model_name: str, fingerprint: str):
    """Версия из реестра с тем же отпечатком или None, если такой нет."""
    for version in client.search_model_versions(f"name='{model_name}'"):
        run = client.get_run(version.run_id)
        if run.data.params.get(FINGERPRINT_PARAM) == fingerprint:
            return version
    return None


def log_and_register(
    model_path: Path,
    f1: float,
    fingerprint: str,
    train_fingerprint: str,
    model_name: str,
    n_train: int,
    min_f1: float,
):
    """Run с параметрами/метриками, логирование sklearn-модели, регистрация в реестре."""
    model = joblib.load(model_path)
    with mlflow.start_run(run_name=f"register_staging_{model_name}"):
        mlflow.log_params(
            {
                "model_type": "PyCaretPipeline",
                "random_seed": 42,
                "dataset": "credit-g",
                "n_train": n_train,
                FINGERPRINT_PARAM: fingerprint,
                "train_fingerprint": train_fingerprint,
            }
        )
        mlflow.log_metrics({"f1": f1, "min_f1_staging": min_f1})
        mlflow.sklearn.log_model(model, artifact_path="model")
        run_id = mlflow.active_run().info.run_id
    return mlflow.register_model(f"runs:/{run_id}/model", model_name)


def register_candidate(summary: dict, tracking_uri: str | None = None) -> dict:
    """Идемпотентная регистрация кандидата. Возвращает результат-словарь.

    summary — dict из retrain (model_path, train_fingerprint, holdout_f1, n_train).
    """
    model_name = load_registered_model_name()
    min_f1 = load_min_f1_staging()
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)

    model_path = Path(summary["model_path"])
    fingerprint = candidate_fingerprint(model_path, summary["train_fingerprint"])

    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    existing = find_version_with_fingerprint(client, model_name, fingerprint)
    if existing is not None:
        return {
            "status": "skipped",
            "version": existing.version,
            "stage": existing.current_stage,
            "f1": summary["holdout_f1"],
            "min_f1": min_f1,
            "message": (
                f"Версия с тем же отпечатком уже существует: {model_name} "
                f"v{existing.version} ({existing.current_stage}). Новая версия не создана."
            ),
        }

    f1 = summary["holdout_f1"]
    version = log_and_register(
        model_path,
        f1,
        fingerprint,
        summary["train_fingerprint"],
        model_name,
        summary["n_train"],
        min_f1,
    )

    if f1 >= min_f1:
        # archive_existing_versions=False — Production (v1) и Archived не трогаем.
        client.transition_model_version_stage(
            name=model_name,
            version=version.version,
            stage="Staging",
            archive_existing_versions=False,
        )
        stage = "Staging"
        message = (
            f"Зарегистрирована версия {version.version} модели {model_name}, "
            f"переведена в Staging (holdout F1={f1:.4f} >= {min_f1})."
        )
    else:
        stage = version.current_stage
        message = (
            f"Зарегистрирована версия {version.version} модели {model_name}, "
            f"но НЕ переведена в Staging: holdout F1={f1:.4f} < {min_f1}."
        )

    return {
        "status": "registered",
        "version": version.version,
        "stage": stage,
        "f1": f1,
        "min_f1": min_f1,
        "message": message,
    }
