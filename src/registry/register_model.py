"""Регистрация базовой модели CatBoost в MLflow Model Registry со стадией Production."""

import hashlib
import os
from pathlib import Path

import mlflow
import mlflow.catboost
import yaml
from catboost import CatBoostClassifier
from dotenv import load_dotenv
from mlflow import MlflowClient

from src.common import data
from src.monitoring import features, metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_v1.cbm"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DEFAULT_TRACKING_URI = "http://localhost:5001"
DEFAULT_EXPERIMENT_NAME = "credit-ml-monitoring"
FINGERPRINT_PARAM = "model_fingerprint"
METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def model_fingerprint(path: Path) -> str:
    """SHA-256 файла модели — отпечаток для защиты от дублей при повторном запуске."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registered_model_name() -> str:
    """Имя зарегистрированной модели из config.yaml (mlflow.registered_model_name)."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config["mlflow"]["registered_model_name"]


def compute_baseline_metrics(model, current_df) -> dict:
    """Фактические baseline-метрики модели на чистом current (тот же путь, что в train_baseline)."""
    X, y, _ = features.prepare_features(current_df)
    result = metrics.evaluate(model, X, y)
    return {key: result[key] for key in METRIC_KEYS}


def find_version_with_fingerprint(client, model_name: str, fingerprint: str):
    """Версия из реестра с тем же отпечатком файла модели или None, если такой нет."""
    for version in client.search_model_versions(f"name='{model_name}'"):
        run = client.get_run(version.run_id)
        if run.data.params.get(FINGERPRINT_PARAM) == fingerprint:
            return version
    return None


def log_and_register(
    model, baseline: dict, fingerprint: str, model_name: str, n_train: int, n_current: int
):
    """Run с параметрами и метриками, логирование модели CatBoost и регистрация в реестре."""
    with mlflow.start_run(run_name=f"register_{model_name}"):
        mlflow.log_params(
            {
                "model_type": "CatBoostClassifier",
                "random_seed": 42,
                "dataset": "credit-g",
                "n_train": n_train,
                "n_current": n_current,
                FINGERPRINT_PARAM: fingerprint,
            }
        )
        mlflow.log_metrics(baseline)
        mlflow.catboost.log_model(model, artifact_path="model")
        run_id = mlflow.active_run().info.run_id
    return mlflow.register_model(f"runs:/{run_id}/model", model_name)


def register_fresh_model(client, model_name: str, fingerprint: str) -> None:
    """Полная регистрация новой версии: данные, метрики, логирование, перевод в Production."""
    df = data.transform(data.load_credit_g())
    train_df, current = data.split(df)
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))

    baseline = compute_baseline_metrics(model, current)
    print(
        "Baseline-метрики (чистый current): "
        + ", ".join(f"{k}={v:.4f}" for k, v in baseline.items())
    )

    version = log_and_register(
        model, baseline, fingerprint, model_name, n_train=len(train_df), n_current=len(current)
    )
    client.transition_model_version_stage(
        name=model_name,
        version=version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Зарегистрирована версия {version.version} модели {model_name}, стадия Production.")


def main() -> None:
    """Точка входа: идемпотентная регистрация модели A в Production."""
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME)
    model_name = load_registered_model_name()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. "
            "Сначала выполните: poetry run python -m src.monitoring.train_baseline"
        )

    fingerprint = model_fingerprint(MODEL_PATH)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    existing = find_version_with_fingerprint(client, model_name, fingerprint)
    if existing is not None:
        if existing.current_stage == "Production":
            print(
                f"Модель {model_name} уже зарегистрирована: версия {existing.version}, "
                "стадия Production. Повторная регистрация не требуется."
            )
            return
        client.transition_model_version_stage(
            name=model_name,
            version=existing.version,
            stage="Production",
            archive_existing_versions=True,
        )
        print(f"Версия {existing.version} модели {model_name} переведена в Production.")
        return

    register_fresh_model(client, model_name, fingerprint)


if __name__ == "__main__":
    main()
