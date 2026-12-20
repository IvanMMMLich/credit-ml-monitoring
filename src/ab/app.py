"""Flask A/B-роутер модели кредитного скоринга (шаг 9).

Сервис загружает две версии зарегистрированной модели credit_g_model из MLflow
Registry (Production — модель A, Staging — модель B) и детерминированно
маршрутизирует запросы между ними по SHA256(user_id). Доля трафика B меняется
на лету через POST /config без перезапуска. Каждый запрос пишется в
logs/ab_requests.csv (без истинного target — он хранится отдельно).

Приложение тестируемо через фабрику create_app: в тесты модели и начальные
параметры инжектируются, реальный MLflow не поднимается.
"""

import csv
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from flask import Flask, jsonify, request

from src.ab.routing import assign_group

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_LOG_PATH = LOGS_DIR / "ab_requests.csv"

MODEL_NAME_FALLBACK = "credit_g_model"
DEFAULT_INITIAL_TRAFFIC_B = 0.3
DEFAULT_TRACKING_URI = "http://mlflow:5000"
GOOD_CLASS = 1  # config.yaml labels.good: 1 = good, 0 = bad

# 20 исходных признаков credit-g (порядок колонок обучающих данных).
FEATURE_COLUMNS = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
]
# Поля, которые не принимаются и не используются в /predict.
RESERVED_FIELDS = ("target", "sex")

# Колонки лога запросов: истинного target здесь НЕТ (он хранится отдельно).
REQUEST_LOG_FIELDS = [
    "timestamp",
    "request_id",
    "user_id",
    "group",
    "model_version",
    "traffic_b",
    *FEATURE_COLUMNS,
    "prediction",
    "probability_good",
]


class ABState:
    """Состояние сервиса: модели, версии, текущая доля B и путь к логу."""

    def __init__(self, model_a, model_b, version_a, version_b, traffic_b, model_name, log_path):
        self.model_a = model_a
        self.model_b = model_b
        self.version_a = str(version_a)
        self.version_b = str(version_b)
        self.traffic_b = float(traffic_b)
        self.model_name = model_name
        self.log_path = Path(log_path)
        self.lock = threading.Lock()


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_model_name() -> str:
    """Имя зарегистрированной модели из config.yaml (mlflow.registered_model_name)."""
    return load_config()["mlflow"]["registered_model_name"]


def load_initial_traffic_b() -> float:
    """Начальная доля трафика B из config.yaml (ab_testing.initial_traffic_split.B)."""
    return float(load_config()["ab_testing"]["initial_traffic_split"]["B"])


def _load_single_stage(client, get_model_info, model_name: str, stage: str):
    """Загружает одну стадию Registry; строгая проверка единственности версии."""
    versions = client.get_latest_versions(model_name, stages=[stage])
    if len(versions) == 0:
        raise RuntimeError(
            f"Стадия {stage} модели {model_name} не найдена в MLflow Registry — "
            "сервис не запустится вместо двух моделей."
        )
    if len(versions) > 1:
        raise RuntimeError(
            f"Стадия {stage} модели {model_name} неоднозначна: найдено несколько "
            f"версий {[v.version for v in versions]}."
        )
    version = versions[0].version
    uri = f"models:/{model_name}/{version}"
    flavors = get_model_info(uri).flavors
    if "sklearn" in flavors:
        import mlflow.sklearn

        return mlflow.sklearn.load_model(uri), version
    if "catboost" in flavors:
        import mlflow.catboost

        return mlflow.catboost.load_model(uri), version
    raise RuntimeError(
        f"Версия {version} стадии {stage} не имеет поддерживаемого флейвора "
        f"(sklearn/catboost): {list(flavors)}."
    )


def load_ab_models(tracking_uri: str, model_name: str):
    """Загружает Production (A) и Staging (B) из MLflow Registry.

    Возвращает (model_a, model_b, version_a, version_b). Если стадия отсутствует
    или неоднозначна — бросает понятную ошибку (сервис честно завершается).
    """
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import get_model_info

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_a, version_a = _load_single_stage(client, get_model_info, model_name, "Production")
    model_b, version_b = _load_single_stage(client, get_model_info, model_name, "Staging")
    return model_a, model_b, version_a, version_b


def append_request_log(log_path: Path, row: dict) -> None:
    """Дописывает строку в CSV-лог, создавая заголовок при первом записи.

    Заголовок пишется ровно один раз; существующий файл не повреждается
    (открывается в режиме append).
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUEST_LOG_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def validate_predict_payload(payload):
    """Проверяет вход /predict. Возвращает текст ошибки или None, если всё верно."""
    if not isinstance(payload, dict):
        return "Тело запроса должно быть JSON-объектом."
    unexpected_top = set(payload) - {"user_id", "features"}
    if unexpected_top:
        return f"Неожиданные поля верхнего уровня: {sorted(unexpected_top)}."
    missing_top = {"user_id", "features"} - set(payload)
    if missing_top:
        return f"Отсутствуют обязательные поля: {sorted(missing_top)}."

    user_id = payload["user_id"]
    if not isinstance(user_id, str) or not user_id.strip():
        return "user_id должен быть непустой строкой."

    features = payload["features"]
    if not isinstance(features, dict):
        return "features должен быть JSON-объектом с 20 признаками."
    reserved_present = [field for field in RESERVED_FIELDS if field in features]
    if reserved_present:
        return f"Поля {reserved_present} не принимаются и не используются в признаках."
    missing = [column for column in FEATURE_COLUMNS if column not in features]
    if missing:
        return f"Отсутствуют обязательные признаки: {missing}."
    extra = [key for key in features if key not in FEATURE_COLUMNS]
    if extra:
        return f"Неожиданные признаки: {extra}."
    return None


def _predict_with(model, features: dict):
    """Предсказание выбранной моделью; ошибки не подменяются другой моделью."""
    frame = pd.DataFrame([features])[FEATURE_COLUMNS]
    prediction = int(model.predict(frame)[0])
    proba = model.predict_proba(frame)[0]
    classes = [int(class_value) for class_value in model.classes_]
    probability_good = float(proba[classes.index(GOOD_CLASS)])
    return prediction, probability_good


def create_app(
    *,
    model_a=None,
    model_b=None,
    version_a=None,
    version_b=None,
    traffic_b=None,
    model_name=None,
    log_path=None,
    tracking_uri=None,
) -> Flask:
    """Фабрика Flask-приложения.

    В боевом режиме модели загружаются из MLflow Registry (Production/Staging).
    В тестах модели, версии и параметры инжектируются напрямую.
    """
    app = Flask(__name__)
    app.config["DEBUG"] = False  # Flask debug выключен

    if model_a is not None and model_b is not None:
        if version_a is None or version_b is None:
            raise ValueError("При инъекции моделей обязательны version_a и version_b.")
        state = ABState(
            model_a=model_a,
            model_b=model_b,
            version_a=version_a,
            version_b=version_b,
            traffic_b=DEFAULT_INITIAL_TRAFFIC_B if traffic_b is None else traffic_b,
            model_name=model_name or MODEL_NAME_FALLBACK,
            log_path=log_path or DEFAULT_LOG_PATH,
        )
    else:
        uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
        name = model_name or load_model_name()
        loaded_a, loaded_b, resolved_a, resolved_b = load_ab_models(uri, name)
        state = ABState(
            model_a=loaded_a,
            model_b=loaded_b,
            version_a=version_a if version_a is not None else resolved_a,
            version_b=version_b if version_b is not None else resolved_b,
            traffic_b=load_initial_traffic_b() if traffic_b is None else traffic_b,
            model_name=name,
            log_path=log_path or DEFAULT_LOG_PATH,
        )
    app.config["ab_state"] = state

    @app.get("/health")
    def health():
        with state.lock:
            traffic_b = state.traffic_b
        return jsonify(
            {
                "status": "ok",
                "model_name": state.model_name,
                "version_a": state.version_a,
                "version_b": state.version_b,
                "traffic_b": traffic_b,
            }
        )

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        error = validate_predict_payload(payload)
        if error is not None:
            return jsonify({"error": error}), 400

        user_id = payload["user_id"]
        features = payload["features"]
        with state.lock:
            traffic_b = state.traffic_b
        group = assign_group(user_id, traffic_b)
        model = state.model_a if group == "A" else state.model_b
        model_version = state.version_a if group == "A" else state.version_b

        try:
            prediction, probability_good = _predict_with(model, features)
        except Exception as exc:  # noqa: BLE001 — ошибка модели не маскируется fallback'ом
            return jsonify({"error": f"Ошибка модели {group} (v{model_version}): {exc}"}), 500

        request_id = uuid.uuid4().hex
        timestamp = datetime.now(UTC).isoformat()
        log_row = {
            "timestamp": timestamp,
            "request_id": request_id,
            "user_id": user_id,
            "group": group,
            "model_version": model_version,
            "traffic_b": traffic_b,
            **{column: features[column] for column in FEATURE_COLUMNS},
            "prediction": prediction,
            "probability_good": probability_good,
        }
        with state.lock:
            append_request_log(state.log_path, log_row)

        return jsonify(
            {
                "request_id": request_id,
                "user_id": user_id,
                "group": group,
                "model_version": model_version,
                "prediction": prediction,
                "probability_good": probability_good,
                "traffic_b": traffic_b,
            }
        )

    @app.post("/config")
    def config():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != {"traffic_b"}:
            return jsonify({"error": "Ожидается JSON-объект с единственным полем traffic_b."}), 400
        value = payload["traffic_b"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return jsonify({"error": "traffic_b должен быть числом от 0 до 1."}), 400
        value = float(value)
        if value < 0.0 or value > 1.0:
            return jsonify({"error": "traffic_b должен быть в диапазоне [0, 1]."}), 400
        with state.lock:
            state.traffic_b = value
            updated = state.traffic_b
        return jsonify({"traffic_b": updated})

    return app


def main() -> None:
    """Точка входа контейнера: загрузка моделей из MLflow и запуск сервера."""
    app = create_app()
    app.run(host="0.0.0.0", port=5050, debug=False)


if __name__ == "__main__":
    main()
