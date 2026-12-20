"""Тесты Flask A/B-роутера с mock-моделями. Реальный MLflow не поднимается."""

import csv
from unittest import mock

import pytest

from src.ab.app import FEATURE_COLUMNS, REQUEST_LOG_FIELDS, create_app, load_ab_models


class MockModel:
    """Mock-модель с интерфейсом predict/predict_proba и записью входных кадров."""

    def __init__(self, prediction=1, probability_good=0.8):
        self.classes_ = [0, 1]
        self._prediction = prediction
        self._probability_good = probability_good
        self.received_frames = []

    def predict(self, frame):
        self.received_frames.append(frame)
        return [self._prediction] * len(frame)

    def predict_proba(self, frame):
        self.received_frames.append(frame)
        return [[1 - self._probability_good, self._probability_good]] * len(frame)


class RaisingModel:
    """Модель, падающая на predict — для проверки отсутствия fallback."""

    classes_ = [0, 1]

    def predict(self, frame):
        raise RuntimeError("model boom")

    def predict_proba(self, frame):
        raise RuntimeError("model boom")


def valid_features():
    return {
        "checking_status": "< 0",
        "duration": 12,
        "credit_history": "critical",
        "purpose": "car",
        "credit_amount": 1000,
        "savings_status": "< 100",
        "employment": "employed",
        "installment_commitment": 2,
        "personal_status": "male div/dep/mar",
        "other_parties": "none",
        "residence_since": 2,
        "property_magnitude": "real estate",
        "age": 35,
        "other_payment_plans": "none",
        "housing": "own",
        "existing_credits": 1,
        "job": "skilled",
        "num_dependents": 1,
        "own_telephone": "none",
        "foreign_worker": "yes",
    }


def valid_payload(user_id="user-1"):
    return {"user_id": user_id, "features": valid_features()}


@pytest.fixture
def model_a():
    return MockModel(prediction=1, probability_good=0.9)


@pytest.fixture
def model_b():
    return MockModel(prediction=0, probability_good=0.2)


@pytest.fixture
def app(tmp_path, model_a, model_b):
    return create_app(
        model_a=model_a,
        model_b=model_b,
        version_a="1",
        version_b="2",
        traffic_b=0.3,
        model_name="credit_g_model",
        log_path=tmp_path / "ab_requests.csv",
    )


@pytest.fixture
def client(app):
    return app.test_client()


def test_health_returns_versions_and_traffic(client):
    data = client.get("/health").get_json()
    assert data["status"] == "ok"
    assert data["model_name"] == "credit_g_model"
    assert data["version_a"] == "1"
    assert data["version_b"] == "2"
    assert data["traffic_b"] == 0.3


def test_predict_returns_all_fields(client):
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    data = response.get_json()
    for field in (
        "request_id",
        "user_id",
        "group",
        "model_version",
        "prediction",
        "probability_good",
        "traffic_b",
    ):
        assert field in data
    assert data["group"] in ("A", "B")
    assert data["user_id"] == "user-1"


def test_missing_feature_returns_400(client):
    payload = valid_payload()
    del payload["features"]["age"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "age" in response.get_json()["error"]


def test_extra_feature_returns_400(client):
    payload = valid_payload()
    payload["features"]["extra_field"] = 1
    response = client.post("/predict", json=payload)
    assert response.status_code == 400


def test_target_and_sex_are_rejected(client):
    for reserved in ("target", "sex"):
        payload = valid_payload()
        payload["features"][reserved] = 1
        response = client.post("/predict", json=payload)
        assert response.status_code == 400


def test_model_receives_only_feature_columns(client, model_a, model_b):
    client.post("/predict", json=valid_payload())
    used_model = model_a if model_a.received_frames else model_b
    assert used_model.received_frames  # модель действительно вызывалась
    for frame in used_model.received_frames:
        assert list(frame.columns) == FEATURE_COLUMNS
        assert "target" not in frame.columns
        assert "sex" not in frame.columns


def test_target_not_in_request_log(client, app):
    client.post("/predict", json=valid_payload())
    log_path = app.config["ab_state"].log_path
    with open(log_path, encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == REQUEST_LOG_FIELDS
    assert "target" not in header


def test_invalid_traffic_b_rejected(client):
    for bad in (-0.1, 1.1, "0.5", None, True, [0.5], {"value": 0.5}):
        response = client.post("/config", json={"traffic_b": bad})
        assert response.status_code == 400


def test_config_updates_traffic_b_without_restart(client):
    response = client.post("/config", json={"traffic_b": 0.5})
    assert response.status_code == 200
    assert response.get_json()["traffic_b"] == 0.5
    assert client.get("/health").get_json()["traffic_b"] == 0.5


def test_model_error_is_not_substituted_by_other_model(tmp_path):
    model_b = MockModel()
    app = create_app(
        model_a=RaisingModel(),
        model_b=model_b,
        version_a="1",
        version_b="2",
        traffic_b=0.0,  # весь трафик в группу A, которая падает
        model_name="credit_g_model",
        log_path=tmp_path / "ab.csv",
    )
    response = app.test_client().post("/predict", json=valid_payload())
    assert response.status_code == 500
    assert model_b.received_frames == []  # модель B не использовалась (нет fallback)


def test_ground_truth_stored_separately(tmp_path, monkeypatch):
    # Истинные ответы (с target) пишутся скриптом в отдельный файл, а не в лог запросов.
    import scripts.simulate_traffic as simulate_traffic

    ground_truth_path = tmp_path / "ab_ground_truth.csv"
    monkeypatch.setattr(simulate_traffic, "GROUND_TRUTH_PATH", ground_truth_path)
    rows = [
        {"request_id": "abc123", "user_id": "user-0", "target": 1},
        {"request_id": "def456", "user_id": "user-1", "target": 0},
    ]
    simulate_traffic._write_ground_truth(rows)
    with open(ground_truth_path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        data_rows = list(reader)
    assert header == ["request_id", "user_id", "target"]
    assert len(data_rows) == 2
    assert ground_truth_path.name != "ab_requests.csv"


def test_load_ab_models_does_not_change_stages():
    fake_client = mock.MagicMock()

    def fake_get_latest(name, stages):
        version = mock.MagicMock()
        version.version = "1" if stages[0] == "Production" else "2"
        return [version]

    fake_client.get_latest_versions.side_effect = fake_get_latest
    fake_info = mock.MagicMock()
    fake_info.flavors = {"sklearn": {}}

    with (
        mock.patch("mlflow.set_tracking_uri"),
        mock.patch("mlflow.MlflowClient", return_value=fake_client),
        mock.patch("mlflow.models.get_model_info", return_value=fake_info),
        mock.patch("mlflow.sklearn.load_model", return_value=mock.MagicMock()),
    ):
        load_ab_models("http://fake:5000", "credit_g_model")

    fake_client.transition_model_version_stage.assert_not_called()
