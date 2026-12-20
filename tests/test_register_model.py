"""Тесты регистрации модели в MLflow — без реального сервера, всё мокируется."""

from unittest import mock

import pytest

from src.registry import register_model


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "catboost_v1.cbm"
    path.write_bytes(b"fake-model-bytes")
    return path


def test_model_fingerprint_deterministic(model_file):
    first = register_model.model_fingerprint(model_file)
    second = register_model.model_fingerprint(model_file)
    assert first == second
    assert len(first) == 64


def test_model_fingerprint_differs_for_different_content(tmp_path):
    a = tmp_path / "a.cbm"
    b = tmp_path / "b.cbm"
    a.write_bytes(b"model-a")
    b.write_bytes(b"model-b")
    assert register_model.model_fingerprint(a) != register_model.model_fingerprint(b)


def test_compute_baseline_metrics_excludes_confusion_matrix():
    fake_result = {
        "accuracy": 0.77,
        "precision": 0.79,
        "recall": 0.90,
        "f1": 0.84,
        "roc_auc": 0.78,
        "confusion_matrix": [[1, 2], [3, 4]],
    }
    with (
        mock.patch.object(
            register_model.features, "prepare_features", return_value=(None, None, None)
        ),
        mock.patch.object(register_model.metrics, "evaluate", return_value=fake_result),
    ):
        result = register_model.compute_baseline_metrics(mock.MagicMock(), mock.MagicMock())
    assert set(result) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_find_version_with_fingerprint_found():
    client = mock.MagicMock()
    v1 = mock.MagicMock(version=1, run_id="run-1")
    v2 = mock.MagicMock(version=2, run_id="run-2")
    client.search_model_versions.return_value = [v1, v2]
    client.get_run.side_effect = [
        mock.MagicMock(data=mock.MagicMock(params={"model_fingerprint": "other"})),
        mock.MagicMock(data=mock.MagicMock(params={"model_fingerprint": "abc123"})),
    ]
    found = register_model.find_version_with_fingerprint(client, "credit_g_model", "abc123")
    assert found is v2


def test_find_version_with_fingerprint_not_found():
    client = mock.MagicMock()
    client.search_model_versions.return_value = []
    assert register_model.find_version_with_fingerprint(client, "credit_g_model", "abc") is None


def test_log_and_register_logs_params_metrics_and_model():
    fake_version = mock.MagicMock(version=1)
    with (
        mock.patch("mlflow.start_run"),
        mock.patch("mlflow.log_params") as m_params,
        mock.patch("mlflow.log_metrics") as m_metrics,
        mock.patch("mlflow.catboost.log_model") as m_log_model,
        mock.patch("mlflow.active_run") as m_active,
        mock.patch("mlflow.register_model") as m_register,
    ):
        m_active.return_value.info.run_id = "fake-run-id"
        m_register.return_value = fake_version

        result = register_model.log_and_register(
            mock.MagicMock(), {"f1": 0.84}, "fp", "credit_g_model", n_train=700, n_current=300
        )

    assert result is fake_version
    params = m_params.call_args[0][0]
    assert params["model_fingerprint"] == "fp"
    assert params["random_seed"] == 42
    m_metrics.assert_called_once_with({"f1": 0.84})
    m_log_model.assert_called_once()
    m_register.assert_called_once_with("runs:/fake-run-id/model", "credit_g_model")


def test_main_skips_when_production_version_exists(model_file, capsys):
    production_version = mock.MagicMock(version=3, current_stage="Production")
    with (
        mock.patch.object(register_model, "load_dotenv"),
        mock.patch.object(
            register_model, "load_registered_model_name", return_value="credit_g_model"
        ),
        mock.patch.object(register_model, "MODEL_PATH", model_file),
        mock.patch("mlflow.set_tracking_uri"),
        mock.patch("mlflow.set_experiment"),
        mock.patch.object(register_model, "MlflowClient"),
        mock.patch.object(
            register_model, "find_version_with_fingerprint", return_value=production_version
        ),
        mock.patch("mlflow.register_model") as m_register,
        mock.patch.object(register_model, "register_fresh_model") as m_fresh,
    ):
        register_model.main()

    out = capsys.readouterr().out
    assert "уже зарегистрирована" in out
    assert "версия 3" in out
    m_register.assert_not_called()
    m_fresh.assert_not_called()


def test_main_promotes_existing_version_to_production(model_file, capsys):
    staging_version = mock.MagicMock(version=2, current_stage="Staging")
    with (
        mock.patch.object(register_model, "load_dotenv"),
        mock.patch.object(
            register_model, "load_registered_model_name", return_value="credit_g_model"
        ),
        mock.patch.object(register_model, "MODEL_PATH", model_file),
        mock.patch("mlflow.set_tracking_uri"),
        mock.patch("mlflow.set_experiment"),
        mock.patch.object(register_model, "MlflowClient") as m_client_cls,
        mock.patch.object(
            register_model, "find_version_with_fingerprint", return_value=staging_version
        ),
        mock.patch("mlflow.register_model") as m_register,
        mock.patch.object(register_model, "register_fresh_model") as m_fresh,
    ):
        register_model.main()

    client = m_client_cls.return_value
    client.transition_model_version_stage.assert_called_once_with(
        name="credit_g_model", version=2, stage="Production", archive_existing_versions=True
    )
    out = capsys.readouterr().out
    assert "переведена в Production" in out
    m_register.assert_not_called()
    m_fresh.assert_not_called()


def test_main_registers_new_version_when_no_existing(model_file):
    with (
        mock.patch.object(register_model, "load_dotenv"),
        mock.patch.object(
            register_model, "load_registered_model_name", return_value="credit_g_model"
        ),
        mock.patch.object(register_model, "MODEL_PATH", model_file),
        mock.patch("mlflow.set_tracking_uri"),
        mock.patch("mlflow.set_experiment"),
        mock.patch.object(register_model, "MlflowClient"),
        mock.patch.object(register_model, "find_version_with_fingerprint", return_value=None),
        mock.patch.object(register_model, "register_fresh_model") as m_fresh,
    ):
        register_model.main()

    m_fresh.assert_called_once()
    assert m_fresh.call_args[0][1] == "credit_g_model"
