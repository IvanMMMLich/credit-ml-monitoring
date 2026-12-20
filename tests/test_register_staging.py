"""Тесты регистрации кандидата в Staging — без реального сервера, всё мокируется."""

from unittest import mock

import pytest

from src.registry import register_staging


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "automl_b.pkl"
    path.write_bytes(b"fake-pipeline-bytes")
    return path


@pytest.fixture
def summary(model_file):
    return {
        "model_path": str(model_file),
        "train_fingerprint": "train-fp-abc",
        "holdout_f1": 0.82,
        "n_train": 808,
    }


def _patch_common(existing=None, log_return=None, log_side_effect=None):
    """Общие моки для register_candidate: конфиг, клиент, поиск версии, логирование."""
    client = mock.MagicMock()
    return (
        mock.patch.object(
            register_staging, "load_registered_model_name", return_value="credit_g_model"
        ),
        mock.patch.object(register_staging, "load_min_f1_staging", return_value=0.76),
        mock.patch("mlflow.set_tracking_uri"),
        mock.patch.object(register_staging, "MlflowClient", return_value=client),
        mock.patch.object(
            register_staging,
            "find_version_with_fingerprint",
            return_value=existing,
        ),
        mock.patch.object(
            register_staging,
            "log_and_register",
            return_value=log_return,
            side_effect=log_side_effect,
        ),
        client,
    )


def test_candidate_fingerprint_deterministic(model_file):
    first = register_staging.candidate_fingerprint(model_file, "tfp")
    second = register_staging.candidate_fingerprint(model_file, "tfp")
    assert first == second
    assert len(first) == 64


def test_candidate_fingerprint_depends_on_train(model_file):
    a = register_staging.candidate_fingerprint(model_file, "train-a")
    b = register_staging.candidate_fingerprint(model_file, "train-b")
    assert a != b


def test_register_candidate_skips_when_fingerprint_exists(summary):
    existing = mock.MagicMock(version=2, current_stage="Staging")
    patches = _patch_common(existing=existing)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5] as m_log:
        result = register_staging.register_candidate(summary)
    assert result["status"] == "skipped"
    assert result["version"] == 2
    m_log.assert_not_called()


def test_register_candidate_promotes_to_staging_when_f1_passes(summary):
    fake_version = mock.MagicMock(version=2, current_stage=None)
    patches = _patch_common(existing=None, log_return=fake_version)
    client = patches[6]
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        result = register_staging.register_candidate(summary)
    assert result["status"] == "registered"
    assert result["stage"] == "Staging"
    client.transition_model_version_stage.assert_called_once_with(
        name="credit_g_model", version=2, stage="Staging", archive_existing_versions=False
    )


def test_register_candidate_does_not_promote_when_f1_below_threshold(summary):
    summary["holdout_f1"] = 0.50  # ниже порога 0.76
    fake_version = mock.MagicMock(version=2, current_stage=None)
    patches = _patch_common(existing=None, log_return=fake_version)
    client = patches[6]
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        result = register_staging.register_candidate(summary)
    assert result["status"] == "registered"
    assert result["stage"] is None
    assert "НЕ переведена" in result["message"]
    client.transition_model_version_stage.assert_not_called()


def test_register_candidate_does_not_archive_production(summary):
    """Перевод в Staging не архивирует существующие версии (Production v1 цел)."""
    fake_version = mock.MagicMock(version=2, current_stage=None)
    patches = _patch_common(existing=None, log_return=fake_version)
    client = patches[6]
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        register_staging.register_candidate(summary)
    _, kwargs = client.transition_model_version_stage.call_args
    assert kwargs["archive_existing_versions"] is False


def test_register_candidate_propagates_error(summary):
    """Ошибка регистрации не маскируется ложным успехом."""
    patches = _patch_common(existing=None, log_side_effect=RuntimeError("mlflow down"))
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4],
        patches[5],
        pytest.raises(RuntimeError, match="mlflow down"),
    ):
        register_staging.register_candidate(summary)


def test_log_and_register_propagates_mlflow_error(model_file):
    """log_and_register пробрасывает ошибку mlflow.register_model."""
    with (
        mock.patch("joblib.load"),
        mock.patch("mlflow.start_run"),
        mock.patch("mlflow.log_params"),
        mock.patch("mlflow.log_metrics"),
        mock.patch("mlflow.sklearn.log_model"),
        mock.patch("mlflow.active_run") as m_active,
        mock.patch("mlflow.register_model", side_effect=RuntimeError("register failed")),
    ):
        m_active.return_value.info.run_id = "fake-run"
        with pytest.raises(RuntimeError, match="register failed"):
            register_staging.log_and_register(
                model_file, 0.8, "fp", "tfp", "credit_g_model", 808, 0.76
            )


def test_log_and_register_logs_sklearn_flavor_and_params(model_file):
    fake_version = mock.MagicMock(version=2)
    with (
        mock.patch("joblib.load") as m_load,
        mock.patch("mlflow.start_run"),
        mock.patch("mlflow.log_params") as m_params,
        mock.patch("mlflow.log_metrics") as m_metrics,
        mock.patch("mlflow.sklearn.log_model") as m_log_model,
        mock.patch("mlflow.active_run") as m_active,
        mock.patch("mlflow.register_model") as m_register,
    ):
        m_active.return_value.info.run_id = "fake-run"
        m_register.return_value = fake_version
        result = register_staging.log_and_register(
            model_file, 0.8, "fp", "tfp", "credit_g_model", 808, 0.76
        )
    assert result is fake_version
    m_load.assert_called_once_with(model_file)
    params = m_params.call_args[0][0]
    assert params["candidate_fingerprint"] == "fp"
    assert params["model_type"] == "PyCaretPipeline"
    m_metrics.assert_called_once_with({"f1": 0.8, "min_f1_staging": 0.76})
    m_log_model.assert_called_once()  # mlflow.sklearn.log_model — флейвор для Flask
    m_register.assert_called_once_with("runs:/fake-run/model", "credit_g_model")
