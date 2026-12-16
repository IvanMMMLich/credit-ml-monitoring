"""Smoke-тест каркаса проекта: структура пакетов и базовый конфиг."""

import importlib
from pathlib import Path

import yaml

SUBPACKAGES = [
    "src.common",
    "src.monitoring",
    "src.drift",
    "src.automl",
    "src.registry",
    "src.ab",
]

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def test_subpackages_importable():
    for name in SUBPACKAGES:
        assert importlib.import_module(name) is not None


def test_config_has_required_params():
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["labels"] == {"good": 1, "bad": 0}
    assert cfg["dataset"]["test_size"] == 0.3
    assert cfg["dataset"]["random_state"] == 42
    assert cfg["dataset"]["age_shift"] == 5
    assert cfg["dataset"]["target_class_balance"] == {"bad": 0.5, "good": 0.5}
    assert cfg["drift"]["psi_threshold"] == 0.2
    assert cfg["drift"]["evidently_drift_share"] == 0.15
    assert cfg["ab_testing"]["initial_traffic_split"] == {"A": 0.7, "B": 0.3}
    assert cfg["monitoring"]["f1_drop_alert_pct"] == 10
