"""Тесты экспортёра F1. Сеть не используется."""

import pytest
from prometheus_client import REGISTRY, Gauge, generate_latest

from src.monitoring import exporter


def test_compute_threshold():
    assert exporter.compute_threshold(0.8444, 10) == pytest.approx(0.75996)
    assert exporter.compute_threshold(1.0, 0) == pytest.approx(1.0)
    assert exporter.compute_threshold(0.8, 20) == pytest.approx(0.64)


def test_phase_for_elapsed():
    assert exporter.phase_for_elapsed(0, 30, 60) == "clean"
    assert exporter.phase_for_elapsed(29.9, 30, 60) == "clean"
    assert exporter.phase_for_elapsed(30, 30, 60) == "drift"
    assert exporter.phase_for_elapsed(89, 30, 60) == "drift"


def test_gauge_serialization():
    gauge = Gauge("test_model_f1_score", "тестовая метрика")
    gauge.set(0.7321)
    payload = generate_latest(REGISTRY)
    assert b"test_model_f1_score" in payload
    assert b"0.7321" in payload
