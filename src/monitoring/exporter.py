"""Экспорт метрики F1 модели в Prometheus для демонстрации алерта ModelF1Low."""

import os
import time
from pathlib import Path

import yaml
from catboost import CatBoostClassifier
from prometheus_client import Gauge, start_http_server

from src.common import data, drift_sim
from src.monitoring import features, metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_v1.cbm"

TARGET_COLUMN = "target"

DEFAULT_CLEAN_SECONDS = 30.0
DEFAULT_DRIFT_SECONDS = 60.0


def compute_threshold(baseline_f1: float, drop_pct: float) -> float:
    """Порог алерта: базовый F1 со снижением на drop_pct процентов."""
    return baseline_f1 * (1 - drop_pct / 100)


def phase_for_elapsed(elapsed: float, clean_seconds: float, drift_seconds: float) -> str:
    """Фаза демонстрации по прошедшему времени цикла: clean или drift."""
    return "clean" if elapsed < clean_seconds else "drift"


def load_drop_pct() -> float:
    """Мониторинговый порог снижения F1 из config.yaml."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return float(cfg["monitoring"]["f1_drop_alert_pct"])


def compute_f1_scores() -> tuple[float, float]:
    """F1 существующей модели на чистом и drifted current."""
    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    df = data.transform(data.load_credit_g())
    _, current = data.split(df)
    clean, drifted = drift_sim.simulate_drift(current)
    scores = []
    for part in (clean, drifted):
        X, y, _ = features.prepare_features(part)
        scores.append(metrics.evaluate(model, X, y)["f1"])
    return scores[0], scores[1]


def main() -> None:
    """Экспорт F1: сначала чистый current, затем drifted current, по кругу."""
    clean_seconds = float(os.environ.get("DEMO_CLEAN_SECONDS", DEFAULT_CLEAN_SECONDS))
    drift_seconds = float(os.environ.get("DEMO_DRIFT_SECONDS", DEFAULT_DRIFT_SECONDS))
    drop_pct = load_drop_pct()

    f1_clean, f1_drift = compute_f1_scores()
    threshold = compute_threshold(f1_clean, drop_pct)

    f1_gauge = Gauge("model_f1_score", "F1 модели на текущей выборке демонстрации")
    baseline_gauge = Gauge("model_f1_baseline", "Базовый F1 на чистом current")
    threshold_gauge = Gauge("model_f1_threshold", "Порог алерта ModelF1Low")
    baseline_gauge.set(f1_clean)
    threshold_gauge.set(threshold)

    print(f"baseline F1={f1_clean:.4f}, drift F1={f1_drift:.4f}, threshold={threshold:.4f}")
    start_http_server(8000)
    print("Экспортёр доступен: http://localhost:8000/metrics")

    start = time.monotonic()
    current_phase = None
    while True:
        cycle = (time.monotonic() - start) % (clean_seconds + drift_seconds)
        phase = phase_for_elapsed(cycle, clean_seconds, drift_seconds)
        if phase != current_phase:
            current_phase = phase
            value = f1_clean if phase == "clean" else f1_drift
            f1_gauge.set(value)
            print(f"фаза {phase}: model_f1_score={value:.4f}")
        time.sleep(1)


if __name__ == "__main__":
    main()
