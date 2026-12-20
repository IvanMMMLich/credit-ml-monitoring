"""Симуляция A/B-трафика для ab-api (шаг 9).

Берёт ровно независимый A/B holdout после simulate_drift (72 записи) через
существующие data.split_retrain_ab и drift_sim.simulate_drift. Для каждой
записи формирует стабильный user_id и отправляет в ab-api только user_id и
20 исходных признаков credit-g (target и sex НЕ отправляются). Истинные ответы
хранятся отдельно в logs/ab_ground_truth.csv (request_id/user_id/target), а
сводка прогона — в reports/hw4/traffic_summary.json.

Модели не дублируются и не дообучаются; retrain-набор не изменяется.

Запуск (при поднятом ab-api): poetry run python -m scripts.simulate_traffic
"""

import csv
import json
import urllib.error
import urllib.request
from pathlib import Path

from src.common import data
from src.monitoring import features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw4"
GROUND_TRUTH_PATH = LOGS_DIR / "ab_ground_truth.csv"
REQUEST_LOG_PATH = LOGS_DIR / "ab_requests.csv"
SUMMARY_PATH = REPORTS_DIR / "traffic_summary.json"

API_BASE = "http://localhost:5050"
EXPECTED_AB_DRIFTED = 72


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _post_predict(payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{API_BASE}/predict",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _json_safe(value):
    """Приводит значение признака к Python-типу, сериализуемому в JSON."""
    return value.item() if hasattr(value, "item") else value


def _write_ground_truth(rows: list[dict]) -> None:
    GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GROUND_TRUTH_PATH, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["request_id", "user_id", "target"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    health = _get_json(f"{API_BASE}/health")
    traffic_b = health["traffic_b"]

    df = data.transform(data.load_credit_g())
    reference, current = data.split(df)
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(current)
    if len(ab_drifted) != EXPECTED_AB_DRIFTED:
        raise RuntimeError(
            f"Ожидалось ab_drifted={EXPECTED_AB_DRIFTED}, получено {len(ab_drifted)}."
        )

    X, _, _ = features.prepare_features(ab_drifted)
    feature_columns = list(X.columns)
    targets = [int(value) for value in ab_drifted["target"].tolist()]

    group_counts = {"A": 0, "B": 0}
    ground_truth_rows: list[dict] = []
    errors: list[str] = []
    sent = 0
    success = 0

    for index in range(len(ab_drifted)):
        user_id = f"user-{index}"
        payload = {
            "user_id": user_id,
            "features": {column: _json_safe(X.iloc[index][column]) for column in feature_columns},
        }
        sent += 1
        try:
            response = _post_predict(payload)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            errors.append(f"{user_id}: {exc}")
            continue
        success += 1
        group_counts[response["group"]] += 1
        ground_truth_rows.append(
            {
                "request_id": response["request_id"],
                "user_id": user_id,
                "target": targets[index],
            }
        )

    _write_ground_truth(ground_truth_rows)

    total = success or 1
    summary = {
        "n_sent": sent,
        "n_success": success,
        "n_errors": len(errors),
        "errors": errors[:10],
        "traffic_b": traffic_b,
        "group_counts": group_counts,
        "group_shares": {group: round(count / total, 4) for group, count in group_counts.items()},
        "model_name": health["model_name"],
        "version_a": health["version_a"],
        "version_b": health["version_b"],
        # Пути в summary — всегда относительные от корня репозитория (без абсолютных путей).
        "ground_truth_path": str(GROUND_TRUTH_PATH.relative_to(PROJECT_ROOT)),
        "request_log_path": str(REQUEST_LOG_PATH.relative_to(PROJECT_ROOT)),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"Отправлено: {sent}, успешно: {success}, ошибок: {len(errors)} | "
        f"traffic_b={traffic_b} | A={group_counts['A']} B={group_counts['B']} | "
        f"A(v{health['version_a']}) B(v{health['version_b']})"
    )
    print(f"Ground truth: {GROUND_TRUTH_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
