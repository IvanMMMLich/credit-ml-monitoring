"""Тест: пути в traffic_summary.json относительные от корня репозитория.

Абсолютные пути в summary запрещены: отчёт должен воспроизводиться на любой
машине, а пути — быть относительными от корня репозитория.
"""

import json
from pathlib import Path

SUMMARY_PATH = Path(__file__).resolve().parents[1] / "reports" / "hw4" / "traffic_summary.json"

EXPECTED_PATHS = {
    "ground_truth_path": "logs/ab_ground_truth.csv",
    "request_log_path": "logs/ab_requests.csv",
}


def test_traffic_summary_has_no_absolute_paths():
    # Артефакт: пути в summary должны быть относительными от корня репозитория.
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for key, expected in EXPECTED_PATHS.items():
        value = summary[key]
        assert not Path(value).is_absolute(), f"{key} не должен быть абсолютным: {value}"
        assert value == expected, f"{key} должен быть {expected}, получено {value}"


def test_simulate_traffic_paths_are_under_project_root():
    # Код summary строит пути как relative_to(PROJECT_ROOT); константы должны лежать
    # под корнем репозитория и давать ожидаемые относительные пути.
    from scripts import simulate_traffic

    root = simulate_traffic.PROJECT_ROOT
    for path in (simulate_traffic.GROUND_TRUTH_PATH, simulate_traffic.REQUEST_LOG_PATH):
        assert path.is_relative_to(root), f"{path} не под корнем репозитория"
    assert str(simulate_traffic.GROUND_TRUTH_PATH.relative_to(root)) == "logs/ab_ground_truth.csv"
    assert str(simulate_traffic.REQUEST_LOG_PATH.relative_to(root)) == "logs/ab_requests.csv"
