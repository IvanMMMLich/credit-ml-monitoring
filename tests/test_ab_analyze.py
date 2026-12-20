"""Тесты src.ab.analyze: валидация, метрики, статистика, стоимость, решение.

Сеть и MLflow не используются: анализ не должен импортировать mlflow и не
должен вызывать переходы стадий Registry.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ab import analyze
from src.ab.routing import assign_group


def _uid(group: str, traffic_b: float = 0.5) -> str:
    """user_id, детерминированно попадающий в заданную группу при traffic_b."""
    for index in range(100_000):
        candidate = f"user-{index}"
        if assign_group(candidate, traffic_b) == group:
            return candidate
    raise AssertionError(f"Не найден user_id для группы {group}")


def _req_row(
    request_id: str,
    group: str,
    *,
    traffic_b: float = 0.5,
    prediction: int = 1,
    probability_good: float = 0.8,
    model_version: str | None = None,
) -> dict:
    return {
        "request_id": request_id,
        "user_id": _uid(group, traffic_b),
        "group": group,
        "model_version": model_version
        if model_version is not None
        else ("1" if group == "A" else "2"),
        "traffic_b": traffic_b,
        "prediction": prediction,
        "probability_good": probability_good,
    }


def _gt_row(request_id: str, target: int) -> dict:
    return {"request_id": request_id, "user_id": "unused", "target": target}


# ---------------------------------------------------------------------------
# Валидация и объединение
# ---------------------------------------------------------------------------


def test_only_traffic_b_half_is_analyzed():
    # В логе есть фаза 0.3 — она должна быть отброшена; остаётся ровно 72 строки 0.5.
    rows = [_req_row(f"r{index}", "A" if index % 2 == 0 else "B") for index in range(72)]
    rows += [_req_row(f"old{index}", "A", traffic_b=0.3) for index in range(3)]
    requests = pd.DataFrame(rows)
    ground_truth = pd.DataFrame([_gt_row(f"r{index}", 1) for index in range(72)])

    merged = analyze.validate_and_merge(requests, ground_truth)

    assert len(merged) == 72
    assert (merged["traffic_b"] == 0.5).all()


def test_merge_is_by_request_id_not_position():
    # Ground truth перемешан относительно лога — target должен соединиться по request_id.
    requests = pd.DataFrame([_req_row("r1", "A"), _req_row("r2", "B", prediction=0)])
    ground_truth = pd.DataFrame([_gt_row("r2", 0), _gt_row("r1", 1)])

    merged = analyze.validate_and_merge(requests, ground_truth, expected_n=2)
    by_id = merged.set_index("request_id")

    assert by_id.loc["r1", "target"] == 1
    assert by_id.loc["r2", "target"] == 0


def test_duplicate_request_ids_rejected():
    requests = pd.DataFrame([_req_row("r1", "A"), _req_row("r1", "A", prediction=0)])
    ground_truth = pd.DataFrame([_gt_row("r1", 1)])

    with pytest.raises(ValueError, match="request_id"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=2)


def test_missing_ground_truth_rejected():
    requests = pd.DataFrame([_req_row("r1", "A"), _req_row("r2", "A")])
    ground_truth = pd.DataFrame([_gt_row("r1", 1)])

    with pytest.raises(ValueError, match="ground truth"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=2)


def test_missing_target_rejected():
    requests = pd.DataFrame([_req_row("r1", "A")])
    ground_truth = pd.DataFrame([{"request_id": "r1", "user_id": "u", "target": None}])

    with pytest.raises(ValueError, match="Пропущенн"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=1)


def test_missing_prediction_rejected():
    requests = pd.DataFrame([_req_row("r1", "A")])
    requests.loc[0, "prediction"] = np.nan
    ground_truth = pd.DataFrame([_gt_row("r1", 1)])

    with pytest.raises(ValueError, match="Пропущенн"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=1)


def test_wrong_count_rejected():
    requests = pd.DataFrame([_req_row("r1", "A")])
    ground_truth = pd.DataFrame([_gt_row("r1", 1)])

    with pytest.raises(ValueError, match="Ожидалось"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=72)


def test_group_must_match_hash_routing():
    # user_id маршрутизируется в A, но в логе стоит группа B — это отклоняется
    # (проверка, что target не использовался для маршрутизации).
    row = _req_row("r1", "A")
    row["group"] = "B"
    row["model_version"] = "2"
    requests = pd.DataFrame([row])
    ground_truth = pd.DataFrame([_gt_row("r1", 1)])

    with pytest.raises(ValueError, match="маршрутизац"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=1)


def test_expected_version_per_group():
    # Группа A обязана иметь версию v1; v2 в группе A — ошибка.
    requests = pd.DataFrame([_req_row("r1", "A", model_version="2")])
    ground_truth = pd.DataFrame([_gt_row("r1", 1)])

    with pytest.raises(ValueError, match="ерси"):
        analyze.validate_and_merge(requests, ground_truth, expected_n=1)


# ---------------------------------------------------------------------------
# ML-метрики и confusion
# ---------------------------------------------------------------------------


def test_group_metrics_confusion_and_scores():
    df = pd.DataFrame(
        [
            {"group": "A", "target": 1, "prediction": 1, "probability_good": 0.9},  # TP
            {"group": "A", "target": 1, "prediction": 0, "probability_good": 0.4},  # FN
            {"group": "A", "target": 0, "prediction": 1, "probability_good": 0.8},  # FP
            {"group": "A", "target": 0, "prediction": 1, "probability_good": 0.2},  # FP
        ]
    )
    result = analyze.group_metrics(df, "A")

    assert result["n"] == 4
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 2, 1, 0)
    assert result["accuracy"] == 0.25
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 0.5
    assert result["f1"] == pytest.approx(0.4)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["correct_share"] == 0.25
    assert result["wrong_share"] == 0.75


# ---------------------------------------------------------------------------
# Бизнес-метрики: стоимость FP=5, FN=1
# ---------------------------------------------------------------------------


def test_business_cost_fp5_fn1():
    df = pd.DataFrame(
        [
            {"group": "A", "target": 0, "prediction": 1},  # FP -> 5
            {"group": "A", "target": 1, "prediction": 0},  # FN -> 1
            {"group": "A", "target": 1, "prediction": 1},  # TP -> 0
            {"group": "A", "target": 0, "prediction": 0},  # TN -> 0
        ]
    )
    result = analyze.business_metrics(df, "A")

    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["total_cost"] == 6
    assert result["cost_per_request"] == pytest.approx(1.5)
    assert result["conversion_rate"] == 0.5


def test_business_cost_uses_fp5_fn1_constants():
    df = pd.DataFrame(
        [
            {"group": "A", "target": 0, "prediction": 1},  # FP
            {"group": "A", "target": 0, "prediction": 1},  # FP
            {"group": "A", "target": 1, "prediction": 0},  # FN
        ]
    )
    result = analyze.business_metrics(df, "A")
    assert result["total_cost"] == 5 * 2 + 1 * 1


# ---------------------------------------------------------------------------
# Статистика: выбор теста по ожидаемым частотам
# ---------------------------------------------------------------------------


def _correctness_df(rows_a: int, wrong_a: int, rows_b: int, wrong_b: int) -> pd.DataFrame:
    rows = (
        [{"group": "A", "prediction": 1, "target": 1}] * rows_a
        + [{"group": "A", "prediction": 0, "target": 1}] * wrong_a
        + [{"group": "B", "prediction": 1, "target": 1}] * rows_b
        + [{"group": "B", "prediction": 0, "target": 1}] * wrong_b
    )
    return pd.DataFrame(rows)


def test_fisher_chosen_for_small_expected_frequencies():
    # Минимальная ожидаемая частота 12*5/24 = 2.5 < 5 -> точный тест Фишера.
    result = analyze.primary_test(_correctness_df(10, 2, 9, 3))
    assert result["test"] == "fisher_exact"
    assert "< 5" in result["reason"]
    assert 0.0 <= result["p_value"] <= 1.0


def test_chi2_chosen_when_expected_frequencies_ok():
    # Минимальная ожидаемая частота 36*14/72 = 7 >= 5 -> chi2 без поправки.
    result = analyze.primary_test(_correctness_df(30, 6, 28, 8))
    assert result["test"] == "chi2_contingency"
    assert ">= 5" in result["reason"]


def test_welch_test_on_probability_good():
    df = pd.DataFrame(
        {
            "group": ["A"] * 30 + ["B"] * 30,
            "probability_good": [0.8 + 0.001 * i for i in range(30)]
            + [0.6 + 0.001 * i for i in range(30)],
        }
    )
    result = analyze.welch_test(df)
    assert result["test"] == "welch_t_test"
    assert result["p_value"] < 0.05
    assert "не влияет" in result["note"]


# ---------------------------------------------------------------------------
# Правило решения
# ---------------------------------------------------------------------------


def _ml(acc: float, f1: float) -> dict:
    return {"accuracy": acc, "f1": f1}


def _biz(cost: int) -> dict:
    return {"total_cost": cost}


def test_promote_b_requires_all_conditions():
    decision = analyze.decide(_ml(0.7, 0.7), _ml(0.8, 0.75), _biz(20), _biz(15), {"p_value": 0.01})
    assert decision["recommendation"] == "promote_B"
    assert all(decision["conditions"].values())


def test_not_significant_blocks_promote():
    # B лучше по всем метрикам, но p-value >= 0.05 -> promote_B запрещён.
    decision = analyze.decide(_ml(0.7, 0.7), _ml(0.9, 0.9), _biz(20), _biz(5), {"p_value": 0.2})
    assert decision["recommendation"] == "keep_A"
    assert not decision["significant"]
    assert "данных недостаточно" in decision["conclusion"]


def test_failed_single_condition_blocks_promote():
    # Значимо, но cost_B > cost_A -> keep_A.
    decision = analyze.decide(_ml(0.7, 0.7), _ml(0.8, 0.75), _biz(10), _biz(15), {"p_value": 0.01})
    assert decision["recommendation"] == "keep_A"
    assert decision["conditions"]["cost_B <= cost_A"] is False


def test_ttest_does_not_affect_decision():
    # Разные результаты Welch t-test не меняют решение при одинаковом основном тесте.
    args = (_ml(0.7, 0.7), _ml(0.8, 0.75), _biz(20), _biz(15), {"p_value": 0.01})
    first = analyze.decide(*args, welch={"p_value": 0.0001})
    second = analyze.decide(*args, welch={"p_value": 0.99})
    assert first["recommendation"] == second["recommendation"] == "promote_B"


def test_savings_is_cost_a_minus_cost_b():
    decision = analyze.decide(_ml(0.7, 0.7), _ml(0.8, 0.75), _biz(20), _biz(15), {"p_value": 0.01})
    assert decision["savings_b_vs_a"] == 5


# ---------------------------------------------------------------------------
# Анализ не трогает MLflow
# ---------------------------------------------------------------------------


def test_analyze_does_not_import_mlflow():
    source = Path(analyze.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])
    assert "mlflow" not in imported_modules
