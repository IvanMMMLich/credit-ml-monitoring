"""Статистический и бизнес-анализ A/B-теста (шаг 10).

Читает logs/ab_requests.csv и logs/ab_ground_truth.csv, анализирует ТОЛЬКО
фазу traffic_b=0.50, объединяет логи по request_id и считает:

- ML-метрики по группам (через существующую src.monitoring.metrics.compute_metrics);
- основной статистический тест правильности ответов A и B: chi2_contingency
  (correction=False), если все ожидаемые частоты >= 5, иначе точный тест Фишера;
- вспомогательный Welch t-test по probability_good (решение НЕ управляет);
- бизнес-метрики: conversion rate, FP/FN, стоимость ошибок (FP=5, FN=1
  условных единиц), экономию B относительно A.

Правило решения зафиксировано до просмотра результата: recommendation=
"promote_B" только если одновременно accuracy_B > accuracy_A,
primary_p_value < 0.05, F1_B >= F1_A и cost_B <= cost_A; иначе "keep_A".
Если различие статистически незначимо — «данных недостаточно для подтверждения
преимущества», а не «модели одинаковы».

Анализ НЕ импортирует mlflow и не меняет стадии моделей: v1 остаётся
Production, v2 — Staging. Перевод в Production выполняется только после
отдельного подтверждения результата пользователем.

Запуск: poetry run python -m src.ab.analyze
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.ab.routing import assign_group
from src.monitoring import metrics as ml_metrics
from src.monitoring import plots

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUEST_LOG_PATH = PROJECT_ROOT / "logs" / "ab_requests.csv"
GROUND_TRUTH_PATH = PROJECT_ROOT / "logs" / "ab_ground_truth.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "hw4"

GROUPS = ("A", "B")
ANALYSIS_TRAFFIC_B = 0.5
EXPECTED_N = 72
EXPECTED_VERSIONS = {"A": "1", "B": "2"}
ALPHA = 0.05
FP_COST = 5  # условных единиц: bad -> good (одобрена проблемная заявка)
FN_COST = 1  # условных единиц: good -> bad (отказано платёжеспособному)
MIN_EXPECTED_FREQUENCY = 5

LIMITATIONS = [
    "Всего 72 наблюдения (по 36 на группу) — маленькая выборка, низкая статистическая мощность.",
    "Дрейф синтетический (simulate_drift), а не реальный продукционный дрейф.",
    "Учебная симуляция на A/B holdout, а не реальный трафик.",
    "Стоимость ошибок — условные единицы потерь (FP=5, FN=1), а не фактическая выручка.",
    "Вывод «данных недостаточно» при незначимости не означает, что модели одинаковы.",
]


class ABAnalysisError(ValueError):
    """Нарушение целостности данных A/B-анализа (анализ не подгоняет логи)."""


def validate_and_merge(
    requests: pd.DataFrame,
    ground_truth: pd.DataFrame,
    *,
    traffic_b: float = ANALYSIS_TRAFFIC_B,
    expected_n: int = EXPECTED_N,
    expected_versions: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Фильтрует фазу traffic_b, проверяет целостность и объединяет по request_id.

    Проверки: уникальность request_id; ровно expected_n запросов в фазе и
    столько же ground truth; отсутствие пропусков в group/prediction/
    probability_good/target; соответствие группы маршрутизации SHA256(user_id)
    (значит, target не участвовал в маршрутизации); по одной ожидаемой версии
    на группу (A=v1, B=v2). При любом несоответствии — ошибка, без исправлений.
    """
    versions = expected_versions if expected_versions is not None else EXPECTED_VERSIONS

    phase = requests[np.isclose(requests["traffic_b"].astype(float), traffic_b)].copy()
    if phase.empty:
        raise ABAnalysisError(f"В логе запросов нет записей с traffic_b={traffic_b}.")

    duplicated = phase["request_id"][phase["request_id"].duplicated(keep=False)].unique()
    if len(duplicated) > 0:
        raise ABAnalysisError(f"Дубликаты request_id в логе запросов: {sorted(duplicated)[:5]}.")

    if len(phase) != expected_n:
        raise ABAnalysisError(
            f"Ожидалось {expected_n} запросов в фазе traffic_b={traffic_b}, найдено {len(phase)}."
        )

    if ground_truth["request_id"].duplicated().any():
        raise ABAnalysisError("Дубликаты request_id в ground truth.")
    if len(ground_truth) != expected_n:
        raise ABAnalysisError(
            f"Ожидалось {expected_n} записей ground truth, найдено {len(ground_truth)}."
        )

    merged = phase.merge(
        ground_truth[["request_id", "target"]], on="request_id", how="left", indicator=True
    )
    unmatched = merged[merged["_merge"] != "both"]
    if len(unmatched) > 0:
        raise ABAnalysisError(
            f"Для {len(unmatched)} запросов нет соответствующего ground truth "
            f"(пример request_id: {unmatched['request_id'].head(3).tolist()})."
        )
    merged = merged.drop(columns="_merge")

    required = ["group", "prediction", "probability_good", "target"]
    incomplete = merged[merged[required].isna().any(axis=1)]
    if len(incomplete) > 0:
        raise ABAnalysisError(
            f"Пропущенные значения в {required}: {len(incomplete)} строк "
            f"(пример request_id: {incomplete['request_id'].head(3).tolist()})."
        )

    # Маршрутизация детерминирована по SHA256(user_id); target в ней не участвует.
    expected_group = merged["user_id"].map(lambda uid: assign_group(uid, traffic_b))
    bad_routing = merged[expected_group != merged["group"]]
    if len(bad_routing) > 0:
        raise ABAnalysisError(
            f"Группа в логе не совпадает с маршрутизацией SHA256(user_id) при "
            f"traffic_b={traffic_b}: {len(bad_routing)} строк — возможно, target "
            "использовался для маршрутизации."
        )

    merged["model_version"] = merged["model_version"].astype(str)
    for group, version in versions.items():
        group_versions = sorted(merged.loc[merged["group"] == group, "model_version"].unique())
        if group_versions != [version]:
            raise ABAnalysisError(
                f"Группа {group}: ожидалась одна версия {version}, найдено {group_versions}."
            )

    return merged


def group_metrics(df: pd.DataFrame, group: str) -> dict:
    """ML-метрики одной группы: n, accuracy, precision, recall, F1, ROC-AUC, TP/FP/FN/TN."""
    part = df[df["group"] == group]
    y_true = part["target"].astype(int).to_numpy()
    y_pred = part["prediction"].astype(int).to_numpy()
    y_prob = part["probability_good"].astype(float).to_numpy()

    result = ml_metrics.compute_metrics(y_true, y_pred, y_prob)
    # Стандартная confusion_matrix [[TN, FP], [FN, TP]].
    tn, fp, fn, tp = (int(value) for value in np.asarray(result["confusion_matrix"]).ravel())
    n = len(part)
    return {
        "group": group,
        "n": n,
        "accuracy": float(result["accuracy"]),
        "precision": float(result["precision"]),
        "recall": float(result["recall"]),
        "f1": float(result["f1"]),
        "roc_auc": float(result["roc_auc"]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "correct_share": (tp + tn) / n,
        "wrong_share": (fp + fn) / n,
    }


def _contingency_values(df: pd.DataFrame) -> list[list[int]]:
    """Таблица 2x2 «группа × верно/неверно»: строки — A/B, столбцы — верно/неверно."""
    correct = (df["prediction"].astype(int) == df["target"].astype(int)).astype(int)
    return [
        [
            int(correct[df["group"] == group].sum()),
            int((correct[df["group"] == group] == 0).sum()),
        ]
        for group in GROUPS
    ]


def primary_test(df: pd.DataFrame) -> dict:
    """Основной тест: таблица группа × верно/неверно, chi2 или Fisher по ожидаемым частотам."""
    table = np.array(_contingency_values(df))

    chi2, p_value, dof, expected = stats.chi2_contingency(table, correction=False)
    min_expected = float(expected.min())
    if min_expected >= MIN_EXPECTED_FREQUENCY:
        return {
            "test": "chi2_contingency",
            "statistic": float(chi2),
            "p_value": float(p_value),
            "dof": int(dof),
            "expected_frequencies": expected.tolist(),
            "reason": f"все ожидаемые частоты >= {MIN_EXPECTED_FREQUENCY} (мин {min_expected:.2f})",
        }
    odds_ratio, p_fisher = stats.fisher_exact(table)
    return {
        "test": "fisher_exact",
        "statistic": float(odds_ratio),
        "p_value": float(p_fisher),
        "expected_frequencies": expected.tolist(),
        "reason": f"минимальная ожидаемая частота {min_expected:.2f} < {MIN_EXPECTED_FREQUENCY}",
    }


def welch_test(df: pd.DataFrame) -> dict:
    """Вспомогательный Welch t-test по probability_good (equal_var=False).

    Это проверка распределения вероятностей, а не тест превосходства по
    accuracy; на решение о продвижении не влияет.
    """
    prob_a = df.loc[df["group"] == "A", "probability_good"].astype(float)
    prob_b = df.loc[df["group"] == "B", "probability_good"].astype(float)
    statistic, p_value = stats.ttest_ind(prob_a, prob_b, equal_var=False)
    return {
        "test": "welch_t_test",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "mean_a": float(prob_a.mean()),
        "mean_b": float(prob_b.mean()),
        "note": (
            "Вспомогательная проверка распределения probability_good, а не тест "
            "превосходства по accuracy; на решение не влияет."
        ),
    }


def business_metrics(
    df: pd.DataFrame, group: str, *, fp_cost: int = FP_COST, fn_cost: int = FN_COST
) -> dict:
    """Бизнес-метрики группы: conversion rate, FP/FN, стоимость ошибок (условные единицы)."""
    part = df[df["group"] == group]
    prediction = part["prediction"].astype(int)
    target = part["target"].astype(int)
    n = len(part)
    fp = int(((prediction == 1) & (target == 0)).sum())
    fn = int(((prediction == 0) & (target == 1)).sum())
    cost = fp_cost * fp + fn_cost * fn
    return {
        "group": group,
        "n": n,
        "conversion_rate": float((prediction == 1).mean()),
        "fp": fp,
        "fn": fn,
        "total_cost": cost,
        "cost_per_request": cost / n,
    }


def decide(
    metrics_a: dict,
    metrics_b: dict,
    business_a: dict,
    business_b: dict,
    primary: dict,
    *,
    welch: dict | None = None,  # вспомогательный тест: намеренно НЕ используется в решении
    alpha: float = ALPHA,
) -> dict:
    """Правило решения (зафиксировано до просмотра результата).

    promote_B только если одновременно: accuracy_B > accuracy_A,
    primary_p_value < alpha, F1_B >= F1_A, cost_B <= cost_A. Иначе keep_A.
    """
    p_value = float(primary["p_value"])
    significant = p_value < alpha
    conditions = {
        "accuracy_B > accuracy_A": bool(metrics_b["accuracy"] > metrics_a["accuracy"]),
        f"primary_p_value < {alpha}": bool(significant),
        "F1_B >= F1_A": bool(metrics_b["f1"] >= metrics_a["f1"]),
        "cost_B <= cost_A": bool(business_b["total_cost"] <= business_a["total_cost"]),
    }
    recommendation = "promote_B" if all(conditions.values()) else "keep_A"
    savings = business_a["total_cost"] - business_b["total_cost"]

    if not significant:
        conclusion = (
            f"Основной тест: p-value = {p_value:.4f} >= {alpha} — данных недостаточно "
            "для подтверждения преимущества модели B над моделью A. Различие в доле "
            "правильных ответов статистически незначимо; это НЕ означает, что модели "
            "одинаковы."
        )
    elif recommendation == "promote_B":
        conclusion = (
            "Модель B показывает статистически значимое преимущество: выполнены все "
            "условия продвижения (accuracy, F1, стоимость ошибок и основной тест)."
        )
    else:
        failed = [name for name, ok in conditions.items() if not ok]
        conclusion = (
            "Различие статистически значимо, но не все условия продвижения выполнены: "
            f"{failed}. Модель A остаётся в Production."
        )

    return {
        "recommendation": recommendation,
        "rule": (
            "promote_B только если одновременно accuracy_B > accuracy_A, "
            "primary_p_value < alpha, F1_B >= F1_A, cost_B <= cost_A; иначе keep_A"
        ),
        "alpha": alpha,
        "conditions": conditions,
        "primary_p_value": p_value,
        "significant": significant,
        "conclusion": conclusion,
        "savings_b_vs_a": savings,
        "promotion_requires_separate_confirmation": True,
    }


# ---------------------------------------------------------------------------
# Отчёты и график
# ---------------------------------------------------------------------------


def _style_ax(ax, grid_axis: str | None = "y") -> None:
    ax.set_facecolor("white")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=plots.COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=plots.COLOR_TEXT, labelsize=11)


def plot_comparison(metrics: dict, business: dict, path: Path) -> None:
    """Светлый академический график: метрики A/B и стоимость ошибок (без перегрузки)."""
    import matplotlib.pyplot as plt

    metric_keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
    metric_labels = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC")
    x = np.arange(len(metric_keys))
    width = 0.38

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

    ax = axes[0]
    bars_a = ax.bar(
        x - width / 2,
        [metrics["A"][key] for key in metric_keys],
        width,
        label=f"A · v1 · Production (n={metrics['A']['n']})",
        color=plots.COLOR_PRIMARY,
    )
    bars_b = ax.bar(
        x + width / 2,
        [metrics["B"][key] for key in metric_keys],
        width,
        label=f"B · v2 · Staging (n={metrics['B']['n']})",
        color=plots.COLOR_DRIFT,
    )
    for bars in (bars_a, bars_b):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10.5,
                color=plots.COLOR_TITLE,
            )
    ax.set_xticks(x, metric_labels, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_title("Качество классификации", fontsize=14, color=plots.COLOR_TITLE, fontweight="bold")
    _style_ax(ax)
    ax.legend(fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))

    ax = axes[1]
    costs = [business["A"]["total_cost"], business["B"]["total_cost"]]
    ax.bar([0, 1], costs, 0.5, color=[plots.COLOR_PRIMARY, plots.COLOR_DRIFT])
    for index, group in enumerate(GROUPS):
        item = business[group]
        ax.annotate(
            f"{item['total_cost']}",
            xy=(index, item["total_cost"]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color=plots.COLOR_TITLE,
        )
        ax.text(
            index,
            -max(costs) * 0.12,
            f"FP={item['fp']}, FN={item['fn']}\n{item['cost_per_request']:.2f} на заявку",
            ha="center",
            va="top",
            fontsize=10.5,
            color=plots.COLOR_TEXT,
        )
    ax.set_xticks([0, 1], ("Модель A (v1)", "Модель B (v2)"), fontsize=12)
    ax.set_ylim(-max(costs) * 0.4, max(costs) * 1.2)
    ax.set_title(
        "Стоимость ошибок (условные единицы)",
        fontsize=14,
        color=plots.COLOR_TITLE,
        fontweight="bold",
    )
    _style_ax(ax)

    fig.suptitle(
        "A/B-тест: модель A (v1) против модели B (v2)",
        fontsize=17,
        color=plots.COLOR_TITLE,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.925,
        "Фаза traffic_b=0.50 · 72 запроса · good=1, bad=0 · стоимость FP=5, FN=1 (условные единицы)",
        ha="center",
        fontsize=12,
        color=plots.COLOR_TEXT,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join([" --- "] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _write_report_md(
    merged: pd.DataFrame,
    metrics: dict,
    primary: dict,
    welch: dict,
    business: dict,
    decision: dict,
    path: Path,
) -> None:
    counts = merged["group"].value_counts()
    integer_keys = {"n", "tp", "fp", "fn", "tn"}
    metric_rows = [
        [
            label,
            str(metrics["A"][key]) if key in integer_keys else f"{metrics['A'][key]:.4f}",
            str(metrics["B"][key]) if key in integer_keys else f"{metrics['B'][key]:.4f}",
        ]
        for key, label in (
            ("n", "n"),
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("roc_auc", "ROC-AUC"),
            ("tp", "TP"),
            ("fp", "FP"),
            ("fn", "FN"),
            ("tn", "TN"),
            ("correct_share", "Доля правильных"),
            ("wrong_share", "Доля неправильных"),
        )
    ]
    business_rows = [
        [
            group,
            f"{business[group]['conversion_rate']:.4f}",
            business[group]["fp"],
            business[group]["fn"],
            business[group]["total_cost"],
            f"{business[group]['cost_per_request']:.4f}",
        ]
        for group in GROUPS
    ]
    condition_rows = [
        [name, "выполнено" if ok else "НЕ выполнено"] for name, ok in decision["conditions"].items()
    ]
    observed = _contingency_values(merged)
    observed_text = _md_table(
        ["Группа", "Верно", "Неверно"],
        [[GROUPS[0], observed[0][0], observed[0][1]], [GROUPS[1], observed[1][0], observed[1][1]]],
    )
    expected = primary.get("expected_frequencies")
    table_text = ""
    if expected is not None:
        expected_rows = [
            [GROUPS[0], f"{expected[0][0]:.2f}", f"{expected[0][1]:.2f}"],
            [GROUPS[1], f"{expected[1][0]:.2f}", f"{expected[1][1]:.2f}"],
        ]
        table_text = (
            "\nОжидаемые частоты:\n\n"
            + _md_table(["Группа", "Верно", "Неверно"], expected_rows)
            + "\n"
        )

    content = (
        f"""# A/B-тест: модель A (v1) против модели B (v2)

Фаза `traffic_b=0.50` · {len(merged)} запросов · A={counts.get("A", 0)} (v{EXPECTED_VERSIONS["A"]},
Production) · B={counts.get("B", 0)} (v{EXPECTED_VERSIONS["B"]}, Staging).
Данные: `logs/ab_requests.csv` + `logs/ab_ground_truth.csv`, объединение по
`request_id`. good=1, bad=0. alpha={ALPHA}.

## 1. Проверка и объединение данных

- request_id уникальны в логе запросов и в ground truth;
- выбрана только фаза traffic_b=0.50 (прочие фазы отброшены);
- ровно {EXPECTED_N} запросов и {EXPECTED_N} соответствующих ground truth;
- нет пропусков в group / prediction / probability_good / target;
- группа каждой строки совпадает с маршрутизацией SHA256(user_id) — target не
  использовался для маршрутизации;
- по одной ожидаемой версии на группу: A=v{EXPECTED_VERSIONS["A"]}, B=v{EXPECTED_VERSIONS["B"]}.

## 2. ML-метрики

{_md_table(["Метрика", "A (v1)", "B (v2)"], metric_rows)}

## 3. Статистика

Основной тест: таблица группа × верно/неверно (наблюдаемые частоты):

{observed_text}

Выбранный тест: **{primary["test"]}** ({primary["reason"]}).
Статистика: {primary["statistic"]:.4f}; p-value: **{primary["p_value"]:.4f}**.
{table_text}
Дополнительный тест: Welch t-test по `probability_good` (equal_var=False):
t={welch["statistic"]:.4f}, p-value={welch["p_value"]:.4f} (средние: A={welch["mean_a"]:.4f},
B={welch["mean_b"]:.4f}).

{welch["note"]}

## 4. Бизнес-метрики (условные единицы потерь)

Стоимость: FP (bad → good) = {FP_COST} ед., FN (good → bad) = {FN_COST} ед., TP и TN = 0.
Это условные единицы потерь, а не фактическая выручка.

{_md_table(["Группа", "Conversion rate", "FP", "FN", "Общая стоимость", "Стоимость на заявку"], business_rows)}

Экономия B относительно A: cost_A − cost_B = **{decision["savings_b_vs_a"]}** условных единиц.

## 5. Решение

Правило (зафиксировано до просмотра результата): `promote_B` только если
одновременно accuracy_B > accuracy_A, primary_p_value < {ALPHA}, F1_B >= F1_A
и cost_B <= cost_A; иначе `keep_A`.

{_md_table(["Условие", "Результат"], condition_rows)}

**Recommendation: `{decision["recommendation"]}`**

{decision["conclusion"]}

Перевод Production/Archived на этом запуске НЕ выполнялся: стадии MLflow
остались v{EXPECTED_VERSIONS["A"]} Production и v{EXPECTED_VERSIONS["B"]} Staging.
Промоушен выполняется только после отдельного просмотра результата
пользователем.

## 6. Ограничения

"""
        + "\n".join(f"- {item}" for item in LIMITATIONS)
        + "\n"
    )

    path.write_text(content, encoding="utf-8")


def _write_outputs(
    merged: pd.DataFrame,
    metrics: dict,
    primary: dict,
    welch: dict,
    business: dict,
    decision: dict,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_rows = []
    for group in GROUPS:
        item = metrics[group]
        metrics_rows.append(
            {
                "group": group,
                "n": item["n"],
                "accuracy": round(item["accuracy"], 6),
                "precision": round(item["precision"], 6),
                "recall": round(item["recall"], 6),
                "f1": round(item["f1"], 6),
                "roc_auc": round(item["roc_auc"], 6),
                "tp": item["tp"],
                "fp": item["fp"],
                "fn": item["fn"],
                "tn": item["tn"],
                "correct_share": round(item["correct_share"], 6),
                "wrong_share": round(item["wrong_share"], 6),
            }
        )
    pd.DataFrame(metrics_rows).to_csv(REPORTS_DIR / "ab_metrics.csv", index=False)

    statistics = {
        "phase": {
            "traffic_b": ANALYSIS_TRAFFIC_B,
            "n": len(merged),
            "group_counts": {group: int((merged["group"] == group).sum()) for group in GROUPS},
            "versions": dict(EXPECTED_VERSIONS),
        },
        "alpha": ALPHA,
        "contingency_table": {
            "rows": list(GROUPS),
            "columns": ["верно", "неверно"],
            "values": _contingency_values(merged),
        },
        "primary_test": primary,
        "welch_test": welch,
    }
    (REPORTS_DIR / "ab_statistics.json").write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    business_rows = []
    for group in GROUPS:
        item = business[group]
        business_rows.append(
            {
                "group": group,
                "n": item["n"],
                "conversion_rate": round(item["conversion_rate"], 6),
                "fp": item["fp"],
                "fn": item["fn"],
                "total_cost": item["total_cost"],
                "cost_per_request": round(item["cost_per_request"], 6),
            }
        )
    business_rows.append(
        {
            "group": "savings_B_vs_A (cost_A - cost_B)",
            "n": "",
            "conversion_rate": "",
            "fp": "",
            "fn": "",
            "total_cost": decision["savings_b_vs_a"],
            "cost_per_request": "",
        }
    )
    pd.DataFrame(business_rows).to_csv(REPORTS_DIR / "ab_business.csv", index=False)

    decision_payload = {
        **decision,
        "cost_units": {
            "fp": FP_COST,
            "fn": FN_COST,
            "note": "условные единицы потерь, не фактическая выручка",
        },
        "limitations": LIMITATIONS,
        "mlflow": {
            "stages_changed": False,
            "model_a": f"credit_g_model v{EXPECTED_VERSIONS['A']} Production",
            "model_b": f"credit_g_model v{EXPECTED_VERSIONS['B']} Staging",
        },
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (REPORTS_DIR / "ab_decision.json").write_text(
        json.dumps(decision_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    plot_comparison(metrics, business, REPORTS_DIR / "ab_comparison.png")
    _write_report_md(
        merged, metrics, primary, welch, business, decision, REPORTS_DIR / "ab_report.md"
    )


def main() -> None:
    requests = pd.read_csv(REQUEST_LOG_PATH)
    ground_truth = pd.read_csv(GROUND_TRUTH_PATH)
    merged = validate_and_merge(requests, ground_truth)

    metrics = {group: group_metrics(merged, group) for group in GROUPS}
    primary = primary_test(merged)
    welch = welch_test(merged)
    business = {group: business_metrics(merged, group) for group in GROUPS}
    decision = decide(
        metrics["A"], metrics["B"], business["A"], business["B"], primary, welch=welch
    )

    _write_outputs(merged, metrics, primary, welch, business, decision)

    print(f"Проанализировано: {len(merged)} запросов (traffic_b={ANALYSIS_TRAFFIC_B})")
    for group in GROUPS:
        m = metrics[group]
        print(
            f"Группа {group} (v{EXPECTED_VERSIONS[group]}, n={m['n']}): "
            f"accuracy={m['accuracy']:.4f}, F1={m['f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
            f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}"
        )
    print(
        f"Основной тест: {primary['test']}, p-value={primary['p_value']:.4f} ({primary['reason']})"
    )
    print(f"Welch t-test (вспомогательный): p-value={welch['p_value']:.4f}")
    print(
        f"Стоимость: A={business['A']['total_cost']} ед., B={business['B']['total_cost']} ед., "
        f"экономия B vs A={decision['savings_b_vs_a']} ед."
    )
    print(f"Recommendation: {decision['recommendation']}")
    print(decision["conclusion"])
    print(f"Отчёты: {REPORTS_DIR}/ab_metrics.csv, ab_statistics.json, ab_business.csv,")
    print("        ab_decision.json, ab_comparison.png, ab_report.md")
    print(
        "Стадии MLflow не изменялись: v1 Production, v2 Staging. Промоушен — только после подтверждения."
    )


if __name__ == "__main__":
    main()
