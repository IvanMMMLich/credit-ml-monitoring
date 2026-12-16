"""Построение графиков для отчётов мониторинга модели."""

import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg", force=True)

COLOR_PRIMARY = "#2563EB"
COLOR_DRIFT = "#EA580C"
COLOR_TITLE = "#172554"
COLOR_GRID = "#E2E8F0"
COLOR_TEXT = "#334155"
COLOR_TP_TN = "#86E69B"
COLOR_FP_FN = "#F4A7B5"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

METRIC_ORDER = ("accuracy", "precision", "recall", "f1", "roc_auc")
METRIC_LABELS = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC")

CM_CLASS_LABELS = ("Одобрен (1)", "Не одобрен (0)")
CM_CELL_NAMES = (("TP", "FP"), ("FN", "TN"))

FEATURE_NAMES_RU = {
    "checking_status": "Статус расчётного счёта",
    "credit_history": "Кредитная история",
    "purpose": "Цель кредита",
    "credit_amount": "Сумма кредита",
    "savings_status": "Сбережения",
    "employment": "Стаж на текущей работе",
    "installment_commitment": "Платёж относительно дохода",
    "personal_status": "Семейное положение",
    "other_parties": "Поручители и созаёмщики",
    "residence_since": "Срок проживания по адресу",
    "property_magnitude": "Имущество",
    "age": "Возраст",
    "other_payment_plans": "Другие платёжные планы",
    "housing": "Тип жилья",
    "existing_credits": "Количество действующих кредитов",
    "job": "Профессия",
    "num_dependents": "Количество иждивенцев",
    "own_telephone": "Наличие телефона",
    "foreign_worker": "Иностранный работник",
    "duration": "Срок кредита",
}

CHECKING_STATUS_RU = {
    "no checking": "Нет расчётного счёта",
    "<0": "Отрицательный баланс",
    "0<=X<200": "От 0 до 200 DM",
    ">=200": "200 DM и более",
}
PURPOSE_RU = {
    "radio/tv": "Телевизор или радио",
    "new car": "Новый автомобиль",
    "used car": "Подержанный автомобиль",
    "furniture/equipment": "Мебель и оборудование",
    "domestic appliance": "Бытовая техника",
    "repairs": "Ремонт",
    "education": "Образование",
    "business": "Бизнес",
    "retraining": "Повышение квалификации",
    "other": "Другое",
}
CREDIT_HISTORY_RU = {
    "existing paid": "Действующие кредиты выплачиваются исправно",
    "critical/other existing credit": "Просрочки или другие кредиты",
    "delayed previously": "Ранее были просрочки",
    "no credits/all paid": "Нет кредитов или все выплачены",
    "all paid": "Все кредиты выплачены",
}
HOUSING_RU = {
    "own": "Собственное жильё",
    "rent": "Аренда",
    "for free": "Бесплатное жильё",
}

EDA_CATEGORICAL_FEATURES = (
    ("checking_status", "Статус расчётного счёта", CHECKING_STATUS_RU),
    ("purpose", "Цель кредита", PURPOSE_RU),
    ("credit_history", "Кредитная история", CREDIT_HISTORY_RU),
    ("housing", "Тип жилья", HOUSING_RU),
)

EDA_NUMERIC_FEATURES = (
    ("age", "Возраст, годы"),
    ("duration", "Срок кредита, месяцы"),
    ("credit_amount", "Сумма кредита, немецкие марки (DM)"),
    ("installment_commitment", "Платёж по кредиту, % располагаемого дохода"),
)


def _style_ax(ax, grid_axis: str | None = "y", labelsize: int = 13) -> None:
    ax.set_facecolor("white")
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=COLOR_TEXT, labelsize=labelsize)


def _set_title(ax, title: str, subtitle: str | None = None, loc: str = "left") -> None:
    pad = 34 if subtitle else 12
    ax.set_title(title, fontsize=17, color=COLOR_TITLE, fontweight="bold", pad=pad, loc=loc)
    if subtitle:
        ax.text(
            0 if loc == "left" else 0.5,
            1.03,
            subtitle,
            transform=ax.transAxes,
            ha="left" if loc == "left" else "center",
            fontsize=12.5,
            color=COLOR_TEXT,
        )


def plot_metrics_comparison(
    baseline: dict, drifted: dict, path: Path, n_clean: int, n_drifted: int
) -> None:
    """Сгруппированные столбцы метрик на чистых и дрейфовых данных."""
    x = np.arange(len(METRIC_ORDER))
    width = 0.38
    clean_values = [baseline[key] for key in METRIC_ORDER]
    drift_values = [drifted[key] for key in METRIC_ORDER]

    fig, ax = plt.subplots(figsize=(11, 6.4))
    bars_clean = ax.bar(
        x - width / 2,
        clean_values,
        width,
        label=f"Чистые данные (n={n_clean})",
        color=COLOR_PRIMARY,
    )
    bars_drift = ax.bar(
        x + width / 2,
        drift_values,
        width,
        label=f"Дрейфовые данные (n={n_drifted})",
        color=COLOR_DRIFT,
    )
    for bars in (bars_clean, bars_drift):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=12,
                color=COLOR_TITLE,
            )
    ax.set_xticks(x, METRIC_LABELS, fontsize=13)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _set_title(ax, "Качество CatBoost до и после дрейфа", "Положительный класс: good = 1")
    ax.legend(
        fontsize=13,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
    )
    _style_ax(ax)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _reorient_confusion_matrix(cm) -> np.ndarray:
    """Приводит стандартную матрицу [[TN, FP], [FN, TP]] к виду [[TP, FP], [FN, TN]].

    Результат: строки — предсказанное (good=1, bad=0), столбцы — фактическое
    (good=1, bad=0).
    """
    return np.asarray(cm)[::-1, ::-1].T


def plot_confusion_matrices(
    baseline_cm, drifted_cm, path: Path, n_clean: int, n_drifted: int
) -> None:
    """Две confusion matrix рядом: чистые и дрейфовые данные."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    fig.suptitle(
        "Матрицы ошибок CatBoost",
        fontsize=18,
        color=COLOR_TITLE,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.925,
        "Столбцы — фактические значения, строки — предсказания модели",
        ha="center",
        fontsize=12.5,
        color=COLOR_TEXT,
    )
    panels = (
        (baseline_cm, f"Чистые данные · n={n_clean}"),
        (drifted_cm, f"Дрейфовые данные · n={n_drifted}"),
    )
    for ax, (cm_std, title) in zip(axes, panels, strict=True):
        cm = _reorient_confusion_matrix(cm_std)
        for i in range(2):
            for j in range(2):
                name = CM_CELL_NAMES[i][j]
                color = COLOR_TP_TN if name in ("TP", "TN") else COLOR_FP_FN
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=2,
                    )
                )
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n{name}",
                    ha="center",
                    va="center",
                    fontsize=17,
                    fontweight="bold",
                    color=COLOR_TITLE,
                )
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(1.5, -0.5)
        ax.set_xticks([0, 1], CM_CLASS_LABELS, fontsize=13)
        ax.set_yticks([0, 1], CM_CLASS_LABELS, fontsize=13)
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("ФАКТ", fontsize=14, color=COLOR_TITLE, fontweight="bold")
        ax.set_ylabel("ПРЕДСКАЗАНО", fontsize=14, color=COLOR_TITLE, fontweight="bold")
        ax.set_title(title, fontsize=15, color=COLOR_TITLE, fontweight="bold", pad=32)
        ax.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=4.5)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_feature_importance(importance_df: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    """Топ-N признаков по CatBoost PredictionValuesChange, самый важный сверху."""
    top = importance_df.nlargest(top_n, "importance").iloc[::-1]
    names = [FEATURE_NAMES_RU.get(feature, feature) for feature in top["feature"]]
    values = top["importance"].to_numpy()

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(names, values, color=COLOR_PRIMARY)
    xmax = values.max()
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            value + xmax * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=12,
            color=COLOR_TITLE,
        )
    ax.set_xlim(0, xmax * 1.12)
    _set_title(
        ax,
        "Какие признаки сильнее всего влияют на предсказание",
        "CatBoost · PredictionValuesChange · топ-15",
        loc="center",
    )
    _style_ax(ax, grid_axis="x")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_eda_categorical(train_df: pd.DataFrame, path: Path) -> None:
    """Сетка 2x2: количество заявок по категориальным признакам train."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    fig.suptitle(
        "Категориальные признаки: распределение заявок",
        fontsize=17,
        color=COLOR_TITLE,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.94,
        f"Train · {len(train_df)} заявок",
        ha="center",
        fontsize=12,
        color=COLOR_TEXT,
    )
    for ax, (column, title, translations) in zip(axes.flat, EDA_CATEGORICAL_FEATURES, strict=True):
        counts = train_df[column].value_counts()
        labels = [textwrap.fill(translations.get(cat, str(cat)), width=16) for cat in counts.index]
        values = counts.to_numpy()
        ax.barh(labels[::-1], values[::-1], color=COLOR_PRIMARY)
        for i, value in enumerate(values[::-1]):
            ax.text(
                value + values.max() * 0.01,
                i,
                str(value),
                va="center",
                fontsize=10.5,
                color=COLOR_TITLE,
            )
        ax.set_xlim(0, values.max() * 1.12)
        ax.set_title(title, fontsize=14, color=COLOR_TITLE, fontweight="bold")
        ax.set_xlabel("Количество заявок", fontsize=11.5, color=COLOR_TEXT)
        _style_ax(ax, grid_axis="x", labelsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=3.5, h_pad=3.5)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_eda_numeric(train_df: pd.DataFrame, path: Path) -> None:
    """Сетка 2x2: гистограммы числовых признаков train с линией медианы."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        "Числовые признаки: распределение заявок",
        fontsize=17,
        color=COLOR_TITLE,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.94,
        f"Train · {len(train_df)} заявок",
        ha="center",
        fontsize=12,
        color=COLOR_TEXT,
    )
    for ax, (column, title) in zip(axes.flat, EDA_NUMERIC_FEATURES, strict=True):
        values = train_df[column]
        ax.hist(values, bins="auto", color=COLOR_PRIMARY, edgecolor="white")
        median = values.median()
        ax.axvline(median, color=COLOR_DRIFT, linewidth=2, linestyle="--")
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.18)
        ax.text(
            median,
            ymax * 1.04,
            f"медиана: {median:g}",
            ha="center",
            fontsize=11.5,
            fontweight="bold",
            color=COLOR_DRIFT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
        )
        ax.set_title(title, fontsize=13.5, color=COLOR_TITLE, fontweight="bold")
        ax.set_ylabel("Количество заявок", fontsize=11.5, color=COLOR_TEXT)
        _style_ax(ax, grid_axis="y", labelsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=3.5, h_pad=3.5)
    fig.savefig(path, dpi=180)
    plt.close(fig)


FAIRNESS_METRICS = (
    ("selection_rate", "Selection rate"),
    ("tpr", "TPR"),
    ("fpr", "FPR"),
)
FAIRNESS_PANEL_TITLES = {"clean": "Чистый current", "drift": "Дрейфовый current"}


def plot_fairness(panels: dict, path: Path, caveat: str) -> None:
    """Сгруппированные столбцы fairness-метрик по полу для чистых и дрейфовых данных."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (name, (groups, disparities, n)) in zip(axes, panels.items(), strict=True):
        x = np.arange(len(FAIRNESS_METRICS))
        width = 0.38
        male_values = [groups["male"][key] for key, _ in FAIRNESS_METRICS]
        female_values = [groups["female"][key] for key, _ in FAIRNESS_METRICS]
        bars_male = ax.bar(x - width / 2, male_values, width, label="male", color=COLOR_PRIMARY)
        bars_female = ax.bar(x + width / 2, female_values, width, label="female", color=COLOR_DRIFT)
        for bars in (bars_male, bars_female):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    color=COLOR_TITLE,
                )
        ax.set_xticks(x, [label for _, label in FAIRNESS_METRICS], fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(
            f"{FAIRNESS_PANEL_TITLES[name]} (n={n})",
            fontsize=14,
            color=COLOR_TITLE,
            fontweight="bold",
            pad=32,
        )
        ax.text(
            0.5,
            1.02,
            f"DP diff (male−female): {disparities['demographic_parity_difference']:+.3f};"
            f"  EO diff: {disparities['equal_opportunity_difference']:+.3f}",
            transform=ax.transAxes,
            ha="center",
            fontsize=10.5,
            color=COLOR_TEXT,
        )
        ax.legend(
            fontsize=12, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2
        )
        _style_ax(ax)
    fig.suptitle(
        "Fairness по полу: male vs female",
        fontsize=17,
        color=COLOR_TITLE,
        fontweight="bold",
        y=0.99,
    )
    fig.text(0.5, 0.02, caveat, ha="center", fontsize=10.5, color=COLOR_TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(path, dpi=180)
    plt.close(fig)
