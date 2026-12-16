"""Подготовка признаков для обучения базовой модели."""

import pandas as pd

TARGET_COLUMN = "target"
FAIRNESS_COLUMNS = ["sex"]


def _is_categorical(series: pd.Series) -> bool:
    return series.dtype == object or isinstance(series.dtype, pd.CategoricalDtype)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Возвращает (X, y, cat_features).

    X — все колонки кроме target и sex (sex сохраняется для fairness-анализа);
    y — колонка target;
    cat_features — категориальные колонки, определённые по dtype.
    """
    y = df[TARGET_COLUMN]
    feature_columns = [c for c in df.columns if c != TARGET_COLUMN and c not in FAIRNESS_COLUMNS]
    X = df[feature_columns]
    cat_features = [c for c in feature_columns if _is_categorical(df[c])]
    return X, y, cat_features
