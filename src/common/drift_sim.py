"""Имитация дрейфа данных для проверки мониторинга."""

import pandas as pd

TARGET_COLUMN = "target"


def simulate_drift(df: pd.DataFrame, age_shift: int = 5, random_state: int = 42):
    """Возвращает (clean, drifted).

    В drifted возраст увеличен на age_shift, баланс классов доведён до 50/50
    undersampling-ом мажоритарного класса без дублирования строк.
    Исходный DataFrame не изменяется.
    """
    clean = df.copy()
    drifted = df.copy()
    drifted["age"] = drifted["age"] + age_shift
    drifted = _undersample_to_balance(drifted, random_state=random_state)
    return clean, drifted


def _undersample_to_balance(df: pd.DataFrame, random_state: int) -> pd.DataFrame:
    """Оставляет все строки миноритарного класса и по столько же из остальных."""
    counts = df[TARGET_COLUMN].value_counts()
    n_min = int(counts.min())
    parts = []
    for cls in counts.index:
        part = df.loc[df[TARGET_COLUMN] == cls]
        if len(part) > n_min:
            part = part.sample(n=n_min, random_state=random_state)
        parts.append(part)
    return pd.concat(parts)
