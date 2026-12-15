"""Загрузка и подготовка датасета credit-g."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "credit_g.csv"

TARGET_COLUMN = "class"
TARGET_MAP = {"good": 1, "1": 1, "bad": 0, "2": 0}


def load_credit_g(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    """Возвращает credit-g из локальной копии или загружает и сохраняет её."""
    if raw_path.exists():
        return pd.read_csv(raw_path)
    frame = fetch_openml("credit-g", version=1, as_frame=True).frame
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_path, index=False)
    return frame


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Цель: good/1 -> 1, bad/2 -> 0; извлекает пол из personal_status."""
    result = df.copy()
    target = result[TARGET_COLUMN].astype(str).str.strip().str.lower()
    unknown = sorted(set(target) - set(TARGET_MAP))
    if unknown:
        raise ValueError(f"Неизвестные значения цели: {unknown}")
    result["target"] = target.map(TARGET_MAP)
    result["sex"] = (
        result["personal_status"].astype(str).str.extract(r"^(male|female)", expand=False)
    )
    return result.drop(columns=[TARGET_COLUMN])


def split(df: pd.DataFrame, test_size: float = 0.3, random_state: int = 42):
    """Стратифицированный split на train (70%) и current (30%)."""
    train, current = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )
    return train, current
