"""Загрузка и подготовка датасета credit-g."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.common import drift_sim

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


def split_retrain_ab(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """ДЗ 4: current=300 → retrain_input=180 / ab_holdout=120 + drifted-версии.

    Стратифицированный split 180/120 (test_size=0.4); исходный DataFrame не
    изменяется; существующий simulate_drift применяется отдельно к каждому
    набору. Возвращает (retrain_input, ab_holdout, retrain_drifted, ab_drifted):
    после undersampling до баланса 50/50 retrain_drifted=108 и ab_drifted=72.
    Наборы строк не пересекаются (disjoint split current), строки не дублируются.
    A/B holdout используется только для последующего A/B-тестирования и не
    передаётся в переобучение.
    """
    retrain_input, ab_holdout = train_test_split(
        df, test_size=0.4, random_state=random_state, stratify=df["target"]
    )
    _, retrain_drifted = drift_sim.simulate_drift(retrain_input)
    _, ab_drifted = drift_sim.simulate_drift(ab_holdout)
    return retrain_input, ab_holdout, retrain_drifted, ab_drifted
