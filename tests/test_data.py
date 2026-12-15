"""Тесты загрузки и трансформаций credit-g. Сеть не используется."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src.common import data


def make_synth_df(n_good: int = 70, n_bad: int = 30) -> pd.DataFrame:
    """Синтетический DataFrame в формате credit-g."""
    rows = []
    for i in range(n_good + n_bad):
        rows.append(
            {
                "class": "1" if i < n_good else "2",
                "age": 20 + i % 50,
                "personal_status": "male div/dep/mar" if i % 2 == 0 else "female sing",
                "credit_amount": 1000 + i,
            }
        )
    return pd.DataFrame(rows)


def test_load_uses_local_copy_without_network(tmp_path, monkeypatch):
    csv_path = tmp_path / "credit_g.csv"
    make_synth_df().to_csv(csv_path, index=False)

    def no_network(*args, **kwargs):
        raise AssertionError("fetch_openml не должен вызываться")

    monkeypatch.setattr(data, "fetch_openml", no_network)
    df = data.load_credit_g(csv_path)
    assert len(df) == 100


def test_fetch_saves_local_copy(tmp_path, monkeypatch):
    csv_path = tmp_path / "credit_g.csv"
    synth = make_synth_df()
    monkeypatch.setattr(data, "fetch_openml", lambda *args, **kwargs: SimpleNamespace(frame=synth))
    df = data.load_credit_g(csv_path)
    assert csv_path.exists()
    assert len(df) == 100
    assert pd.read_csv(csv_path).shape == synth.shape


def test_target_transform_numeric():
    df = pd.DataFrame({"class": ["1", "2", "1"], "personal_status": ["male sing"] * 3})
    result = data.transform(df)
    assert result["target"].tolist() == [1, 0, 1]


def test_target_transform_words():
    df = pd.DataFrame({"class": ["good", "bad", "Good"], "personal_status": ["male sing"] * 3})
    result = data.transform(df)
    assert result["target"].tolist() == [1, 0, 1]


def test_target_transform_unknown_raises():
    df = pd.DataFrame({"class": ["1", "3"], "personal_status": ["male sing"] * 2})
    with pytest.raises(ValueError, match="Неизвестные значения"):
        data.transform(df)


def test_sex_extraction():
    df = pd.DataFrame(
        {
            "class": ["1"] * 4,
            "personal_status": [
                "male div/dep/mar",
                "female sing",
                "female : div/dep/mar",
                "male sing",
            ],
        }
    )
    result = data.transform(df)
    assert result["sex"].tolist() == ["male", "female", "female", "male"]


def test_transform_drops_original_target():
    df = pd.DataFrame({"class": ["1"], "personal_status": ["male sing"]})
    result = data.transform(df)
    assert "class" not in result.columns
    assert "target" in result.columns


def test_split_reproducible():
    df = data.transform(make_synth_df())
    train1, current1 = data.split(df)
    train2, current2 = data.split(df)
    assert train1.index.equals(train2.index)
    assert current1.index.equals(current2.index)


def test_split_sizes():
    df = data.transform(make_synth_df())
    train, current = data.split(df)
    assert len(train) == 70
    assert len(current) == 30


def test_split_stratified():
    df = data.transform(make_synth_df(n_good=700, n_bad=300))
    train, current = data.split(df)
    for part in (train, current):
        assert abs((part["target"] == 1).mean() - 0.7) < 0.02
