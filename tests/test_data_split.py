"""Тесты разделения current на retrain/A-B (ДЗ 4). Сеть не используется."""

import numpy as np
import pandas as pd

from src.common import data


def make_synth_current(n_good: int = 210, n_bad: int = 90, seed: int = 42) -> pd.DataFrame:
    """Синтетический current в формате после transform и split (target + age)."""
    rng = np.random.default_rng(seed)
    n = n_good + n_bad
    targets = [1] * n_good + [0] * n_bad
    return pd.DataFrame(
        {
            "age": rng.integers(20, 70, size=n),
            "target": targets,
        }
    )


def make_synth_full(n_good: int = 700, n_bad: int = 300, seed: int = 42) -> pd.DataFrame:
    """Синтетический набор 1000 строк для проверки полного потока split."""
    rng = np.random.default_rng(seed)
    n = n_good + n_bad
    targets = [1] * n_good + [0] * n_bad
    return pd.DataFrame({"age": rng.integers(20, 70, size=n), "target": targets})


def test_split_retrain_ab_sizes():
    current = make_synth_current()
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(current)
    assert len(retrain_input) == 180
    assert len(ab_holdout) == 120
    assert len(retrain_drifted) == 108
    assert len(ab_drifted) == 72


def test_split_retrain_ab_stratified():
    current = make_synth_current()
    retrain_input, ab_holdout, _, _ = data.split_retrain_ab(current)
    # current 70/30 → стратифицированный split сохраняет долю классов
    assert abs(retrain_input["target"].mean() - 0.7) < 0.02
    assert abs(ab_holdout["target"].mean() - 0.7) < 0.02


def test_split_retrain_ab_drifted_balanced():
    current = make_synth_current()
    _, _, retrain_drifted, ab_drifted = data.split_retrain_ab(current)
    assert retrain_drifted["target"].value_counts().to_dict() == {0: 54, 1: 54}
    assert ab_drifted["target"].value_counts().to_dict() == {0: 36, 1: 36}


def test_split_retrain_ab_no_overlap():
    current = make_synth_current()
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(current)
    assert set(retrain_input.index).isdisjoint(set(ab_holdout.index))
    assert set(retrain_drifted.index).isdisjoint(set(ab_drifted.index))


def test_split_retrain_ab_no_duplicates():
    current = make_synth_current()
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(current)
    for frame in (retrain_input, ab_holdout, retrain_drifted, ab_drifted):
        assert frame.index.is_unique


def test_split_retrain_ab_original_unchanged():
    current = make_synth_current()
    before = current.copy()
    data.split_retrain_ab(current)
    pd.testing.assert_frame_equal(current, before)


def test_ab_holdout_not_in_train_set():
    """A/B holdout (clean и drifted) не попадает в обучающий набор reference+retrain."""
    df = make_synth_full()
    reference, current = data.split(df)
    retrain_input, ab_holdout, retrain_drifted, ab_drifted = data.split_retrain_ab(current)
    train_set = pd.concat([reference, retrain_drifted])
    assert set(train_set.index).isdisjoint(set(ab_holdout.index))
    assert set(train_set.index).isdisjoint(set(ab_drifted.index))
    # обучающий набор = reference(700) + retrain_drifted(108)
    assert len(train_set) == 808
