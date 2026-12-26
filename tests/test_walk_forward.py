import numpy as np
import pandas as pd
import pytest

from experiments.walk_forward import bootstrap_mean_ci, make_folds, paired_differences


def test_folds_test_only_on_later_unseen_days():
    folds = make_folds(rows=1000, train_size=400, test_size=100)
    assert len(folds) == 6
    for fold in folds:
        assert fold.train_start < fold.test_start < fold.test_end <= 1000
        assert fold.test_start - fold.train_start == 400
    for earlier, later in zip(folds, folds[1:]):
        assert earlier.test_end == later.test_start


def test_too_little_data_gives_no_folds():
    assert make_folds(rows=100, train_size=90, test_size=20) == []


def test_bootstrap_interval_contains_the_mean_and_is_repeatable():
    values = np.random.default_rng(1).normal(0.5, 1, 40)
    low, high = bootstrap_mean_ci(values)
    assert low < values.mean() < high
    assert bootstrap_mean_ci(values) == (low, high)


def test_seeds_are_averaged_before_comparison():
    results = pd.DataFrame(
        [
            {"asset": "A", "fold": 1, "strategy": "ppo", "total_return": 0.10},
            {"asset": "A", "fold": 1, "strategy": "ppo", "total_return": 0.30},
            {"asset": "A", "fold": 1, "strategy": "buy_and_hold", "total_return": 0.15},
        ]
    )
    diff = paired_differences(results, "buy_and_hold", "total_return")
    assert diff["difference"].tolist() == pytest.approx([0.05])
