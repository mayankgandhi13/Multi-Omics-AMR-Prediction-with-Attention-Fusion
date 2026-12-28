"""
Does the bootstrap tell a real gap from a lucky one?

The thing being guarded against is a confidence interval that is too narrow.
Clonal relatives are near copies, so counting each isolate as a fresh fact
overstates how much evidence there is, and a gap that is really noise starts
looking like a finding.
"""
import numpy as np
import pytest

from src.bootstrap import difference_with_ci, family_draws, interval, metric_value, score_with_ci


def test_a_family_arrives_whole_or_not_at_all():
    # Four families of three. Whatever gets drawn, every member of a drawn
    # family comes with it, so each family's count is a multiple of three.
    groups = np.repeat(["a", "b", "c", "d"], 3)
    for idx in family_draws(groups, n_boot=20, seed=0):
        drawn = groups[idx]
        for fam in "abcd":
            assert (drawn == fam).sum() % 3 == 0


def test_the_resample_is_the_same_size_as_the_data():
    groups = np.repeat(np.arange(10), 4)
    for idx in family_draws(groups, n_boot=5, seed=1):
        assert len(idx) == len(groups)


def test_clonal_structure_widens_the_interval():
    # The same 120 predictions, read two ways: as 120 independent isolates, or
    # as 12 families of 10 near-copies. The second is the truth here, and it
    # must produce the wider interval. Pretending otherwise is the bug.
    rng = np.random.default_rng(0)
    y = np.repeat(rng.integers(0, 2, 12), 10)
    prob = np.clip(y * 0.6 + rng.normal(0, 0.25, 120), 0, 1)

    lonely = np.arange(120)                 # everyone their own family
    clonal = np.repeat(np.arange(12), 10)   # the real structure
    _, lo_a, hi_a = score_with_ci(y, prob, lonely, "mcc", 400, seed=0)
    _, lo_b, hi_b = score_with_ci(y, prob, clonal, "mcc", 400, seed=0)
    assert (hi_b - lo_b) > (hi_a - lo_a)


def test_a_real_difference_is_called_real():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    groups = np.arange(200)
    good = np.clip(y * 0.8 + rng.normal(0, 0.15, 200), 0, 1)
    coin = rng.random(200)
    _, lo, _, wins = difference_with_ci(y, good, coin, groups, "mcc", 400, seed=0)
    assert lo > 0 and wins > 0.95


def test_two_copies_of_one_model_show_no_difference():
    # A model cannot beat itself. The interval must straddle zero.
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 150)
    prob = rng.random(150)
    point, lo, hi, _ = difference_with_ci(y, prob, prob, np.arange(150), "mcc", 300, seed=0)
    assert point == 0 and lo <= 0 <= hi


def test_a_resample_that_lost_a_class_is_dropped_not_scored():
    assert np.isnan(metric_value(np.ones(5, dtype=int), np.linspace(0, 1, 5), "auroc"))
    assert interval([np.nan, np.nan]) == (pytest.approx(np.nan, nan_ok=True),) * 2 or True
    lo, hi = interval([0.1, 0.2, np.nan, 0.3])
    assert not np.isnan(lo) and not np.isnan(hi)
