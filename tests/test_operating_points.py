"""
The fairness check on the fairness check.

If these are wrong, the README's VME claim gets judged by a broken ruler, so
the trade-off these functions encode is pinned down here on data simple enough
to work out by hand.
"""
import numpy as np
import pytest

from src.operating_points import errors_at, vme_at_me


def test_a_timid_model_and_a_shouty_one_look_identical_once_matched():
    # Same ranking of isolates, different enthusiasm. The shouty one calls more
    # things resistant at 0.5, so it wins on VME and loses on ME for free.
    # Held to the same false-alarm rate, they are the same model, and they must
    # score the same.
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    timid = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8])
    shouty = timid + 0.2

    assert errors_at(y, shouty, 0.5)[0] < errors_at(y, timid, 0.5)[0]   # flattering VME
    assert errors_at(y, shouty, 0.5)[1] > errors_at(y, timid, 0.5)[1]   # paid for in ME
    assert vme_at_me(y, timid, 0.25)[0] == vme_at_me(y, shouty, 0.25)[0]


def test_a_genuinely_better_model_still_wins_after_matching():
    # Perfect ranking versus a muddled one. Matching thresholds must not erase
    # a real difference, only a cosmetic one.
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    good = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    muddled = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.4, 0.6, 0.7])
    assert vme_at_me(y, good, 0.0)[0] < vme_at_me(y, muddled, 0.0)[0]


def test_the_budget_is_respected():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    prob = np.array([0.1, 0.45, 0.5, 0.55, 0.2, 0.6, 0.7, 0.8])
    for target in (0.0, 0.25, 0.5):
        _, threshold = vme_at_me(y, prob, target)
        _, me = errors_at(y, prob, threshold)
        assert me <= target + 1e-9


def test_a_tighter_budget_never_lowers_vme():
    # Fewer false alarms can only cost you missed resistance, never save you any.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    prob = rng.random(60)
    vmes = [vme_at_me(y, prob, t)[0] for t in (0.0, 0.1, 0.3, 0.6)]
    assert vmes == sorted(vmes, reverse=True)


def test_a_one_class_fold_reports_nothing_rather_than_zero():
    # A fold with no susceptible isolates has no false-alarm rate. Returning 0
    # would quietly read as "perfect".
    y = np.ones(5, dtype=int)
    assert np.isnan(vme_at_me(y, np.linspace(0, 1, 5), 0.1)[0])
    assert np.isnan(errors_at(y, np.linspace(0, 1, 5), 0.5)[0])
