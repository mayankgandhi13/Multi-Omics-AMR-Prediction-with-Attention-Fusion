"""The report card: AUROC, MCC, and the clinical VME / ME error rates."""
import numpy as np

from src.metrics import score


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.8, 0.9])
    s = score(y, prob)
    assert np.isclose(s["auroc"], 1.0)
    assert np.isclose(s["mcc"], 1.0)
    assert s["vme"] == 0.0 and s["me"] == 0.0


def test_vme_is_missed_resistance():
    # Three resistant isolates; two scored below threshold -> called susceptible.
    y = np.array([1, 1, 1, 0])
    prob = np.array([0.2, 0.3, 0.9, 0.1])
    s = score(y, prob)
    assert np.isclose(s["vme"], 2 / 3)   # 2 of 3 resistant missed
    assert s["me"] == 0.0                # the one susceptible is correct


def test_me_is_false_resistance():
    y = np.array([0, 0, 0, 1])
    prob = np.array([0.9, 0.8, 0.1, 0.9])
    s = score(y, prob)
    assert np.isclose(s["me"], 2 / 3)    # 2 of 3 susceptible wrongly flagged
    assert s["vme"] == 0.0


def test_auroc_undefined_with_one_class_is_nan():
    y = np.array([1, 1, 1])
    prob = np.array([0.4, 0.6, 0.9])
    s = score(y, prob)
    assert np.isnan(s["auroc"])
    assert np.isnan(s["auprc"])


def test_threshold_is_applied():
    y = np.array([0, 1])
    prob = np.array([0.49, 0.51])
    assert score(y, prob, threshold=0.5)["vme"] == 0.0
    # Raise the bar above 0.51 and the resistant isolate is now missed.
    assert score(y, prob, threshold=0.6)["vme"] == 1.0
