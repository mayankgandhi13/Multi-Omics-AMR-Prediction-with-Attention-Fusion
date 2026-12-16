"""Baseline model factory and the 0-1 resistance score (incl. the SVM's sigmoid)."""
import numpy as np
import pytest

from src.baselines import make_model, resistance_score


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 80
    y = rng.integers(0, 2, size=n)
    # A couple of informative columns so every model can fit something real.
    X = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    return X, y


@pytest.mark.parametrize("name", ["LR", "SVM", "RF"])
def test_resistance_score_is_a_probability(toy, name):
    X, y = toy
    model = make_model(name, seed=42).fit(X, y)
    prob = resistance_score(model, X)
    assert prob.shape == (len(y),)
    assert np.all((prob >= 0) & (prob <= 1))       # a 0-1 score for every isolate
    assert prob.std() > 0                          # not a constant


def test_svm_score_crosses_half_at_the_boundary(toy):
    # The SVM sigmoid is built so 0.5 lines up with the decision boundary: the
    # sign of (score - 0.5) must match the SVM's own hard prediction.
    X, y = toy
    model = make_model("SVM", seed=42).fit(X, y)
    prob = resistance_score(model, X)
    assert np.array_equal((prob >= 0.5).astype(int), model.predict(X).astype(int))


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        make_model("xgboost", seed=0)
