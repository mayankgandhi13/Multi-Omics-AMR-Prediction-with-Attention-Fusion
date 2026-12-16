"""Encodings: label -> one-hot, and FCGR image building."""
import numpy as np

from src.encoding import A, C, G, N, T, fcgr, fcgr_one, one_hot


def test_one_hot_shape_and_values():
    # Two isolates, three positions. Codes: N=0, A=1, G=2, C=3, T=4.
    X = np.array([[A, G, N],
                  [C, N, T]], dtype=np.int8)
    oh = one_hot(X).toarray()
    # Four blocks (A, G, C, T) of 3 positions each -> 12 columns.
    assert oh.shape == (2, 12)
    # N stays all-off: every switch for position 2 of isolate 0 is 0.
    assert oh[0, [2, 5, 8, 11]].sum() == 0
    # Isolate 0 position 0 is A -> only the A-block switch is on.
    assert oh[0, 0] == 1 and oh[0, 3] == 0 and oh[0, 6] == 0 and oh[0, 9] == 0


def test_one_hot_exactly_one_switch_per_non_reference_base():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, size=(20, 7)).astype(np.int8)
    oh = one_hot(X).toarray().reshape(20, 4, 7)
    on = oh.sum(axis=1)              # switches lit per (isolate, position)
    assert np.all(on[X == N] == 0)  # reference -> all off
    assert np.all(on[X != N] == 1)  # any real base -> exactly one on


def test_fcgr_one_counts_sum_to_number_of_valid_words():
    k = 3
    seq = np.array([A, C, G, T, A, C], dtype=np.int8)   # no N, so every word counts
    img = fcgr_one(seq, k)
    assert img.shape == (2 ** k, 2 ** k)
    assert img.sum() == len(seq) - k + 1


def test_fcgr_one_skips_words_containing_n():
    k = 2
    clean = fcgr_one(np.array([A, C, G, T], dtype=np.int8), k).sum()
    withn = fcgr_one(np.array([A, N, G, T], dtype=np.int8), k).sum()
    assert clean == 3           # 3 two-letter words
    assert withn == 1           # only the final G,T word avoids the N


def test_fcgr_batch_shape_and_mean_normalisation():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 5, size=(5, 50)).astype(np.int8)
    k = 4
    imgs = fcgr(X, k)
    assert imgs.shape == (5, 1, 2 ** k, 2 ** k)
    # Scaled so the mean cell is 1.0 (1.0 = "as often as average").
    assert np.allclose(imgs.mean(axis=(2, 3)).ravel(), 1.0, atol=1e-4)
