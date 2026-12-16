"""SNP distances, lineage families, and the cross-validation folds."""
import numpy as np

from src.splits import lineage_groups, make_folds, snp_distance


def test_snp_distance_zero_on_diagonal_and_symmetric():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, size=(8, 30)).astype(np.int8)
    d = snp_distance(X)
    assert d.shape == (8, 8)
    assert np.allclose(np.diag(d), 0)
    assert np.allclose(d, d.T)
    assert (d >= -1e-6).all() and (d <= 1 + 1e-6).all()


def test_snp_distance_counts_disagreements():
    # Two isolates differing at exactly one of four positions -> distance 0.25.
    X = np.array([[1, 2, 3, 4],
                  [1, 2, 3, 1]], dtype=np.int8)
    assert np.isclose(snp_distance(X)[0, 1], 0.25)


def test_lineage_groups_puts_identical_isolates_together():
    # Two tight pairs, far apart from each other.
    X = np.array([[1, 1, 1, 1, 1],
                  [1, 1, 1, 1, 1],       # identical to row 0
                  [4, 4, 4, 4, 4],
                  [4, 4, 4, 4, 4]], dtype=np.int8)   # identical to row 2
    fam = lineage_groups(X, max_distance=0.1)
    assert fam[0] == fam[1]
    assert fam[2] == fam[3]
    assert fam[0] != fam[2]


def test_make_folds_random_covers_all_and_is_disjoint():
    y = np.array([0, 1] * 25)
    folds = make_folds(y, groups=None, kind="random", n_folds=5, seed=42)
    assert len(folds) == 5
    test_idx = np.concatenate([te for _, te in folds])
    assert sorted(test_idx) == list(range(len(y)))          # every isolate tested once
    for tr, te in folds:
        assert set(tr).isdisjoint(set(te))                  # train and test never overlap


def test_make_folds_lineage_keeps_families_in_one_fold():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=60)
    groups = np.repeat(np.arange(12), 5)                    # 12 families of 5
    folds = make_folds(y, groups, kind="lineage", n_folds=4, seed=42)
    for tr, te in folds:
        assert set(groups[tr]).isdisjoint(set(groups[te]))  # no family straddles the split
