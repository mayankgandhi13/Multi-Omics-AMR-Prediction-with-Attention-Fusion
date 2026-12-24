"""
Does the SHAP reader handle a continuous table as well as a yes/no one?

Expression arrived late, and everything upstream of it was written assuming a
feature is either there or not. These tests pin down the two places that had to
learn the difference: how a table is encoded, and how its SHAP values are read
back into a sentence.
"""
import numpy as np
import pytest

shap = pytest.importorskip("shap", reason="SHAP lives in the container, not on a laptop")
from src.explain import encode, summarise   # noqa: E402  (after the skip)


def test_yes_no_tables_collapse_to_ones_and_zeros():
    # SNP codes run 1-4 for A/G/C/T. For "which features matter" we only care
    # that something changed, not which letter it changed to.
    X = np.array([[0, 1, 4], [3, 0, 2]])
    assert encode(X, expression=False).tolist() == [[0, 1, 1], [1, 0, 1]]


def test_expression_is_z_scored_so_units_stop_mattering():
    # Two loci with wildly different scales but the same shape. After scaling
    # they should look identical, which is the whole point.
    quiet = np.array([8.0, 9.0, 10.0, 11.0])
    loud = quiet * 100
    out = encode(np.column_stack([quiet, loud]), expression=True)
    assert np.allclose(out[:, 0], out[:, 1])
    assert np.allclose(out.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(out.std(axis=0), 1, atol=1e-5)


def test_a_flat_locus_does_not_blow_up():
    # Every isolate the same: std is zero, and dividing by it would give NaNs
    # that quietly poison the ranking downstream.
    out = encode(np.full((5, 1), 3.0), expression=True)
    assert np.isfinite(out).all()


def test_turning_a_locus_up_can_push_either_way():
    # Locus 0: the higher it goes, the harder SHAP pushes towards resistant.
    # Locus 1: the same pattern in reverse. The sign is what we read off.
    value = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    X = np.column_stack([value, value])
    sv = np.column_stack([value * 0.1, value * -0.1])
    y = np.array([0, 0, 1, 1, 1])

    _, effect, _, _ = summarise(sv, X, y, expression=True)
    assert effect[0] == pytest.approx(1.0)
    assert effect[1] == pytest.approx(-1.0)


def test_a_rare_gene_is_judged_by_its_carriers_only():
    # One isolate in ten carries the gene, and it gets a big shove towards
    # resistant; the nine without each get a smaller shove the other way, and
    # nine small shoves outweigh one big one. Averaging over everyone would call
    # this gene protective, which is backwards.
    X = np.zeros((10, 1), dtype=np.int8)
    X[0, 0] = 1
    sv = np.full((10, 1), -0.2)
    sv[0, 0] = 0.9
    y = np.array([1] + [0] * 9)

    _, effect, mean_R, mean_S = summarise(sv, X, y, expression=False)
    assert effect[0] == pytest.approx(0.9)
    assert sv.mean() < 0          # the trap we are avoiding
    assert mean_R[0] == 1.0 and mean_S[0] == 0.0


def test_means_report_group_levels_for_expression():
    # mean_R / mean_S are carriage fractions for a gene table, but plain group
    # means for expression. Resistant isolates here sit higher.
    X = np.array([[2.0], [2.0], [-1.0], [-1.0]])
    sv = np.zeros_like(X)
    y = np.array([1, 1, 0, 0])
    _, _, mean_R, mean_S = summarise(sv, X, y, expression=True)
    assert mean_R[0] == pytest.approx(2.0)
    assert mean_S[0] == pytest.approx(-1.0)
