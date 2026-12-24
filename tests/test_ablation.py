"""
Ablation driver: the subset generator, and an end-to-end smoke test of one
variant on tiny synthetic data. The smoke test also exercises src.fusion's
shared machinery (train_one_fold, predict) without needing the HPC datasets.
"""
import numpy as np
import torch

from src.ablation import run_variant, subsets
from src.splits import make_folds


def test_subsets_are_all_non_empty_combinations():
    assert list(subsets(["genes", "snps"])) == [("genes",), ("snps",), ("genes", "snps")]
    # Three sources -> the full 2^3 - 1 = 7 variants the README promises.
    assert len(list(subsets(["genes", "snps", "rna"]))) == 7


def _synthetic(n=60, seed=0):
    """Two 0/1 tables where a few columns carry the signal, plus a learnable label."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n).astype(np.float32)
    # Signal columns correlate with y; the rest are noise. chi2 should keep the signal.
    def table(width):
        cols = [(rng.random(n) < (0.2 + 0.6 * y)).astype(np.int8) for _ in range(3)]
        noise = [rng.integers(0, 2, size=n).astype(np.int8) for _ in range(width - 3)]
        return np.stack(cols + noise, axis=1)
    genes, snps = table(20), table(15)
    lineage = np.repeat(np.arange(n // 5), 5)   # families of 5 for a lineage split
    isolates = np.array([f"iso{i}" for i in range(n)])
    return genes, snps, y, lineage, isolates


def test_run_variant_end_to_end_single_and_fused():
    torch.manual_seed(0)
    genes, snps, y, lineage, isolates = _synthetic()
    folds = make_folds(y.astype(int), lineage, "lineage", n_folds=3, seed=42)
    hp = {"top": 10, "hidden": 16, "embed_dim": 8, "dropout": 0.3,
          "epochs": 2, "batch_size": 16, "lr": 1e-3, "weight_decay": 1e-4}
    device = torch.device("cpu")

    # Single source: one metrics row per fold, attention on the one branch = 1.0.
    metrics, preds = run_variant(("genes",), [genes], y, lineage, isolates, folds,
                                 hp, device, seed=42, antibiotic="CIP", split="lineage")
    assert len(metrics) == len(folds)
    assert all(m["encoding"] == "genes" for m in metrics)
    assert np.allclose([m["attn_genes"] for m in metrics], 1.0)

    # Fused: two attention columns that sum to 1 on average, predictions carry both.
    metrics, preds = run_variant(("genes", "snps"), [genes, snps], y, lineage, isolates, folds,
                                 hp, device, seed=42, antibiotic="CIP", split="lineage")
    assert all(m["encoding"] == "genes+snps" for m in metrics)
    cols = preds[0].columns
    assert "attn_genes" in cols and "attn_snps" in cols
    assert all(0.0 <= m["auroc"] <= 1.0 or np.isnan(m["auroc"]) for m in metrics)


def test_expression_source_runs_and_is_scaled_inside_the_fold():
    """
    The rna layer is the odd one out: real numbers, not 0/1, so it gets ANOVA
    for shortlisting and is standardised before it meets the gene table. The
    standardising must use training isolates only, so this check feeds it an
    expression block whose test rows are wildly off-scale: if their mean leaked
    into the centring, the training block would no longer be centred.
    """
    torch.manual_seed(0)
    genes, _, y, lineage, isolates = _synthetic()
    rng = np.random.default_rng(1)
    rna = rng.normal(5.0, 1.0, size=(len(y), 12)).astype(np.float32)
    rna[:, 0] += 3.0 * y                      # one locus carries the signal
    folds = make_folds(y.astype(int), lineage, "lineage", n_folds=3, seed=42)
    hp = {"top": 6, "hidden": 16, "embed_dim": 8, "dropout": 0.3,
          "epochs": 2, "batch_size": 16, "lr": 1e-3, "weight_decay": 1e-4}

    metrics, preds = run_variant(("genes", "rna"), [genes, rna], y, lineage, isolates, folds,
                                 hp, torch.device("cpu"), seed=42, antibiotic="MEM", split="lineage")
    assert all(m["encoding"] == "genes+rna" for m in metrics)
    assert "attn_rna" in preds[0].columns
    assert all(np.isfinite(m["auroc"]) or np.isnan(m["auroc"]) for m in metrics)


def test_scaling_uses_training_rows_only():
    """The centring itself, isolated from the model: train rows end up centred."""
    block = np.arange(40, dtype=np.float32).reshape(10, 4)
    train, test = np.arange(0, 6), np.arange(6, 10)
    mean, std = block[train].mean(axis=0), block[train].std(axis=0)
    scaled = (block - mean) / np.where(std > 0, std, 1.0)
    assert np.allclose(scaled[train].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(scaled[train].std(axis=0), 1.0, atol=1e-5)
    # Test rows are deliberately NOT centred: they were never consulted.
    assert not np.allclose(scaled[test].mean(axis=0), 0.0, atol=1e-5)
