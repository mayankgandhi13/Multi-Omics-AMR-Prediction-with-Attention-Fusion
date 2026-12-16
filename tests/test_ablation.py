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
