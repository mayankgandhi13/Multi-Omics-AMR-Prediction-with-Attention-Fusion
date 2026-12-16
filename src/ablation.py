"""
The ablation study: does each omics layer pull its weight?

    python -m src.ablation --antibiotic CIP --split lineage
    python -m src.ablation --antibiotic GEN --split lineage --sources genes snps

Trains the attention-fusion model on every non-empty combination of the chosen
data sources and scores them on the same folds, so the rows line up. With the
two sources available today (pangenome genes, SNPs vs K-12) that is three
variants; add a transcriptomics source and it becomes the full seven the README
promises (2^n - 1 subsets of n sources), with no code change here.

  genes            pangenome only
  snps             SNPs only
  genes+snps       both, fused by attention
  (+ rna ...)      slots in automatically once a "rna" dataset exists

A single-source variant is the same network with one branch: the attention
layer has nothing to weigh (weight = 1.0), so it reduces to a plain MLP on that
source. That keeps every row strictly comparable, fused or not.

Reuses the shortlist-inside-the-fold + 90/10 training scheme from src.fusion, so
these numbers sit beside `src.fusion` and `src.baselines --dataset combined`.

Writes, under results/ablation/:
  <antibiotic>_<split>_<combo>_{metrics,predictions}.csv   per variant
  <antibiotic>_<split>_ablation.csv                        all variants, side by side

Needs the pangenome/snps datasets (built by src.prepare_pangenome /
src.prepare_snps on Explorer). Smoke-test the code path without them with
--epochs 2 on tiny inputs; see tests/test_ablation.py.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import SelectKBest, chi2

from .data import get_labels, load_config, load_processed
from .metrics import score
from .models import AttentionFusion
from .splits import make_folds
from .train_cnn import pick_device, predict, train_one_fold

# Each source: which cached dataset it comes from, and how to turn its matrix
# into the model's input. "rna" is left commented as the template for the
# transcriptomics branch (needs a cached "rna" dataset keyed the same way; add
# it to src.data.DATASETS first).
SOURCES = {
    "genes": ("pangenome", lambda X: X.astype(np.int8)),            # already 0/1
    "snps": ("snps", lambda X: (X != 0).astype(np.int8)),           # "differs from K-12 here?"
    # "rna": ("rna", lambda X: X.astype(np.float32)),               # normalised expression
}


def load_sources(cfg, names):
    """Load each source's input table and assert every source lists the same isolates."""
    loaded = {name: load_processed(cfg, SOURCES[name][0]) for name in names}
    ref_isolates = loaded[names[0]]["isolates"]
    for name, d in loaded.items():
        assert np.array_equal(d["isolates"], ref_isolates), \
            f"source {name!r} lists different isolates than {names[0]!r}; they must align row for row"
    return {name: SOURCES[name][1](loaded[name]["X"]) for name in names}, loaded[names[0]]


def subsets(names):
    """Every non-empty combination of `names`, smallest first (singles, then pairs...)."""
    for r in range(1, len(names) + 1):
        yield from itertools.combinations(names, r)


def run_variant(combo, tables, y, lineage, isolates, folds, hp, device, seed, antibiotic, split):
    """Train + score one source combination across all folds. Returns (metrics, predictions)."""
    metrics, predictions = [], []
    for fold, (train, test) in enumerate(folds):
        # Shortlist each source on its own (training isolates only) so neither
        # can crowd the other out, exactly as src.fusion does.
        kept = [SelectKBest(chi2, k=min(hp["top"], t.shape[1])).fit(t[train], y[train]).get_support(indices=True)
                for t in tables]
        X = np.hstack([t[:, k] for t, k in zip(tables, kept)]).astype(np.float32)
        sizes = [len(k) for k in kept]

        make_model = lambda: AttentionFusion(sizes, hp["hidden"], hp["embed_dim"], hp["dropout"])
        model = train_one_fold(make_model, X[train], y[train], hp, device, seed)

        prob = predict(model, X[test], device)
        with torch.no_grad():
            model(torch.from_numpy(X[test]).to(device))
        weights = model.last_weights.cpu().numpy()

        tags = {"dataset": "ablation", "antibiotic": antibiotic, "split": split,
                "model": "AttnFusion", "encoding": "+".join(combo), "fold": fold}
        attn = {f"attn_{s}": weights[:, i] for i, s in enumerate(combo)}
        metrics.append({**tags, **score(y[test], prob), **{k: v.mean() for k, v in attn.items()}})
        predictions.append(pd.DataFrame({**tags, "isolate": isolates[test], "y_true": y[test].astype(int),
                                         "prob": prob, **attn}))
        aw = "  ".join(f"{s} {weights[:, i].mean():.2f}" for i, s in enumerate(combo))
        print(f"{antibiotic} {split:7s} {'+'.join(combo):12s} fold {fold}: "
              f"AUROC {metrics[-1]['auroc']:.3f}  MCC {metrics[-1]['mcc']:.3f}  [{aw}]", flush=True)
    return metrics, predictions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--antibiotic", required=True)
    ap.add_argument("--split", choices=["random", "lineage"], default="lineage")
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES),
                    help="which data sources to ablate over (default: all available)")
    ap.add_argument("--epochs", type=int, help="override config.yaml (handy for a quick smoke test)")
    args = ap.parse_args()

    cfg = load_config()
    hp = {**cfg["fusion"], **({"epochs": args.epochs} if args.epochs else {})}
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    print(f"Training on {device}; sources: {', '.join(args.sources)}")

    # Load every source and line them up on the same isolates, labels and families.
    loaded, ref = load_sources(cfg, args.sources)
    y, tested = get_labels(ref, args.antibiotic)
    y, isolates, lineage = y[tested].astype(np.float32), ref["isolates"][tested], ref["lineage"][tested]
    folds = make_folds(y.astype(int), lineage, args.split, cfg["n_folds"], cfg["seed"])

    out = cfg["results_dir"] / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    all_metrics, all_predictions = [], []
    for combo in subsets(args.sources):
        tables = [loaded[s][tested] for s in combo]
        metrics, predictions = run_variant(combo, tables, y, lineage, isolates, folds,
                                            hp, device, cfg["seed"], args.antibiotic, args.split)
        all_metrics += metrics
        all_predictions += predictions
        tag = f"{args.antibiotic}_{args.split}_{'+'.join(combo)}"
        pd.DataFrame(metrics).to_csv(out / f"{tag}_metrics.csv", index=False)
        pd.concat(predictions).to_csv(out / f"{tag}_predictions.csv", index=False)

    # One table comparing every variant: mean +/- std AUROC/MCC/VME across folds.
    summary = (pd.DataFrame(all_metrics)
               .groupby("encoding")[["auroc", "auprc", "mcc", "f1", "vme", "me"]]
               .agg(["mean", "std"]))
    combined = out / f"{args.antibiotic}_{args.split}_ablation.csv"
    pd.DataFrame(all_metrics).to_csv(combined, index=False)
    print("\n" + summary.to_string())
    print(f"\nSaved per-fold metrics and {combined}")


if __name__ == "__main__":
    main()
