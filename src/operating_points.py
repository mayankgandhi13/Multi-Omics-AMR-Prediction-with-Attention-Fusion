"""
Compare two models at the *same* operating point, not at the same threshold.

    python -m src.operating_points
    python -m src.operating_points --split random --target-me 0.05

Why this exists. The README has been claiming that the attention-fusion model's
one real edge over a Random Forest is VME: it misses fewer resistant isolates.
Both models were read at a threshold of 0.5, and that is not a fair comparison.

A classifier that leans towards shouting "resistant" whenever it is unsure will
always look better on VME and worse on ME, without being a better model at all.
It is the difference between a smoke alarm that is more sensitive and one that
is simply set off more easily: you cannot tell them apart until you turn both
to the same loudness and see which one still catches more fires.

So: pick a false-alarm rate (ME), turn each model's threshold until it hits
that rate, and only then compare VME. If fusion's edge survives, it is real. If
it disappears, the edge was the threshold all along and the README owes a
correction.

Writes results/operating_points.csv.
"""
import argparse

import numpy as np
import pandas as pd

from .data import load_config

# The two models the README compares, and where their per-fold predictions live.
FUSION = ("fusion", "AttnFusion", None)
FOREST = ("combined", "RF", "genes+top1000")


def vme_at_me(y_true, prob, target_me):
    """
    The best VME this model can manage while keeping ME at or below target_me.

    Raising the threshold trades one error for the other: fewer false alarms,
    more missed resistance. So the kindest threshold that still respects the
    false-alarm budget is the lowest one, and that is the one we take.
    Returns NaN if a fold has only one class in it, where neither error means
    anything.
    """
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    if y_true.min() == y_true.max():
        return np.nan, np.nan
    # Every threshold that could change a call, lowest first.
    for t in np.sort(np.unique(prob)):
        pred = (prob >= t).astype(int)
        me = (pred[y_true == 0] == 1).mean()
        if me <= target_me:
            return (pred[y_true == 1] == 0).mean(), float(t)
    # Calling everything susceptible always meets any budget.
    return 1.0, float(prob.max() + 1e-9)


def errors_at(y_true, prob, threshold):
    """Plain VME and ME at one threshold, for the 'as published' rows."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob, dtype=float) >= threshold).astype(int)
    if y_true.min() == y_true.max():
        return np.nan, np.nan
    return (pred[y_true == 1] == 0).mean(), (pred[y_true == 0] == 1).mean()


def load_predictions(cfg, dataset, model, encoding, antibiotic, split):
    """One model's held-out predictions for one drug and split, fold column intact."""
    folder = cfg["results_dir"] / ("fusion" if dataset == "fusion" else "baselines")
    stem = (f"{antibiotic}_{split}" if dataset == "fusion"
            else f"{dataset}_{antibiotic}_{split}_top1000")
    path = folder / f"{stem}_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; has this model been run?")
    table = pd.read_csv(path)
    table = table[table["model"] == model]
    if encoding is not None:
        table = table[table["encoding"] == encoding]
    if table.empty:
        raise ValueError(f"No rows for model={model} encoding={encoding} in {path}")
    return table


def compare(cfg, antibiotic, split, targets):
    """Both models, fold by fold, at 0.5 and then at each matched false-alarm rate."""
    rows = []
    for name, (dataset, model, encoding) in (("fusion", FUSION), ("RF", FOREST)):
        table = load_predictions(cfg, dataset, model, encoding, antibiotic, split)
        for target in targets:
            vmes, mes, thresholds = [], [], []
            for _, fold in table.groupby("fold"):
                if target is None:        # "as published": everyone at 0.5
                    vme, me = errors_at(fold["y_true"], fold["prob"], 0.5)
                    threshold = 0.5
                else:
                    vme, threshold = vme_at_me(fold["y_true"], fold["prob"], target)
                    _, me = errors_at(fold["y_true"], fold["prob"], threshold)
                vmes.append(vme); mes.append(me); thresholds.append(threshold)
            rows.append({
                "antibiotic": antibiotic, "split": split, "model": name,
                "operating_point": "threshold 0.5" if target is None else f"ME <= {target}",
                "vme": round(float(np.nanmean(vmes)), 3),
                "me": round(float(np.nanmean(mes)), 3),
                "mean_threshold": round(float(np.mean(thresholds)), 3),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="lineage", choices=["lineage", "random"])
    ap.add_argument("--target-me", type=float, nargs="*", default=[0.02, 0.05, 0.10],
                    help="false-alarm budgets to hold both models to")
    args = ap.parse_args()

    cfg = load_config()
    targets = [None] + list(args.target_me)
    rows = []
    for ab in cfg["antibiotics"]:
        rows += compare(cfg, ab, args.split, targets)

    table = pd.DataFrame(rows)
    out = cfg["results_dir"] / f"operating_points_{args.split}.csv"
    table.to_csv(out, index=False)

    for point in table["operating_point"].unique():
        block = table[table["operating_point"] == point]
        wide = block.pivot(index="antibiotic", columns="model", values=["vme", "me"])
        print(f"\n--- {point} ---")
        print(wide.round(3).to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
