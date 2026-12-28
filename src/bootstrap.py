"""
Error bars, and whether the gaps in the ablation tables are real.

    python -m src.bootstrap --cohort khaledi --split lineage
    python -m src.bootstrap --cohort khaledi --split lineage --metric auroc

The P. aeruginosa tables are built on 414 isolates, and fewer per drug:
meropenem has 110 susceptible ones. A gap of 0.03 MCC between two variants may
be a finding or may be four isolates landing differently, and nothing in those
tables says which.

Two things happen here.

1. **A confidence interval on each variant.** Resample the isolates, rescore,
   repeat, and report the middle 95% of the answers.
2. **A paired comparison against the best single layer.** This is the one that
   settles arguments. Comparing two intervals and seeing them overlap is a weak
   test; resampling the *same* isolates for both models and looking at the
   spread of the *difference* is a much sharper one, because the two models
   rise and fall together on an easy resample and the difference cancels it out.

Both resample **lineage families, not isolates**. Clonal relatives are near
copies of each other, so drawing isolates independently pretends there is more
information here than there is and produces intervals that are too narrow. The
whole project splits on families; it would be odd to stop now.

Writes results/bootstrap_<cohort>_<split>.csv.
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score

from .data import load_config, load_processed

# Where each cohort's lineage families live, and which variants to compare.
LINEAGE_SOURCE = {"khaledi": "khaledi_genes", "moradigaravand": "pangenome"}
SINGLE_LAYERS = ("genes", "snps", "rna")


def metric_value(y_true, prob, metric):
    """MCC at the usual threshold, or AUROC. NaN when a resample lost a class."""
    if len(np.unique(y_true)) < 2:
        return np.nan
    if metric == "auroc":
        return roc_auc_score(y_true, prob)
    return matthews_corrcoef(y_true, (prob >= 0.5).astype(int))


def family_draws(groups, n_boot, seed):
    """
    n_boot resamples, each one drawing whole lineage families with replacement.

    Yields index arrays into the original rows. A family that gets drawn twice
    contributes all of its isolates twice, which is the point: the unit of
    independence here is the family, not the isolate.
    """
    rng = np.random.default_rng(seed)
    families = np.unique(groups)
    members = {f: np.where(groups == f)[0] for f in families}
    for _ in range(n_boot):
        drawn = rng.choice(families, size=len(families), replace=True)
        yield np.concatenate([members[f] for f in drawn])


def interval(values, lo=2.5, hi=97.5):
    """The middle 95% of a pile of resampled scores, ignoring the failed draws."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    return float(np.percentile(values, lo)), float(np.percentile(values, hi))


def score_with_ci(y_true, prob, groups, metric, n_boot, seed):
    """Point estimate plus a 95% interval for one model."""
    point = metric_value(y_true, prob, metric)
    draws = [metric_value(y_true[i], prob[i], metric)
             for i in family_draws(groups, n_boot, seed)]
    lo, hi = interval(draws)
    return point, lo, hi


def difference_with_ci(y_true, prob_a, prob_b, groups, metric, n_boot, seed):
    """
    How much better is A than B, and could that gap be zero?

    The same resampled isolates score both models, so an easy draw lifts both
    and cancels out. Returns the gap, its interval, and the share of resamples
    where A came out ahead.
    """
    point = metric_value(y_true, prob_a, metric) - metric_value(y_true, prob_b, metric)
    diffs = []
    for i in family_draws(groups, n_boot, seed):
        diffs.append(metric_value(y_true[i], prob_a[i], metric)
                     - metric_value(y_true[i], prob_b[i], metric))
    diffs = np.asarray(diffs, dtype=float)
    clean = diffs[~np.isnan(diffs)]
    lo, hi = interval(diffs)
    wins = float((clean > 0).mean()) if len(clean) else np.nan
    return point, lo, hi, wins


def load_variant(cfg, cohort, antibiotic, split, variant):
    """One ablation variant's pooled held-out predictions, one row per isolate."""
    prefix = "" if cohort == "moradigaravand" else f"{cohort}_"
    path = (cfg["results_dir"] / "ablation" /
            f"{prefix}{antibiotic}_{split}_{variant}_predictions.csv")
    if not path.exists():
        return None
    table = pd.read_csv(path)
    return table.set_index("isolate")[["y_true", "prob"]]


def available_variants(cfg, cohort, antibiotic, split):
    """Every subset of the layers that actually has a predictions file."""
    found = []
    for size in range(1, len(SINGLE_LAYERS) + 1):
        for combo in itertools.combinations(SINGLE_LAYERS, size):
            name = "+".join(combo)
            if load_variant(cfg, cohort, antibiotic, split, name) is not None:
                found.append(name)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="khaledi", choices=sorted(LINEAGE_SOURCE))
    ap.add_argument("--split", default="lineage", choices=["lineage", "random"])
    ap.add_argument("--metric", default="mcc", choices=["mcc", "auroc"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_config()
    data = load_processed(cfg, LINEAGE_SOURCE[args.cohort])
    family_of = dict(zip(data["isolates"].astype(str), data["lineage"]))
    drugs = [str(a) for a in data["antibiotics"]]

    rows, comparisons = [], []
    for ab in drugs:
        variants = available_variants(cfg, args.cohort, ab, args.split)
        if not variants:
            print(f"{ab}: no ablation predictions found, skipping")
            continue
        tables = {v: load_variant(cfg, args.cohort, ab, args.split, v) for v in variants}

        # Every variant was scored on the same isolates; line them up explicitly
        # rather than trusting the row order.
        shared = sorted(set.intersection(*(set(t.index) for t in tables.values())))
        groups = np.array([family_of.get(i, i) for i in shared])
        y_true = tables[variants[0]].loc[shared, "y_true"].to_numpy().astype(int)
        probs = {v: tables[v].loc[shared, "prob"].to_numpy() for v in variants}

        n_fam = len(np.unique(groups))
        print(f"\n=== {ab} ({args.split}): {len(shared)} isolates in {n_fam} families, "
              f"{y_true.sum()} resistant ===", flush=True)

        for v in variants:
            point, lo, hi = score_with_ci(y_true, probs[v], groups, args.metric,
                                          args.n_boot, seed=0)
            rows.append({"antibiotic": ab, "split": args.split, "variant": v,
                         "metric": args.metric, "value": round(point, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                         "n_isolates": len(shared), "n_families": n_fam})
            print(f"  {v:>16}  {point:.3f}  [{lo:.3f}, {hi:.3f}]")

        # The argument worth settling: does the best fused variant actually beat
        # the best single layer, or is the gap inside the noise?
        singles = [v for v in variants if "+" not in v]
        fused = [v for v in variants if "+" in v]
        if not singles or not fused:
            continue
        best_single = max(singles, key=lambda v: metric_value(y_true, probs[v], args.metric))
        best_fused = max(fused, key=lambda v: metric_value(y_true, probs[v], args.metric))
        gap, lo, hi, wins = difference_with_ci(y_true, probs[best_fused], probs[best_single],
                                               groups, args.metric, args.n_boot, seed=0)
        verdict = "real" if lo > 0 else "inside the noise"
        comparisons.append({"antibiotic": ab, "split": args.split,
                            "best_fused": best_fused, "best_single": best_single,
                            "metric": args.metric, "difference": round(gap, 3),
                            "ci_low": round(lo, 3), "ci_high": round(hi, 3),
                            "fused_ahead_in": round(wins, 3), "verdict": verdict})
        print(f"  -> {best_fused} minus {best_single}: {gap:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}], ahead in {wins:.0%} of resamples: {verdict}")

    out = cfg["results_dir"] / f"bootstrap_{args.cohort}_{args.split}_{args.metric}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    if comparisons:
        comp_out = cfg["results_dir"] / f"bootstrap_{args.cohort}_{args.split}_{args.metric}_vs_single.csv"
        pd.DataFrame(comparisons).to_csv(comp_out, index=False)
        print("\n" + pd.DataFrame(comparisons).to_string(index=False))
        print(f"Saved {comp_out}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
