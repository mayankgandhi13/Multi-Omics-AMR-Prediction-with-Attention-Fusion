"""
SHAP explanations: which features drive each prediction, and does the model
recover known AMR biology?

    python -m src.explain --dataset pangenome --shortlist 1000
    python -m src.explain --dataset giessen  --shortlist 1000 --model LR
    python -m src.explain --dataset combined --shortlist 1000 --isolate <isolate_id>
    python -m src.explain --dataset rna      --shortlist 1000       # P. aeruginosa

`top_features.py` asks a Random Forest which features it *split on* most. SHAP
goes further: it hands each feature a signed credit for every single prediction,
so we can tell apart "this gene pushes towards resistance" from "this gene pushes
towards susceptible", and read one isolate's verdict feature by feature.

What it writes to results/:
  <dataset>[_top<K>]_shap.csv   global ranking per drug: mean |SHAP| (how much a
                                feature sways predictions), an `effect` saying which
                                way it pushes, and the typical value among resistant
                                (mean_R) vs susceptible (mean_S) isolates.

Two kinds of table need two readings of those last three columns:

  genes / SNPs (0 or 1)   effect = mean SHAP among the isolates that carry it, so
                          "which way does having it push?". mean_R / mean_S are the
                          fractions of each group that carry it.
  expression (continuous) effect = the correlation between a locus's level and its
                          SHAP value, so "does turning it up push towards resistant?".
                          mean_R / mean_S are mean z-scored levels.

Either way `pushes` reads the sign: resistant means carrying it, or turning it up,
argues for resistance.
  <dataset>[_top<K>]_shap.png   a bar chart of the top features per drug (--plot).

If the model learned real biology the top of each list should be familiar.
In E. coli: blaCTX-M for cefotaxime (CTX), aac(3)/aph genes for gentamicin (GEN),
gyrA/parC SNPs for ciprofloxacin (CIP). In P. aeruginosa the expected names differ,
and for meropenem in particular the story is usually regulatory rather than acquired:
oprD shut down, or mexAB-oprM / ampC turned up. A list full of anonymous "group_1234"
genes or bare SNP positions is a hint the model leans on lineage markers instead.

Needs a cached dataset (see src.data.DATASETS). giessen is built by src.prepare;
the gene and SNP tables by src.prepare_pangenome / src.prepare_snps; rna by
src.prepare_rna. The drugs come from the dataset itself, so this runs on either
cohort without being told which one it is looking at.
"""
import argparse

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from sklearn.linear_model import LogisticRegression

from .data import DATASETS, get_labels, load_config, load_processed


# Expression is the one table that isn't a yes/no: it is a continuous level, so
# it needs a different question-asker (ANOVA F rather than chi-squared), a scale,
# and a different reading of the answer.
EXPRESSION = {"rna"}


def encode(X, expression):
    """
    Put a table on the footing SHAP expects.

    Yes/no tables (genes, SNP codes 1-4) collapse to 0/1. Expression is z-scored
    instead, so a locus that swings between 8 and 9 isn't drowned out by one that
    swings between 0 and 900 purely because of its units.
    """
    if not expression:
        return (X != 0).astype(np.int8)
    X = X.astype(np.float32)
    mean, std = X.mean(axis=0), X.std(axis=0)
    return (X - mean) / np.where(std > 0, std, 1.0)


def summarise(sv, X, y, expression):
    """
    Per feature: how much it sways predictions, which way, and its typical value
    in each group. See the module docstring for how to read `effect`.
    """
    mean_abs = np.abs(sv).mean(axis=0)
    if expression:
        # The slope of a SHAP dependence plot, in miniature: does a higher level
        # come with a push towards resistant? Correlation gets the sign right
        # without pretending the relationship is a straight line.
        spread = X.std(axis=0) * sv.std(axis=0)
        centred = (X - X.mean(axis=0)) * (sv - sv.mean(axis=0))
        effect = np.where(spread > 0, centred.mean(axis=0) / np.where(spread > 0, spread, 1.0), 0.0)
    else:
        # Which way does a feature push *when it is there*? Averaging SHAP over
        # every isolate gets this backwards for rare genes: the many isolates
        # without aac(3)-IId each get a small nudge towards "susceptible", and
        # that crowd outvotes the few carriers who get a big push towards
        # "resistant". So we ask only the carriers.
        present = X == 1
        n_present = present.sum(axis=0)
        effect = np.where(n_present > 0, (sv * present).sum(axis=0) / np.maximum(n_present, 1), 0.0)
    return mean_abs, effect, X[y == 1].mean(axis=0), X[y == 0].mean(axis=0)


def feature_names(data):
    """Gene names (pangenome/snps/combined) or SNP positions (giessen)."""
    return data["features"] if "features" in data else data["positions"]


def make_model(name, seed):
    # Same two linear/forest models as the baselines, with the same rare-class
    # up-weighting, so SHAP explains a model we have already scored.
    if name == "RF":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                      n_jobs=-1, random_state=seed)
    if name == "LR":
        return LogisticRegression(max_iter=5000, class_weight="balanced")
    raise ValueError(f"Unknown model {name!r}: use 'RF' or 'LR'.")


def shap_for_resistance(model, X):
    """
    Signed SHAP values for the "resistant" class: array (isolates x features).

    SHAP's output shape has drifted across versions and across model types, so
    we normalise everything to one 2D array pointing at class 1 (resistant).
    """
    if isinstance(model, RandomForestClassifier):
        # "interventional": credit is measured against 100 reference isolates.
        # The default "path-dependent" shortcut gave nonsense on the SNP table
        # (SHAP values summing to 2-85 for a probability between 0 and 1, on
        # most isolates); this way is exact there and only ~6 min per drug.
        background = shap.sample(X, 100, random_state=0)
        explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional",
                                       model_output="probability")
        values = explainer.shap_values(X)
        values = np.asarray(values)
        if values.ndim == 3:        # (isolates, features, classes)
            return values[:, :, 1]
        if isinstance(values, list):  # [class0, class1]
            return np.asarray(values[1])
        return values               # already (isolates, features)
    # LogisticRegression is linear: one signed value per feature, no class axis.
    explainer = shap.LinearExplainer(model, X)
    values = np.asarray(explainer.shap_values(X))
    return values[:, :, 1] if values.ndim == 3 else values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="pangenome")
    ap.add_argument("--model", choices=["RF", "LR"], default="RF")
    ap.add_argument("--top", type=int, default=15, help="how many features to list per drug")
    ap.add_argument("--shortlist", type=int, default=1000,
                    help="keep the K features most linked to resistance first (chi-squared, or ANOVA F for expression, as in src.baselines --top)")
    ap.add_argument("--isolate", help="also print a feature-by-feature explanation for this isolate id")
    ap.add_argument("--plot", action="store_true", help="save a bar chart of the top features per drug")
    args = ap.parse_args()

    cfg = load_config()
    data = load_processed(cfg, args.dataset)
    names = feature_names(data)
    isolates_all = data["isolates"]
    expression = args.dataset in EXPRESSION
    X_all = encode(data["X"], expression)
    # The drugs are a fact about the dataset, not about us: E. coli was tested
    # against CIP/CTX/CTZ/GEN, P. aeruginosa against CIP/CTZ/TOB/MEM.
    drugs = [str(a) for a in data["antibiotics"]]
    print(f"{args.dataset}: {X_all.shape[0]} isolates x {X_all.shape[1]} features, drugs {', '.join(drugs)}\n", flush=True)

    rows, per_isolate = [], []
    for ab in drugs:
        y, tested = get_labels(data, ab)
        X, y = X_all[tested], y[tested].astype(int)
        ab_isolates = isolates_all[tested]
        kept = np.arange(len(names))
        if args.shortlist:
            # chi-squared wants counts; a z-scored expression table has negatives
            # in it, so continuous data gets ANOVA F instead.
            judge = f_classif if expression else chi2
            kept = SelectKBest(judge, k=min(args.shortlist, len(names))).fit(X, y).get_support(indices=True)
            X = X[:, kept]

        model = make_model(args.model, cfg["seed"]).fit(X, y)
        sv = shap_for_resistance(model, X)                 # (isolates, kept features)
        mean_abs, effect, mean_R, mean_S = summarise(sv, X, y, expression)

        order = np.argsort(mean_abs)[::-1][:args.top]
        for rank, i in enumerate(order, 1):
            rows.append({
                "antibiotic": ab, "rank": rank,
                "mean_abs_shap": round(float(mean_abs[i]), 4),
                "effect": round(float(effect[i]), 4),
                "pushes": "resistant" if effect[i] >= 0 else "susceptible",
                "mean_R": round(float(mean_R[i]), 2),
                "mean_S": round(float(mean_S[i]), 2),
                "feature": str(names[kept[i]])[:120],
            })
        print(pd.DataFrame([r for r in rows if r["antibiotic"] == ab]).to_string(index=False), "\n", flush=True)

        if args.isolate is not None and args.isolate in set(ab_isolates):
            s = int(np.where(ab_isolates == args.isolate)[0][0])
            local = np.argsort(np.abs(sv[s]))[::-1][:args.top]
            for rank, i in enumerate(local, 1):
                per_isolate.append({
                    "antibiotic": ab, "isolate": args.isolate, "rank": rank,
                    "shap": round(float(sv[s, i]), 4),
                    "pushes": "resistant" if sv[s, i] >= 0 else "susceptible",
                    "value": round(float(X[s, i]), 3), "feature": str(names[kept[i]])[:120],
                })

    tag = f"{args.dataset}_top{args.shortlist}" if args.shortlist else args.dataset
    out = cfg["results_dir"] / f"{tag}_shap.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")

    if per_isolate:
        iso_out = cfg["results_dir"] / f"{tag}_shap_{args.isolate}.csv"
        pd.DataFrame(per_isolate).to_csv(iso_out, index=False)
        print(pd.DataFrame(per_isolate).to_string(index=False))
        print(f"Saved {iso_out}")

    if args.plot:
        _save_plot(pd.DataFrame(rows), cfg["results_dir"] / f"{tag}_shap.png", args.model, args.dataset)


def _save_plot(df, path, model, dataset):
    import matplotlib
    matplotlib.use("Agg")   # no display on a headless node
    import matplotlib.pyplot as plt

    drugs = list(dict.fromkeys(df["antibiotic"]))
    fig, axes = plt.subplots(1, len(drugs), figsize=(5 * len(drugs), 6), squeeze=False)
    for ax, ab in zip(axes[0], drugs):
        d = df[df["antibiotic"] == ab].iloc[::-1]   # most important on top
        colors = ["#c0392b" if p == "resistant" else "#2980b9" for p in d["pushes"]]
        ax.barh(d["feature"], d["mean_abs_shap"], color=colors)
        ax.set_title(ab)
        ax.set_xlabel("mean |SHAP|")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"{model} on {dataset}: top features (red pushes resistant, blue susceptible)")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
