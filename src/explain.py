"""
SHAP explanations: which features drive each prediction, and does the model
recover known AMR biology?

    python -m src.explain --dataset pangenome --shortlist 1000
    python -m src.explain --dataset giessen  --shortlist 1000 --model LR
    python -m src.explain --dataset combined --shortlist 1000 --isolate <isolate_id>

`top_features.py` asks a Random Forest which features it *split on* most. SHAP
goes further: it hands each feature a signed credit for every single prediction,
so we can tell apart "this gene pushes towards resistance" from "this gene pushes
towards susceptible", and read one isolate's verdict feature by feature.

What it writes to results/:
  <dataset>[_top<K>]_shap.csv   global ranking per drug: mean |SHAP| (how much a
                                feature sways predictions), the mean SHAP among
                                isolates that carry it (which way it pushes when
                                present), and how common it is among resistant (in_R)
                                vs susceptible (in_S) isolates.
  <dataset>[_top<K>]_shap.png   a bar chart of the top features per drug (--plot).

If the model learned real biology the top of each list should be familiar:
blaCTX-M for cefotaxime (CTX), aac(3)/aph genes for gentamicin (GEN), gyrA/parC
SNPs for ciprofloxacin (CIP). A list full of anonymous "group_1234" genes or bare
SNP positions is a hint the model leans on lineage markers instead.

Needs a cached dataset (see src.data.DATASETS). giessen is built by src.prepare;
pangenome/snps/combined by src.prepare_pangenome / src.prepare_snps on Explorer.
"""
import argparse

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression

from .data import get_labels, load_config, load_processed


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
    ap.add_argument("--dataset", choices=["giessen", "pangenome", "snps", "combined"], default="pangenome")
    ap.add_argument("--model", choices=["RF", "LR"], default="RF")
    ap.add_argument("--top", type=int, default=15, help="how many features to list per drug")
    ap.add_argument("--shortlist", type=int, default=1000,
                    help="keep the K features most linked to resistance first (chi-squared, as in src.baselines --top)")
    ap.add_argument("--isolate", help="also print a feature-by-feature explanation for this isolate id")
    ap.add_argument("--plot", action="store_true", help="save a bar chart of the top features per drug")
    args = ap.parse_args()

    cfg = load_config()
    data = load_processed(cfg, args.dataset)
    names = feature_names(data)
    isolates_all = data["isolates"]
    X_all = (data["X"] != 0).astype(np.int8)   # SNP codes 1-4 -> 1; gene tables are 0/1 already

    rows, per_isolate = [], []
    for ab in cfg["antibiotics"]:
        y, tested = get_labels(data, ab)
        X, y = X_all[tested], y[tested].astype(int)
        ab_isolates = isolates_all[tested]
        kept = np.arange(len(names))
        if args.shortlist:
            kept = SelectKBest(chi2, k=min(args.shortlist, len(names))).fit(X, y).get_support(indices=True)
            X = X[:, kept]

        model = make_model(args.model, cfg["seed"]).fit(X, y)
        sv = shap_for_resistance(model, X)                 # (isolates, kept features)
        mean_abs = np.abs(sv).mean(axis=0)                 # overall sway of each feature
        # Which way does a feature push *when it is there*? Averaging SHAP over
        # every isolate gets this backwards for rare genes: the many isolates
        # without aac(3)-IId each get a small nudge towards "susceptible", and
        # that crowd outvotes the few carriers who get a big push towards
        # "resistant". So we ask only the carriers.
        present = X == 1
        n_present = present.sum(axis=0)
        when_present = np.where(n_present > 0, (sv * present).sum(axis=0) / np.maximum(n_present, 1), 0.0)

        order = np.argsort(mean_abs)[::-1][:args.top]
        for rank, i in enumerate(order, 1):
            rows.append({
                "antibiotic": ab, "rank": rank,
                "mean_abs_shap": round(float(mean_abs[i]), 4),
                "shap_when_present": round(float(when_present[i]), 4),
                "pushes": "resistant" if when_present[i] >= 0 else "susceptible",
                "in_R": round(float(X[y == 1, i].mean()), 2),
                "in_S": round(float(X[y == 0, i].mean()), 2),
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
                    "value": int(X[s, i]), "feature": str(names[kept[i]])[:120],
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
