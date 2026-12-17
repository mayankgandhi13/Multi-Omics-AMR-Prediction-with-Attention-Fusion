"""
The rule-based baseline: just look the resistance genes up in the book.

    python -m src.rule_based

AMRFinderPlus has already read every assembly and listed the known resistance
genes and mutations it recognised (slurm/amrfinder.sbatch). Here we turn those
lists into predictions with one blunt rule per drug:

    carries a determinant known to hit this drug  ->  resistant
    carries none                                  ->  susceptible

No training, no folds, no feature selection. This is the yardstick every model
in the project has to clear: a clinical microbiologist with a reference book
would do exactly this, in minutes, with no machine learning at all. If the
fancy attention network can't beat the book, the book wins.

Scored on the same isolates and labels as the ML models (the ones in the
pangenome dataset), with the same report card, so the rows sit next to the
others in results/summary.csv. One difference to keep in mind when reading
them: the ML numbers are averages over held-out folds, while this one is
scored on every labelled isolate at once. The rule never saw the labels, so
it cannot overfit them, but it also gets no fold-to-fold error bars.

Writes results/rule_based/<antibiotic>_metrics.csv and _predictions.csv.
"""
import argparse

import numpy as np
import pandas as pd

from .data import get_labels, load_config, load_processed
from .metrics import score

# Which of AMRFinderPlus's drug classes count as evidence against each drug.
# The tool reports a Class (broad, e.g. BETA-LACTAM) and a Subclass (narrow,
# e.g. CEPHALOSPORIN); we match on whichever is more specific and present.
#
# Being picky here matters. AMINOGLYCOSIDE alone would convict every isolate
# carrying aph(3'')/strA, which inactivates streptomycin and leaves gentamicin
# untouched: the wrong gene for the wrong drug, like blaming a car theft on
# someone who owns a bicycle lock.
DETERMINANTS = {
    "CIP": {"QUINOLONE", "FLUOROQUINOLONE", "CIPROFLOXACIN"},
    "CTX": {"CEPHALOSPORIN", "CEFOTAXIME", "CEPHALOSPORIN/CEPHAMYCIN", "EXTENDED-SPECTRUM CEPHALOSPORIN"},
    "CTZ": {"CEPHALOSPORIN", "CEFTAZIDIME", "CEPHALOSPORIN/CEPHAMYCIN", "EXTENDED-SPECTRUM CEPHALOSPORIN"},
    "GEN": {"GENTAMICIN", "AMINOGLYCOSIDE/GENTAMICIN", "GENTAMICIN/KANAMYCIN/TOBRAMYCIN",
            "AMIKACIN/GENTAMICIN/KANAMYCIN/TOBRAMYCIN", "GENTAMICIN/TOBRAMYCIN"},
}


def read_hits(folder, isolates):
    """
    Read one AMRFinderPlus report per isolate.

    Returns {isolate: DataFrame of hits} and the list of isolates with no report
    (an assembly that failed QC, say), so a missing file is never silently read
    as "no resistance genes" - absence of evidence is not evidence of absence.
    """
    hits, missing = {}, []
    for iso in isolates:
        path = folder / f"{iso}.tsv"
        if not path.exists():
            missing.append(iso)
            continue
        table = pd.read_csv(path, sep="\t", dtype=str).fillna("")
        table.columns = [c.strip().lower() for c in table.columns]
        hits[iso] = table
    return hits, missing


def labels_of(table):
    """Every drug-class label a report mentions, upper-cased (Subclass if given, else Class)."""
    if table.empty:
        return set()
    cls = table.get("class", pd.Series(dtype=str))
    sub = table.get("subclass", pd.Series(dtype=str))
    both = [s if s else c for c, s in zip(cls, sub)]
    return {str(x).strip().upper() for x in both if str(x).strip()}


def determinant_names(table, wanted):
    """The gene / mutation names behind a 'resistant' call, for the audit trail."""
    if table.empty:
        return ""
    col = "element symbol" if "element symbol" in table.columns else "gene symbol"
    names = [row[col] for _, row in table.iterrows()
             if (str(row.get("subclass") or row.get("class", "")).strip().upper() in wanted)]
    return ";".join(sorted(set(names)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="pangenome", help="whose isolates and labels to score against")
    args = ap.parse_args()

    cfg = load_config()
    data = load_processed(cfg, args.dataset)
    folder = cfg["data_dir"] / "moradigaravand" / "amrfinder"
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found. Run slurm/amrfinder.sbatch on Explorer first.")

    hits, missing = read_hits(folder, list(data["isolates"]))
    print(f"Read {len(hits)} AMRFinderPlus reports; {len(missing)} isolates have none and are skipped.")
    if missing[:5]:
        print("  e.g.", ", ".join(missing[:5]))

    out = cfg["results_dir"] / "rule_based"
    out.mkdir(parents=True, exist_ok=True)
    found = {iso: labels_of(t) for iso, t in hits.items()}

    for ab in cfg["antibiotics"]:
        wanted = DETERMINANTS[ab]
        y, tested = get_labels(data, ab)
        keep = [i for i, iso in enumerate(data["isolates"]) if tested[i] and iso in hits]
        isolates = data["isolates"][keep]
        y_true = y[keep].astype(int)
        pred = np.array([bool(found[iso] & wanted) for iso in isolates], dtype=int)

        tags = {"dataset": "rule_based", "antibiotic": ab, "split": "all",
                "model": "AMRFinderPlus", "encoding": "known determinants", "fold": 0}
        metrics = {**tags, **score(y_true, pred.astype(float)), "n_isolates": len(y_true),
                   "n_called_R": int(pred.sum())}
        pd.DataFrame([metrics]).to_csv(out / f"{ab}_metrics.csv", index=False)
        pd.DataFrame({**tags, "isolate": isolates, "y_true": y_true, "prob": pred.astype(float),
                      "determinants": [determinant_names(hits[iso], wanted) for iso in isolates]}
                     ).to_csv(out / f"{ab}_predictions.csv", index=False)
        print(f"{ab}: {len(y_true)} isolates, called R {pred.sum()} / truly R {y_true.sum()} | "
              f"MCC {metrics['mcc']:.3f}  VME {metrics['vme']:.3f}  ME {metrics['me']:.3f}", flush=True)

    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
