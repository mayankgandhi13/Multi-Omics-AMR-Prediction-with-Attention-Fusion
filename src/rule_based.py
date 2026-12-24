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

# Which of AMRFinderPlus's drug labels count as evidence against each drug.
# The tool reports a Class (broad, e.g. BETA-LACTAM) and a Subclass (narrow,
# e.g. CEPHALOSPORIN, or a slash-list like AMIKACIN/KANAMYCIN/QUINOLONE/
# TOBRAMYCIN). We split those lists and match the pieces, so aac(6')-Ib-cr
# counts for ciprofloxacin as well as for the aminoglycosides.
#
# Being picky here matters. AMINOGLYCOSIDE alone would convict every isolate
# carrying aph(3'')/strA, which inactivates streptomycin and leaves gentamicin
# untouched: the wrong gene for the wrong drug, like blaming a car theft on
# someone who owns a bicycle lock. Carbapenemases are in for the
# cephalosporins, because an enzyme that chews through carbapenems makes short
# work of cefotaxime too.
DETERMINANTS = {
    "CIP": {"QUINOLONE", "FLUOROQUINOLONE", "CIPROFLOXACIN"},
    "CTX": {"CEPHALOSPORIN", "CEFOTAXIME", "CARBAPENEM"},
    "CTZ": {"CEPHALOSPORIN", "CEFTAZIDIME", "CARBAPENEM"},
    "GEN": {"GENTAMICIN"},
}

# Hits that say nothing about whether *this* isolate is resistant:
#
# EFFLUX / MULTIDRUG  - pumps like acrF and mdtM that every E. coli owns. They
#                       matter only when overexpressed, which a genome sequence
#                       cannot show. Finding one is like finding a kettle in a
#                       kitchen: true, and no evidence of anything.
# blaEC*              - E. coli's own chromosomal AmpC. Present in 100% of the
#                       isolates here, so a rule that counts it calls every
#                       single isolate cephalosporin-resistant.
IGNORED_CLASSES = {"EFFLUX", "MULTIDRUG"}
INTRINSIC_PREFIXES = ("BLAEC",)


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


def _text(row, column):
    """One cell, upper-cased, with AMRFinderPlus's 'NA' placeholder read as blank."""
    value = str(row.get(column, "") or "").strip().upper()
    return "" if value == "NA" else value


def row_drug_words(row):
    """
    The drug words one hit stands for, or nothing if the hit proves nothing.

    Subclass when it is filled in, Class otherwise, split on '/' so a
    slash-list counts for each drug in it.
    """
    if _text(row, "type") != "AMR":                       # virulence and metal-stress hits
        return set()
    cls = _text(row, "class")
    if cls in IGNORED_CLASSES:
        return set()
    symbol = _text(row, "element symbol") or _text(row, "gene symbol")
    if symbol.startswith(INTRINSIC_PREFIXES):
        return set()
    label = _text(row, "subclass") or cls
    return {word for word in label.split("/") if word}


def labels_of(table):
    """Every drug word a report's usable hits mention."""
    if table.empty:
        return set()
    words = set()
    for _, row in table.iterrows():
        words |= row_drug_words(row)
    return words


def determinant_names(table, wanted):
    """The gene / mutation names behind a 'resistant' call, for the audit trail."""
    if table.empty:
        return ""
    names = [str(row.get("element symbol") or row.get("gene symbol", "")).strip()
             for _, row in table.iterrows() if row_drug_words(row) & wanted]
    return ";".join(sorted(set(n for n in names if n)))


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
