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
    # P. aeruginosa's two extra drugs.
    "TOB": {"TOBRAMYCIN"},
    "MEM": {"CARBAPENEM", "MEROPENEM"},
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

# Every species carries its own resistance genes from birth. Counting those is
# the fastest way to call an entire cohort resistant, so each cohort names the
# ones it is born with. E. coli has blaEC; P. aeruginosa has rather more, which
# is a large part of why it is such a difficult bug.
#   blaPDC    the chromosomal AmpC cephalosporinase, in every isolate
#   blaOXA-50 family, the intrinsic oxacillinase
#   fosA      intrinsic fosfomycin resistance
#   catB7     intrinsic chloramphenicol acetyltransferase
#   aph(3')-IIb  intrinsic, and hits kanamycin rather than tobramycin
# The run reports how common each determinant is, so these lists can be checked
# against the data rather than taken on faith: see `--prevalence`.
INTRINSIC = {
    "moradigaravand": ("BLAEC",),
    "khaledi": ("BLAPDC", "BLAOXA-50", "FOSA", "CATB7", "APH(3')-IIB"),
}

# Two more judgement calls, both about point mutations and both specific to
# P. aeruginosa. AMRFinderPlus reports what it finds; deciding what a finding
# means is the microbiologist's job, and these are the calls a microbiologist
# would make.
#
# BENIGN_POINTS: regulator substitutions so common in wild-type isolates that
# they are read as natural polymorphisms rather than resistance mutations.
# nalC_G71E turns up in 94% of this cohort, which is a gene that cannot tell
# anyone apart, whatever the catalogue files it under.
#
# LOSS_OF_FUNCTION_ONLY: for these genes resistance comes from the protein
# being *gone*, not from it being slightly different. oprD is a porin, the door
# the carbapenem comes in through; a stop codon or a frameshift shuts the door,
# while a single swapped amino acid usually leaves it working. Counting
# oprD_V359L (39% of isolates, a known polymorphism) as carbapenem resistance
# is the same error as counting an intrinsic gene.
#
# Both lists were chosen from biology and from the prevalence table, without
# looking at a single phenotype label. `--naive` turns them off, so the cost of
# each call is visible rather than asserted.
BENIGN_POINTS = {"NALC_G71E", "NALC_S209R"}
LOSS_OF_FUNCTION_ONLY = ("OPRD",)
# How AMRFinderPlus spells "this protein is broken".
BROKEN = ("TER", "FS")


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


def _is_loss_of_function(symbol):
    """Does this point-mutation name describe a truncated or frameshifted protein?"""
    mutation = symbol.split("_", 1)[1] if "_" in symbol else symbol
    return any(mark in mutation for mark in BROKEN)


def row_drug_words(row, intrinsic=INTRINSIC["moradigaravand"], curated=True):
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
    if symbol.startswith(tuple(intrinsic)):
        return set()
    if curated:
        if symbol in BENIGN_POINTS:
            return set()
        if symbol.startswith(LOSS_OF_FUNCTION_ONLY) and not _is_loss_of_function(symbol):
            return set()
    label = _text(row, "subclass") or cls
    return {word for word in label.split("/") if word}


def labels_of(table, intrinsic=INTRINSIC["moradigaravand"], curated=True):
    """Every drug word a report's usable hits mention."""
    if table.empty:
        return set()
    words = set()
    for _, row in table.iterrows():
        words |= row_drug_words(row, intrinsic, curated)
    return words


def determinant_names(table, wanted, intrinsic=INTRINSIC["moradigaravand"], curated=True):
    """The gene / mutation names behind a 'resistant' call, for the audit trail."""
    if table.empty:
        return ""
    names = [str(row.get("element symbol") or row.get("gene symbol", "")).strip()
             for _, row in table.iterrows() if row_drug_words(row, intrinsic, curated) & wanted]
    return ";".join(sorted(set(n for n in names if n)))


def prevalence(hits, intrinsic, curated=True):
    """
    How many isolates carry each determinant, counting the ones we ignore too.

    A gene in 100% of isolates predicts nothing, whatever the catalogue says it
    does, so this is the check on the INTRINSIC list above: anything near the
    top that is not already on it deserves a second look.
    """
    counts, kept = {}, {}
    for table in hits.values():
        if table.empty:
            continue
        for _, row in table.iterrows():
            name = str(row.get("element symbol") or row.get("gene symbol", "")).strip()
            if not name:
                continue
            counts[name] = counts.get(name, 0) + 1
            if row_drug_words(row, intrinsic, curated):
                kept[name] = kept.get(name, 0) + 1
    rows = [{"determinant": n, "n_isolates": c, "fraction": round(c / max(len(hits), 1), 3),
             "counted": "yes" if kept.get(n) else "no"} for n, c in counts.items()]
    return pd.DataFrame(rows).sort_values("n_isolates", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", default="moradigaravand", choices=sorted(INTRINSIC),
                    help="which study's assemblies and drugs to score")
    ap.add_argument("--dataset", help="whose isolates and labels to score against "
                                      "(default: the cohort's gene table)")
    ap.add_argument("--naive", action="store_true",
                    help="count every determinant AMRFinderPlus reports, benign polymorphisms "
                         "and intact porins included; shows what the curation is worth")
    args = ap.parse_args()
    if args.dataset is None:
        args.dataset = "pangenome" if args.cohort == "moradigaravand" else "khaledi_genes"

    cfg = load_config()
    data = load_processed(cfg, args.dataset)
    intrinsic = INTRINSIC[args.cohort]
    curated = not args.naive
    folder = cfg["data_dir"] / args.cohort / "amrfinder"
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found. Run "
                                f"`COHORT={args.cohort} sbatch slurm/amrfinder.sbatch` on Explorer first.")

    hits, missing = read_hits(folder, list(data["isolates"]))
    print(f"Read {len(hits)} AMRFinderPlus reports; {len(missing)} isolates have none and are skipped.")
    if missing[:5]:
        print("  e.g.", ", ".join(missing[:5]))

    out = cfg["results_dir"] / "rule_based"
    out.mkdir(parents=True, exist_ok=True)
    # One cohort keeps the plain filenames it already has; the other is prefixed.
    prefix = "" if args.cohort == "moradigaravand" else f"{args.cohort}_"
    if args.naive:
        prefix += "naive_"
    found = {iso: labels_of(t, intrinsic, curated) for iso, t in hits.items()}

    table = prevalence(hits, intrinsic, curated)
    table.to_csv(out / f"{prefix}prevalence.csv", index=False)
    print("\nMost common determinants (anything near 1.00 predicts nothing):")
    print(table.head(12).to_string(index=False), "\n", flush=True)

    for ab in [str(a) for a in data["antibiotics"]]:
        wanted = DETERMINANTS[ab]
        y, tested = get_labels(data, ab)
        keep = [i for i, iso in enumerate(data["isolates"]) if tested[i] and iso in hits]
        isolates = data["isolates"][keep]
        y_true = y[keep].astype(int)
        pred = np.array([bool(found[iso] & wanted) for iso in isolates], dtype=int)

        tags = {"dataset": f"{prefix}rule_based", "antibiotic": ab, "split": "all",
                "model": "AMRFinderPlus", "encoding": "known determinants", "fold": 0}
        metrics = {**tags, **score(y_true, pred.astype(float)), "n_isolates": len(y_true),
                   "n_called_R": int(pred.sum())}
        pd.DataFrame([metrics]).to_csv(out / f"{prefix}{ab}_metrics.csv", index=False)
        pd.DataFrame({**tags, "isolate": isolates, "y_true": y_true, "prob": pred.astype(float),
                      "determinants": [determinant_names(hits[iso], wanted, intrinsic, curated)
                                       for iso in isolates]}
                     ).to_csv(out / f"{prefix}{ab}_predictions.csv", index=False)
        print(f"{ab}: {len(y_true)} isolates, called R {pred.sum()} / truly R {y_true.sum()} | "
              f"MCC {metrics['mcc']:.3f}  VME {metrics['vme']:.3f}  ME {metrics['me']:.3f}", flush=True)

    print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
