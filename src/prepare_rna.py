"""
The transcriptomics layer: Khaledi et al.'s expression matrix -> a model-ready dataset.

    python -m src.prepare_rna

Where the genome layers ask "what tools does this isolate own?", expression asks
"which of them is it actually using right now?". Two isolates can carry the same
efflux pump and only one of them switch it on, and that difference is invisible
to a gene table.

This reads the authors' own processed matrix (GEO GSE123544: raw-ish counts, one
row per locus, one column per isolate) and their CLSI phenotype table, then:

1. lines isolates up between the two files by name,
2. turns counts into log CPM, so a deeply sequenced isolate doesn't look like a
   loudly expressing one (counts per million, then log),
3. drops loci that barely move across isolates: a gene expressed the same
   everywhere can't explain why some isolates are resistant,
4. saves everything in the same format as the other datasets, so
   `python -m src.baselines --dataset rna` just works.

Two honest caveats, both recorded in the saved file:
- This is *Pseudomonas aeruginosa*, not E. coli. Its drugs are ciprofloxacin and
  ceftazidime (shared with the rest of the project), plus tobramycin and
  meropenem. The features are P. aeruginosa loci; nothing here lines up with the
  E. coli tables, so it is a parallel study, not extra rows.
- Lineage families come from the genomes of the same isolates (the gene table
  built by src.prepare_pangenome --cohort khaledi). If that table has not been
  built yet, every isolate becomes its own family, a "lineage" split is then no
  stricter than a random one, and the saved lineage_known flag says so.
  See docs/transcriptomics_cohort.md.
"""
import numpy as np
import pandas as pd

from .data import DATASETS, load_config, load_processed

# The phenotype table's column per drug, using the plain S-vs-R columns
# (isolates called "intermediate" are left out, as elsewhere in this project).
PHENO_COLUMNS = {
    "CIP": "Ciprofloxacin_S-vs-R",
    "CTZ": "Ceftazidim_S-vs-R",
    "TOB": "Tobramycin_S-vs-R",
    "MEM": "Meropenem_S-vs-R",
}
MIN_STD = 0.5          # log2-CPM units: quieter loci than this are dropped


def log_cpm(counts):
    """Counts -> log2 counts per million, so library size doesn't masquerade as expression."""
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1
    return np.log2(counts / totals * 1e6 + 1).astype(np.float32)


def borrow_lineage(cfg, isolates):
    """
    Lineage families for these isolates, taken from their genomes.

    Returns (families, known). If the gene table is not built yet, or does not
    cover every isolate here, each isolate becomes its own family and known is
    False, so a later script can see that a "lineage" split means nothing.
    """
    try:
        genes = load_processed(cfg, "khaledi_genes")
    except (FileNotFoundError, KeyError):
        print("  no gene table yet, so no families: every isolate stands alone")
        return np.arange(len(isolates)), False

    family = dict(zip(genes["isolates"].astype(str), genes["lineage"]))
    missing = [i for i in isolates if i not in family]
    if missing:
        print(f"  {len(missing)} isolates have no genome ({', '.join(missing[:3])}...): "
              "falling back to one family each")
        return np.arange(len(isolates)), False

    lineage = np.array([family[i] for i in isolates])
    sizes = np.bincount(lineage)
    sizes = sizes[sizes > 0]
    print(f"  {len(sizes)} families from the genomes; the biggest holds {sizes.max()} isolates "
          f"({sizes.max() / len(isolates):.0%})")
    return lineage, True


def main():
    cfg = load_config()
    raw = cfg["data_dir"] / "khaledi" / "raw"
    for path in (raw / "expression.xlsx", raw / "phenotypes.txt"):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `bash scripts/get_pseudomonas_data.sh` first.")

    print("Reading the expression matrix...")
    expr = pd.read_excel(raw / "expression.xlsx", index_col=0)
    expr = expr.T                                   # rows = isolates, columns = loci
    print(f"  {expr.shape[0]} isolates x {expr.shape[1]:,} loci")

    print("Reading phenotypes...")
    pheno = pd.read_csv(raw / "phenotypes.txt", sep="\t", index_col=0)

    shared = [i for i in expr.index if i in pheno.index]
    missing = len(expr.index) - len(shared)
    print(f"  {len(shared)} isolates have both expression and labels"
          + (f" ({missing} expression-only, dropped)" if missing else ""))
    expr, pheno = expr.loc[shared], pheno.loc[shared]

    antibiotics = list(PHENO_COLUMNS)
    labels = pheno[[PHENO_COLUMNS[ab] for ab in antibiotics]].to_numpy(np.float32)
    for ab, col in zip(antibiotics, labels.T):
        print(f"  {ab}: {int(np.nansum(col))} resistant / {int((col == 0).sum())} susceptible / "
              f"{int(np.isnan(col).sum())} not used")

    print("Normalising and keeping loci that vary...")
    X = log_cpm(expr.to_numpy(np.float64))
    keep = X.std(axis=0) >= MIN_STD
    X, features = X[:, keep], expr.columns[keep].to_numpy(str)
    print(f"  {X.shape[1]:,} of {len(keep):,} loci vary by at least {MIN_STD} log2-CPM")

    # Families come from the genomes of these same isolates. Expression cannot
    # tell us who is related to whom (two unrelated isolates under the same
    # stress look alike), so we borrow the answer from the gene table and match
    # on isolate name.
    print("Borrowing lineage families from the genomes...")
    lineage, lineage_known = borrow_lineage(cfg, shared)

    out = cfg["data_dir"] / DATASETS["rna"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, labels=labels, lineage=lineage,
                        isolates=np.array(shared, dtype=str), features=features,
                        antibiotics=np.array(antibiotics, dtype=str),
                        organism=np.array("Pseudomonas aeruginosa"),
                        lineage_known=np.array(lineage_known))
    print(f"Saved {out}: {X.shape[0]} isolates x {X.shape[1]:,} loci")


if __name__ == "__main__":
    main()
