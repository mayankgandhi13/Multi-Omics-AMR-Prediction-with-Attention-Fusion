"""
Loading data.

Think of this file as the librarian: it knows where every file lives, fetches
it, and hands you a tidy stack. Nothing clever happens here, on purpose.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent

RAW_SNPS = "raw/Giessen_dataset/cip_ctx_ctz_gen_multi_data.csv"
RAW_PHENO = "raw/Giessen_dataset/cip_ctx_ctz_gen_pheno.csv"
PROCESSED = "processed/dataset.npz"

# Every dataset is cached in the same format (X, labels, lineage, isolates,
# antibiotics), so the same training scripts run on any of them.
DATASETS = {
    "giessen": PROCESSED,                                     # Phase 1: SNPs, 809 isolates
    "pangenome": "moradigaravand/processed/pangenome.npz",    # Phase 2: gene table, ~1,900 isolates
    "snps": "moradigaravand/processed/snps.npz",              # Phase 2: SNPs vs K-12, same isolates
    "combined": "moradigaravand/processed/combined.npz",      # Phase 2: genes + SNPs side by side
    # Phase 3: a different cohort *and a different species* (Khaledi et al.'s
    # P. aeruginosa), with all three views; see docs/transcriptomics_cohort.md.
    "rna": "khaledi/processed/rna.npz",                       # expression
    "khaledi_genes": "khaledi/processed/pangenome.npz",       # gene table
    "khaledi_snps": "khaledi/processed/snps.npz",             # SNPs vs PA14
    "khaledi_combined": "khaledi/processed/combined.npz",     # genes + SNPs
}

# A cohort is one study: its own folder, its own drugs, and its own way of
# writing down "resistant" or "susceptible". Everything downstream speaks our
# four-letter drug codes, so the translation happens here and nowhere else.
COHORTS = {
    "moradigaravand": {
        "organism": "Escherichia coli",
        "reference": "K-12 MG1655",
        # Moradigaravand's table spells the verdict out: "R", "S", or "I" for
        # intermediate, which we leave out rather than guess at.
        "phenotypes": ("metadata.csv", "Lane.accession"),
        "verdict": "letters",
        "drugs": {"CIP": "CIP", "CTX": "CTX", "CTZ": "CTZ", "GEN": "GEN"},
    },
    "khaledi": {
        "organism": "Pseudomonas aeruginosa",
        "reference": "PA14",
        # Khaledi's table is already 0/1 per drug, in columns named after the
        # CLSI call. Different drugs, because this is a different bug: no
        # cefotaxime or gentamicin, but tobramycin and meropenem instead.
        "phenotypes": ("raw/phenotypes.txt", None),
        "verdict": "numbers",
        "drugs": {"CIP": "Ciprofloxacin_S-vs-R", "CTZ": "Ceftazidim_S-vs-R",
                  "TOB": "Tobramycin_S-vs-R", "MEM": "Meropenem_S-vs-R"},
    },
}

LETTER_LABEL = {"R": 1.0, "S": 0.0}   # "I" (intermediate) and blanks become NaN: not used


def load_phenotypes(cfg, cohort):
    """
    One cohort's R/S table, as a frame indexed by isolate with our drug codes
    for columns and 1 / 0 / NaN for resistant / susceptible / not usable.

    Both studies record the same thing in different handwriting, so this is the
    one place that has to know which is which.
    """
    spec = COHORTS[cohort]
    path, index_col = spec["phenotypes"]
    table = pd.read_csv(cfg["data_dir"] / cohort / path,
                        sep="\t" if str(path).endswith(".txt") else ",",
                        encoding="utf-8-sig")
    table = table.set_index(index_col or table.columns[0])
    out = pd.DataFrame(index=table.index)
    for drug, column in spec["drugs"].items():
        col = table[column]
        # Which style this cohort writes in is a fact about the study, so we
        # look it up rather than guess from the column. (Guessing from the dtype
        # went quietly wrong: pandas 3 calls a text column "str", not "object",
        # so every R and S was read as an unparseable number and became NaN.)
        out[drug] = col.map(LETTER_LABEL) if spec["verdict"] == "letters" else pd.to_numeric(col, errors="coerce")
    return out


def load_config(path=ROOT / "config.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # $AMR_DATA_DIR lets the HPC point us at /scratch without editing the config.
    cfg["data_dir"] = Path(os.environ.get("AMR_DATA_DIR", ROOT / cfg["data_dir"]))
    cfg["results_dir"] = ROOT / cfg["results_dir"]
    return cfg


def read_raw(cfg):
    """
    Read the original CSVs from Ren et al.

    snps:  one row per isolate, one column per SNP position, already
           label-encoded (0 = no variant, 1=A, 2=G, 3=C, 4=T).
    pheno: one row per isolate, one column per antibiotic (1 = resistant).
    """
    snps = pd.read_csv(cfg["data_dir"] / RAW_SNPS, index_col=0)
    pheno = pd.read_csv(cfg["data_dir"] / RAW_PHENO, index_col=0)
    # Line the labels up with the SNP rows. Mismatched rows are the classic
    # silent bug in genomics ML, so .loc fails loudly if an isolate is missing.
    pheno = pheno.loc[snps.index]
    return snps, pheno


def load_processed(cfg, dataset="giessen"):
    """Load a cached dataset (see DATASETS)."""
    path = cfg["data_dir"] / DATASETS[dataset]
    if not path.exists():
        step = {"giessen": "src.prepare", "rna": "src.prepare_rna",
                "snps": "src.prepare_snps", "combined": "src.prepare_snps",
                "khaledi_snps": "src.prepare_snps --cohort khaledi",
                "khaledi_combined": "src.prepare_snps --cohort khaledi",
                "khaledi_genes": "src.prepare_pangenome --cohort khaledi",
                }.get(dataset, "src.prepare_pangenome")
        raise FileNotFoundError(f"{path} not found. Run `python -m {step}` first.")
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def get_labels(data, antibiotic):
    """Labels for one drug, plus a mask of isolates that were actually tested for it."""
    col = list(data["antibiotics"]).index(antibiotic)
    y = data["labels"][:, col]
    tested = ~np.isnan(y)
    return y, tested
