#!/bin/bash
# Download the Pseudomonas aeruginosa cohort from Khaledi et al. 2020 (EMBO Mol Med
# 12:e10264): 414 clinical isolates with expression, genomes and S/R labels.
# Only the two small, ready-made pieces are fetched here:
#
#   expression.xlsx  GEO GSE123544, the authors' own processed matrix (loci x isolates)
#   phenotypes.txt   the paper's GitHub repo, MICs already binarised S vs R (CLSI)
#
# The genomes (SRA PRJNA526797) are a separate, much bigger job; see
# docs/transcriptomics_cohort.md.
#
#   bash scripts/get_pseudomonas_data.sh [data_dir]   (default: $AMR_DATA_DIR, else ./data)
set -euo pipefail

DATA_DIR="${1:-${AMR_DATA_DIR:-data}}"
RAW="$DATA_DIR/khaledi/raw"
EXPR="$RAW/expression.xlsx"
PHENO="$RAW/phenotypes.txt"

EXPR_URL="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE123nnn/GSE123544/suppl/GSE123544_ProcessedDataMatrix_clinical_isolates.xlsx"
# Pinned to a commit so the labels can't change under us.
PHENO_URL="https://raw.githubusercontent.com/hzi-bifo/Fighting_PA_AMR_paper/0fc7e1f8400ba8133fedf169089dfcb4c756530a/resistance_table/pheno_table_CLSI.txt"
PHENO_FALLBACK="https://raw.githubusercontent.com/hzi-bifo/Fighting_PA_AMR_paper/HEAD/resistance_table/pheno_table_CLSI.txt"

mkdir -p "$RAW"

fetch() {  # fetch <url> <destination> <expected first word>
           # Writes to .partial first, so a cut-off download never gets mistaken
           # for the real thing, and checks the file starts the way the real one
           # does: a redirect or error page is still a 200 with a body, and once
           # cost us a two-line HTML page masquerading as the label table.
    curl -sSL --fail --retry 5 --retry-delay 5 -o "$2.partial" "$1"
    if ! head -c 400 "$2.partial" | grep -q "$3"; then
        echo "$1 did not return the expected file (no '$3' near the start)." >&2
        head -c 200 "$2.partial" >&2; echo >&2
        rm -f "$2.partial"; exit 1
    fi
    mv "$2.partial" "$2"
}

if [ -s "$EXPR" ]; then
    echo "Expression matrix already in $RAW, skipping."
else
    echo "Downloading the GSE123544 expression matrix (~14 MB) ..."
    fetch "$EXPR_URL" "$EXPR" "PK"           # .xlsx files are zips: they start with PK
fi

if [ -s "$PHENO" ]; then
    echo "Phenotype table already in $RAW, skipping."
else
    echo "Downloading the CLSI phenotype table ..."
    fetch "$PHENO_URL" "$PHENO" "Ciprofloxacin" || fetch "$PHENO_FALLBACK" "$PHENO" "Ciprofloxacin"
fi

echo "Expression: $(du -h "$EXPR" | cut -f1)"
echo "Phenotypes: $(wc -l < "$PHENO") lines (414 isolates + header expected)"
