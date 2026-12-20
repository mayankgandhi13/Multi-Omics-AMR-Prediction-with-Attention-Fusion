#!/bin/bash
# List the sequencing runs for the Khaledi et al. (2020) P. aeruginosa genomes
# (SRA PRJNA526797), one per isolate.
#
#   bash scripts/get_khaledi_runs.sh [out_dir]   (default: $COHORT_DIR)
#
# Writes runs.txt with two columns: the isolate's name and its run accession.
# The names are the ones the expression matrix and the phenotype table use
# (CH2500, CF592_Iso2, ...), so the three layers join without a lookup table.
set -euo pipefail

OUT="${1:-${COHORT_DIR:?set COHORT_DIR or pass an output dir}}"
API="https://www.ebi.ac.uk/ena/portal/api/filereport"
QUERY="accession=PRJNA526797&result=read_run&fields=run_accession,sample_alias,library_strategy&format=tsv"

mkdir -p "$OUT"
if [ -s "$OUT/runs.txt" ]; then
    echo "$(wc -l < "$OUT/runs.txt") isolates already listed in $OUT/runs.txt"
    exit 0
fi

curl -sS --fail --retry 5 --retry-delay 10 -o "$OUT/.runs_raw.tsv" "$API?$QUERY"
# sample_alias is the isolate name; keep it first so assemble.sbatch names the
# assembly after the isolate rather than after the run.
awk -F'\t' 'NR > 1 && $2 != "" { print $2 "\t" $1 }' "$OUT/.runs_raw.tsv" | sort > "$OUT/runs.txt.partial"

count=$(wc -l < "$OUT/runs.txt.partial")
if [ "$count" -ne 414 ]; then
    echo "Expected 414 isolates, got $count. ENA may have answered with an error page." >&2
    rm -f "$OUT/runs.txt.partial"; exit 1
fi
mv "$OUT/runs.txt.partial" "$OUT/runs.txt"
rm -f "$OUT/.runs_raw.tsv"
echo "$count isolates listed in $OUT/runs.txt"
