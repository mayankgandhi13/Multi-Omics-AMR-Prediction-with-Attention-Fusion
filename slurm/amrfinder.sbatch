#!/bin/bash
#SBATCH --job-name=amr-amrfinder
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/amrfinder/%x_%A_%a.out
# The rule-based baseline's legwork: run AMRFinderPlus on every assembly.
#
# AMRFinderPlus is the "look it up in the book" approach: it blasts each genome
# against NCBI's curated catalogue of resistance genes and known resistance
# mutations, and reports what it finds. No training, no folds, no learning.
# That makes it the honest yardstick for the ML models: do they beat simply
# checking which known resistance genes an isolate carries?
#
#   sbatch slurm/amrfinder.sbatch                    # E. coli
#   COHORT=khaledi sbatch slurm/amrfinder.sbatch     # P. aeruginosa
#
# 20 array tasks share the assemblies between them (about 95 each for E. coli's
# ~1,900, about 21 for P. aeruginosa's 414, a few seconds apiece). Task 0 also
# downloads the database if it isn't there yet; the others wait for it rather
# than all grabbing the same files at once. The two cohorts share one database.
set -eo pipefail
source slurm/common.sh
mkdir -p logs/amrfinder

ASSEMBLIES="$COHORT_DIR/assemblies"
OUT="$COHORT_DIR/amrfinder"
mkdir -p "$OUT"

# One shared copy of the database. --force_update writes it fresh; a ".ready"
# marker tells the other tasks it is safe to read.
if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ] && [ ! -f "$AMRFINDER_DB/.ready" ]; then
    echo "Downloading the AMRFinderPlus database to $AMRFINDER_DB ..."
    mkdir -p "$AMRFINDER_DB"
    tool amrfinder amrfinder_update --force_update --database "$AMRFINDER_DB"
    touch "$AMRFINDER_DB/.ready"
    echo "Database ready."
else
    for _ in $(seq 1 120); do [ -f "$AMRFINDER_DB/.ready" ] && break; sleep 30; done
    [ -f "$AMRFINDER_DB/.ready" ] || { echo "Database never appeared; is task 0 alive?" >&2; exit 1; }
fi
DB=$(ls -d "$AMRFINDER_DB"/*/ | head -1)   # amrfinder_update makes a dated subfolder

# Deal the assemblies out like cards: this task takes every Nth one.
mapfile -t ALL < <(ls "$ASSEMBLIES"/*.fasta | sort)
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
echo "Task $I of $N: ${#ALL[@]} assemblies in total, database $DB"

done_count=0
for ((k = I; k < ${#ALL[@]}; k += N)); do
    fasta="${ALL[$k]}"
    isolate=$(basename "$fasta" .fasta)
    out="$OUT/$isolate.tsv"
    [ -s "$out" ] && continue        # already done: skip, so a rerun only fills gaps
    # --organism switches on that species' point-mutation catalogue (gyrA, parC
    # and friends), which is exactly what ciprofloxacin resistance needs. For
    # P. aeruginosa it also brings in oprD, the porin behind carbapenem resistance.
    tool amrfinder amrfinder --nucleotide "$fasta" --organism "$AMRFINDER_ORGANISM" --plus \
        --database "$DB" --threads "$SLURM_CPUS_PER_TASK" --output "$out.partial" \
        --name "$isolate" > /dev/null
    mv "$out.partial" "$out"
    done_count=$((done_count + 1))
done
echo "Task $I finished: $done_count assemblies annotated this run."
