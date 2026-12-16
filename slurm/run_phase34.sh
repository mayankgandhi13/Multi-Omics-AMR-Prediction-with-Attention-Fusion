#!/bin/bash
# Submit Phase 3/4 (attention fusion, SHAP, ablation) with one command:
#
#   bash slurm/run_phase34.sh
#
# Same relay race as run_all.sh: each job waits for the one before it to finish
# cleanly (`--dependency=afterok`), then summarize gathers every score into
# results/summary.csv.
#
#   fusion (8 GPU tasks) -> explain (3 CPU tasks) -> ablation (8 GPU tasks) -> summary
#
# Needs the Phase 2 tables. Rebuild them first if /scratch was purged:
#   src.prepare_pangenome (pangenome.npz), then src.prepare_snps (snps.npz + combined.npz).
set -euo pipefail
cd "$(dirname "$0")/.."   # SLURM jobs run from the directory they were submitted from
mkdir -p logs
source slurm/common.sh

# Check the ingredients are in the fridge before booking the kitchen: a missing
# table would otherwise fail 19 jobs, one after another.
for f in pangenome snps combined; do
    path="$MORAD_DIR/processed/$f.npz"
    if [ ! -f "$path" ]; then
        echo "Missing $path. Build the Phase 2 tables first (src.prepare_pangenome / src.prepare_snps)." >&2
        exit 1
    fi
done

fus=$(sbatch --parsable slurm/fusion.sbatch)
exp=$(sbatch --parsable --dependency=afterok:$fus slurm/explain.sbatch)
abl=$(sbatch --parsable --dependency=afterok:$exp slurm/ablation.sbatch)
summ=$(sbatch --parsable --dependency=afterok:$abl slurm/summarize.sbatch)

echo "Submitted: fusion=$fus  explain=$exp  ablation=$abl  summary=$summ"
echo "Watch:     squeue -u $USER"
echo "Logs:      tail -f logs/<job>.out"
