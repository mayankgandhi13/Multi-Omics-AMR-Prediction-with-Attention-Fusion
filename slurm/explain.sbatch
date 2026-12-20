#!/bin/bash
#SBATCH --job-name=amr-explain
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# SHAP explanations on the Phase 2 tables, one task per dataset.
# explain.py already loops over all four drugs and fits on every tested isolate
# (it asks "what did the model learn?", not "how well does it score?"), so there
# is no split axis here: the array is over data types instead.
#   task 0 = pangenome (genes), 1 = snps, 2 = combined (genes + SNPs), 3 = giessen (Phase 1)
# Random Forest + TreeExplainer is CPU work, so this runs on `short`, not a GPU.
set -eo pipefail
source slurm/common.sh

EXPLAIN_DATASETS=(pangenome snps combined giessen)
DS=${EXPLAIN_DATASETS[$SLURM_ARRAY_TASK_ID]}
echo "Task $SLURM_ARRAY_TASK_ID: SHAP on $DS (top ${SHORTLIST:-1000} features per drug) with $SLURM_CPUS_PER_TASK CPUs"
# Swap the model: sbatch --export=ALL,MODEL=LR slurm/explain.sbatch
run python -m src.explain --dataset "$DS" --model "${MODEL:-RF}" --shortlist "${SHORTLIST:-1000}" --plot
