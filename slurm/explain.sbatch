#!/bin/bash
#SBATCH --job-name=amr-explain
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# SHAP explanations, one task per data type.
# explain.py already loops over all the drugs and fits on every tested isolate
# (it asks "what did the model learn?", not "how well does it score?"), so there
# is no split axis here: the array is over data types instead.
#
#   E. coli (default)   0 = pangenome, 1 = snps, 2 = combined, 3 = giessen (Phase 1)
#   P. aeruginosa       0 = genes, 1 = snps, 2 = combined, 3 = rna (expression)
#     COHORT=khaledi sbatch slurm/explain.sbatch
#
# Random Forest + TreeExplainer is CPU work, so this runs on `short`, not a GPU.
set -eo pipefail
source slurm/common.sh

case "$COHORT" in
    khaledi) EXPLAIN_DATASETS=(khaledi_genes khaledi_snps khaledi_combined rna) ;;
    *)       EXPLAIN_DATASETS=(pangenome snps combined giessen) ;;
esac
DS=${EXPLAIN_DATASETS[$SLURM_ARRAY_TASK_ID]}
echo "Task $SLURM_ARRAY_TASK_ID: SHAP on $DS (top ${SHORTLIST:-1000} features per drug) with $SLURM_CPUS_PER_TASK CPUs"
# Swap the model: sbatch --export=ALL,MODEL=LR slurm/explain.sbatch
run python -m src.explain --dataset "$DS" --model "${MODEL:-RF}" --shortlist "${SHORTLIST:-1000}" --plot
