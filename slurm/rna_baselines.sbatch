#!/bin/bash
#SBATCH --job-name=amr-rna-baselines
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# LR / SVM / RF on expression alone, one task per drug.
# Only the random split for now: lineage families need the genomes, so a
# "lineage" split here would be a random split wearing a stricter name.
set -eo pipefail
source slurm/common.sh

RNA_DRUGS=(CIP CTZ TOB MEM)
DRUG=${RNA_DRUGS[$SLURM_ARRAY_TASK_ID]}
echo "Task $SLURM_ARRAY_TASK_ID: $DRUG on $SLURM_CPUS_PER_TASK CPUs"
run python -m src.baselines --dataset rna --antibiotic "$DRUG" --split random ${TOP:+--top "$TOP"}
