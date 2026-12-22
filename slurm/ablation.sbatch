#!/bin/bash
#SBATCH --job-name=amr-ablation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x_%A_%a.out
# Ablation: the attention-fusion model on every combination of data sources,
# one task per antibiotic x split.
#
#   sbatch slurm/ablation.sbatch                          # E. coli: 3 variants
#   COHORT=khaledi sbatch slurm/ablation.sbatch           # P. aeruginosa: 7
#
# Seven variants take longer than three, hence the generous time limit.
set -eo pipefail
source slurm/common.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "Task $SLURM_ARRAY_TASK_ID: $COHORT / $AB / $SPLIT"
run python -m src.ablation --antibiotic "$AB" --split "$SPLIT" --cohort "$COHORT"
