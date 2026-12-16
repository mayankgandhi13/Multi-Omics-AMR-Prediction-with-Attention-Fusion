#!/bin/bash
#SBATCH --job-name=amr-ablation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x_%A_%a.out
# Ablation: the attention-fusion model on every combination of data sources
# (genes, snps, genes+snps today), one task per antibiotic x split.
# Three variants per task, so twice fusion.sbatch's time limit to be safe.
set -eo pipefail
source slurm/common.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "Task $SLURM_ARRAY_TASK_ID: $AB / $SPLIT"
run python -m src.ablation --antibiotic "$AB" --split "$SPLIT"
