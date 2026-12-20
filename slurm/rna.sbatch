#!/bin/bash
#SBATCH --job-name=amr-rna
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Phase 3: fetch the Khaledi P. aeruginosa expression matrix + labels and build
# the dataset. Small enough to run anywhere, but it belongs here with the rest
# so the whole project reproduces from the cluster.
set -eo pipefail
source slurm/common.sh

bash scripts/get_pseudomonas_data.sh "$AMR_DATA_DIR"
run python -m src.prepare_rna
