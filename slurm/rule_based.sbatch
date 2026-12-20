#!/bin/bash
#SBATCH --job-name=amr-rule-based
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# Turn the AMRFinderPlus reports into per-drug predictions and score them.
# Run slurm/amrfinder.sbatch first; this just reads its ~1,900 TSVs.
set -eo pipefail
source slurm/common.sh

run python -m src.rule_based
