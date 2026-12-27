# Shared settings for every Explorer job. Sourced by the other scripts in slurm/.

# Every job runs inside one container image (see container/amr.def): Python,
# PyTorch + CUDA and scikit-learn packed into a single file on /scratch.
# setup_env.sh builds it; run_all.sh checks it at the start of every run, so a
# /scratch purge just means one rebuild.
export SIF="${SIF:-/scratch/$USER/amr/amr.sif}"

# Data lives on /scratch too: fast and roomy, but purged now and then. That's fine
# here, because scripts/get_data.sh re-downloads it and src.prepare rebuilds the rest.
export AMR_DATA_DIR="${AMR_DATA_DIR:-/scratch/$USER/amr-data}"

# Use exactly the cores SLURM gave us. Too few wastes the allocation; too many
# and threads elbow each other for the same cores, which is slower, not faster.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

# Different bug, different drugs: P. aeruginosa is not tested against
# cefotaxime or gentamicin, but is against tobramycin and meropenem.
case "$COHORT" in
    khaledi) ANTIBIOTICS=(CIP CTZ TOB MEM) ;;
    *)       ANTIBIOTICS=(CIP CTX CTZ GEN) ;;
esac
SPLITS=(random lineage)

# Array jobs have 8 tasks: one per antibiotic x split.
# Task 0 = CIP/random, 1 = CIP/lineage, 2 = CTX/random, ... 7 = GEN/lineage.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    AB=${ANTIBIOTICS[$((SLURM_ARRAY_TASK_ID / 2))]}
    SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 2))]}
fi

# Run a command inside the container.
#   --nv              hand over the GPU, if SLURM gave this job one
#   --bind /scratch   let the container see the data
#   PYTHONNOUSERSITE  ignore anything pip-installed in ~/.local, so the
#                     container's packages are the only ones in play
run() {
    local gpu=""
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && gpu="--nv"
    apptainer exec $gpu --bind /scratch --env PYTHONNOUSERSITE=1 "$SIF" "$@"
}

# --- Phase 2 (pangenome) -----------------------------------------------------
# Moradigaravand et al. 2018: 1,936 E. coli with public reads + phenotypes.
export MORAD_DIR="$AMR_DATA_DIR/moradigaravand"
# One ready-made BioContainers image per tool (fastp, shovill, bakta, panaroo),
# pulled once by slurm/bio_images.sbatch. Like borrowing each specialist's own
# toolbox instead of cramming every tool into one drawer.
export IMAGES="/scratch/$USER/amr/images"

# Run a bioinformatics tool from its image:  tool shovill shovill --help
# --cleanenv starts the tool with a clean environment instead of inheriting
# ours. Explorer exports a customised `which` command that the images' minimal
# `which` doesn't understand, which made Snippy think bwa was missing.
tool() {
    local image="$1"; shift
    apptainer exec --cleanenv --bind /scratch "$IMAGES/$image.sif" "$@"
}
# --- Cohorts ------------------------------------------------------------------
# Phase 2 works on the Moradigaravand E. coli isolates; Phase 3 adds Khaledi's
# P. aeruginosa ones, which go through exactly the same assembly pipeline.
# Pick one with COHORT=khaledi before a job:  COHORT=khaledi bash slurm/run_assembly.sh
export COHORT="${COHORT:-moradigaravand}"
export COHORT_DIR="$AMR_DATA_DIR/$COHORT"
# Expected genome size, handed to Shovill so it can skip its own estimate:
# E. coli is about 5 Mb, P. aeruginosa about 6.3 Mb.
# Each cohort's organism and the reference genome its SNPs are called against:
#   E. coli      -> K-12 MG1655 (NC_000913.3), as in Phase 1
#   P. aeruginosa -> PA14 (NC_008463.1), the strain Khaledi et al. mapped to
case "$COHORT" in
    khaledi)
        export GSIZE="${GSIZE:-6.3M}" GENUS=Pseudomonas SPECIES=aeruginosa
        export REF_NAME=PA14 REF_ACCESSION=NC_008463.1
        # AMRFinderPlus spells its organisms its own way, and the name is what
        # switches on the point-mutation catalogue (gyrA, parC, oprD and friends).
        export AMRFINDER_ORGANISM=Pseudomonas_aeruginosa ;;
    *)
        export GSIZE="${GSIZE:-5M}" GENUS=Escherichia SPECIES=coli
        export REF_NAME=MG1655 REF_ACCESSION=NC_000913.3
        export AMRFINDER_ORGANISM=Escherichia ;;
esac
export REF_FILE="$COHORT_DIR/reference/$REF_NAME.gbk"

# Bakta's reference database (tens of GB), downloaded once by bakta_db.sbatch.
export BAKTA_DB="/scratch/$USER/amr/bakta_db/db"

# --- Phase 4 (rule-based baseline) -------------------------------------------
# AMRFinderPlus's own reference database, fetched once by slurm/amrfinder.sbatch.
# It ships separately from the tool, like a dictionary sold apart from the pen.
export AMRFINDER_DB="/scratch/$USER/amr/amrfinder_db"
