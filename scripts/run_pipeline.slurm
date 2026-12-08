#!/bin/bash
#SBATCH --job-name=hbd_run
#SBATCH --output=logs/hbd_run_%j.log
#SBATCH --error=logs/hbd_run_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --account=torch_pr_628_general

# Process a full camera-trap dataset on a SLURM cluster (docs/how-to/run-pipeline.md).
#
#   sbatch --export=ALL,INPUT_DIR=/scratch/$USER/photos/2024_season,RUN_DIR=output/2024_season \
#          scripts/run_pipeline.slurm
#
# Submit from the repository root (logs/ must exist: mkdir -p logs).  The job
# always passes --resume: if it hits the time limit or is requeued, submitting
# the same command again continues where it stopped.  Without a GPU, remove the
# --gres line; expect ~1 s per photo on 8 CPU cores.
#
# Adapt the container lines to your cluster, or replace them with
# `conda activate <env>` if the package is installed natively.

set -eo pipefail
: "${INPUT_DIR:?set INPUT_DIR to the photo directory}"
: "${RUN_DIR:?set RUN_DIR to the output directory}"
REPO=${SLURM_SUBMIT_DIR:-$PWD}
mkdir -p "$REPO/logs"

module purge
singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -s <<CONTAINER
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
set -euo pipefail
cd "$REPO"
export HBD_ROOT="$REPO"

hbd models check            # fails the job early if the weights are missing
hbd --log-level INFO detect \\
    --input-dir  "$INPUT_DIR" \\
    --output-dir "$RUN_DIR" \\
    --recursive \\
    --resume \\
    --no-progress \\
    --no-report
CONTAINER
