#!/bin/bash
#SBATCH --job-name=hbd_det_data
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/prepare_detection_data_%j.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/prepare_detection_data_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --time=03:00:00
#SBATCH --account=torch_pr_628_general

# Builds the 1-class detection dataset (SPECS.md F6) from the unzipped Roboflow
# v4 export.  CPU only: decodes ~6000 full-resolution frames, crops the
# metadata strip, downscales to 1920 px.  Output: data/processed/detection_v4/
#
#   sbatch scripts/prepare_detection_data.slurm

# V9 (hard negatives from new cameras): pass labelled exports and the test manifest,
#   sbatch --export=ALL,OUT=data/processed/detection_v5,EXTRA="data/raw/amarylis_train_labels",EXCLUDE=data/interim/visit_test_labels/manifest.csv \
#          scripts/prepare_detection_data.slurm
OUT=${OUT:-data/processed/detection_v4}
EXTRA_ARGS=""
for e in ${EXTRA:-}; do EXTRA_ARGS="$EXTRA_ARGS --extra-export $e"; done
if [ -n "${EXTRA:-}" ]; then EXTRA_ARGS="$EXTRA_ARGS --keep-extra-blanks"; fi
if [ -n "${EXCLUDE:-}" ]; then EXTRA_ARGS="$EXTRA_ARGS --exclude-stems $EXCLUDE"; fi

module purge
mkdir -p /scratch/rg5022/Humming_Bird_Detection/logs

singularity exec \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -c "
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
cd /scratch/rg5022/Humming_Bird_Detection

python scripts/prepare_detection_data.py \
    --export      data/raw/roboflow_v4 \
    --test-labels data/interim/test_data_labels.csv \
    --out         $OUT $EXTRA_ARGS \
    --seed        0 \
    --workers     16
"
