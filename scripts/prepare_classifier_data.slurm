#!/bin/bash
#SBATCH --job-name=hbd_cls_data
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/prepare_classifier_data_%j.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/prepare_classifier_data_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_628_general

# Builds the three-class classifier dataset (SPECS.md V4) from the unzipped
# Roboflow v4 export: letterboxed crops of the labelled boxes (hummingbird,
# other_bird) and no_bird negatives mined with the three released yolo11m
# detectors at confidence 0.05 (full frame and 3x2 tiles) plus random patches.  Same motion-event split
# (seed 0, val 0.2) as the detector data.  Output: data/processed/classifier_v2/
#
#   sbatch scripts/prepare_classifier_data.slurm
#
# Afterwards check data/processed/classifier_v2/review_candidates.csv: confident
# detections without a label, i.e. probably birds the labellers missed.

ROOT=/scratch/rg5022/Humming_Bird_Detection
cd $ROOT
# Released detector files, or the training-run files with the same weights.
source scripts/slurm_models.sh
DETECTORS=$(hbd_detectors yolo11m 3) || exit 1
echo "Mining detectors: $DETECTORS"

module purge
mkdir -p $ROOT/logs

singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -c "
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
# The repository's code wins over whatever version is installed in the env.
export PYTHONPATH=/scratch/rg5022/Humming_Bird_Detection:\${PYTHONPATH:-}
cd /scratch/rg5022/Humming_Bird_Detection

python scripts/prepare_classifier_data.py \
    --export      data/raw/roboflow_v4 \
    --test-labels data/interim/test_data_labels.csv \
    --detector    $DETECTORS \
    --device      cuda \
    --out         data/processed/classifier_v2 \
    --seed        0 \
    --workers     16
"
