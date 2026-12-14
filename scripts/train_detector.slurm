#!/bin/bash
#SBATCH --job-name=hbd_detector
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/train_detector_%A_%a.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/train_detector_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --account=torch_pr_628_general
#SBATCH --array=0-5

# Fine-tunes the 1-class bird detector (SPECS.md F7/F8).
# Array task -> (base model, seed):  0-2 = yolo11m seeds 0-2,  3-5 = yolo11x seeds 0-2.
# Needs data/processed/detection_v4/ (prepare_detection_data.slurm) and the COCO
# weights models/YOLO/yolo11m.pt and yolo11x.pt (compute nodes are offline).
#
#   sbatch scripts/train_detector.slurm            # all six
#   sbatch --array=0 scripts/train_detector.slurm  # one run, e.g. a first check
#
# Outputs: models/YOLO/bird_detector_<model>_s<seed>_<stamp>.pt + _metadata.json,
#          full Ultralytics run directories under models/YOLO/runs/detect/hummingbird-detector/

if [ -f ~/.wandb_api_key ]; then export WANDB_API_KEY=$(cat ~/.wandb_api_key); fi

# V9: DATA=data/processed/detection_v5 trains on the dataset with hard negatives:
#   sbatch --array=0-2 --export=ALL,DATA=data/processed/detection_v5 scripts/train_detector.slurm
DATA=${DATA:-data/processed/detection_v4}

MODELS=(yolo11m yolo11m yolo11m yolo11x yolo11x yolo11x)
BATCHES=(32 32 32 16 16 16)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
BATCH=${BATCHES[$SLURM_ARRAY_TASK_ID]}
SEED=$((SLURM_ARRAY_TASK_ID % 3))

module purge
mkdir -p /scratch/rg5022/Humming_Bird_Detection/logs

singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -c "
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
cd /scratch/rg5022/Humming_Bird_Detection

python scripts/train_detector.py \
    --data    ${DATA}/dataset.yaml \
    --weights models/YOLO/${MODEL}.pt \
    --batch   ${BATCH} \
    --seed    ${SEED} \
    --epochs  100 \
    --patience 20 \
    --workers 8
"
