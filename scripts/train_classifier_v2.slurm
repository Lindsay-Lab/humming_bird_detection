#!/bin/bash
#SBATCH --job-name=hbd_cls_v2
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/train_classifier_v2_%A_%a.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/train_classifier_v2_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --account=torch_pr_628_general
#SBATCH --array=0-2

# Three-class classifier (SPECS.md V6): hummingbird / other_bird / no_bird on the
# crops of scripts/prepare_classifier_data.slurm (data/processed/classifier_v2).
# One seed per array task.  Weights: models/hummingbird_classifier_v2_s<seed>_<run>.pt
#
#   export WANDB_API_KEY=$(cat ~/.wandb_api_key) && sbatch scripts/train_classifier_v2.slurm
#
# Afterwards copy the seed with the lowest validation loss (see the
# *_metadata.json files) to models/hbd_hummingbird_classifier_v2.pt and set
# classifier.model in data/interim/pipeline.yaml.

export WANDB_API_KEY=$(cat ~/.wandb_api_key)
SEEDS=(0 1 2)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
RUN=$(date -u +%Y%m%d_%H%M%S)

module purge
mkdir -p /scratch/rg5022/Humming_Bird_Detection/logs

singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    --env SEED=$SEED,RUN=$RUN \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -c "
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
# The repository's code wins over whatever version is installed in the env.
export PYTHONPATH=/scratch/rg5022/Humming_Bird_Detection:\${PYTHONPATH:-}
cd /scratch/rg5022/Humming_Bird_Detection

# The array tasks share one torch.hub cache.  Fetch the ImageNet weights under a
# lock, so only one task downloads; parallel downloads replace the file while
# another task reads it (OSError 116, stale file handle).
export TORCH_HOME=/scratch/rg5022/torch_hub
mkdir -p \$TORCH_HOME
flock \$TORCH_HOME/.download.lock python -c 'from torchvision import models; models.EfficientNet_V2_S_Weights.IMAGENET1K_V1.get_state_dict(progress=False)'

python scripts/train_classifier.py \
    --train-dir  data/processed/classifier_v2/train \
    --val-dir    data/processed/classifier_v2/val \
    --epochs     50 \
    --batch-size 128 \
    --lr         1.2e-3 \
    --weight-decay 1e-4 \
    --early-stopping-patience 8 \
    --num-workers 8 \
    --seed       \$SEED \
    --output-path models/hummingbird_classifier_v2_s\${SEED}_\${RUN}.pt
"
