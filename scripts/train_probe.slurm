#!/bin/bash
#SBATCH --job-name=hbd_probe
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/train_probe_%A_%a.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/train_probe_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_628_general
#SBATCH --array=0-2

# Foundation-model benchmark (SPECS.md V7): frozen backbone + linear three-class
# head on the crops of scripts/prepare_classifier_data.slurm.
#   task 0: DINOv2 ViT-B/14   task 1: DINOv2 ViT-L/14   task 2: BioCLIP
#
#   sbatch scripts/train_probe.slurm
#
# Needs internet on the compute node for the first download (torch.hub, Hugging
# Face).  BioCLIP needs open_clip_torch: it is installed into $PYLIBS once,
# because the conda overlay is read-only.

BACKBONES=(dinov2_vitb14 dinov2_vitl14 bioclip)
BACKBONE=${BACKBONES[$SLURM_ARRAY_TASK_ID]}
ROOT=/scratch/rg5022/Humming_Bird_Detection
PYLIBS=/scratch/rg5022/pylibs
module purge
mkdir -p $ROOT/logs $PYLIBS

singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -c "
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
# The repository's code wins over whatever version is installed in the env.
export PYTHONPATH=/scratch/rg5022/Humming_Bird_Detection:\${PYTHONPATH:-}
export PYTHONPATH=$PYLIBS:\$PYTHONPATH
export TORCH_HOME=/scratch/rg5022/torch_hub HF_HOME=/scratch/rg5022/hf_home
if [ '$BACKBONE' = bioclip ] && ! python -c 'import open_clip' 2>/dev/null; then
    pip install --target $PYLIBS open_clip_torch
fi
cd $ROOT
python scripts/train_probe.py \
    --data     data/processed/classifier_v2 \
    --backbone $BACKBONE \
    --out      models/probes/$BACKBONE \
    --device   cuda
"
