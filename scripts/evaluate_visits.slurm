#!/bin/bash
#SBATCH --job-name=hbd_visit_eval
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/evaluate_visits_%j.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/evaluate_visits_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --account=torch_pr_628_general

# Visit-level evaluation on the Roboflow validation split (SPECS.md V10/V12 c).
#
#   sbatch --export=ALL,CLASSIFIER=hbd_hummingbird_classifier_v2.pt,TAG=v2 \
#          scripts/evaluate_visits.slurm
#
# 1. stage: links every frame of the validation motion events (blanks included)
# 2. hbd detect at detection threshold 0.05, so the score step can sweep any
#    threshold above it; the classifier stores all probabilities
# 3. score: visit/photo recall and precision with 95 % intervals, per camera and
#    day/night, over the threshold grid -> reports/visit_eval_<TAG>/
#
# CLASSIFIER: a file in models/ (default: the configured one).  DETECTOR_ARCH and
# NUM_SEEDS select the detector ensemble (default: as configured).
# The validation frames trained neither model only for the classifier v2 and the
# released detectors, which used the same split (seed 0); they share cameras with
# training, so this is not a held-out estimate.

set -eo pipefail
TAG=${TAG:-default}
ROOT=/scratch/rg5022/Humming_Bird_Detection
EVAL=data/processed/eval_v12
module purge
mkdir -p $ROOT/logs

singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -s <<CONTAINER
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
set -euo pipefail
cd $ROOT
export HBD_ROOT=$ROOT

python scripts/evaluate_visits.py stage \\
    --export data/raw/roboflow_v4 \\
    --test-labels data/interim/test_data_labels.csv \\
    --out $EVAL/images

python - <<PY
from ruamel.yaml import YAML
y = YAML(); cfg = y.load(open("data/interim/pipeline.yaml"))
cfg["detector"]["confidence_threshold"] = 0.05
if "${CLASSIFIER:-}": cfg["classifier"]["model"] = "${CLASSIFIER:-}"
if "${DETECTOR_ARCH:-}": cfg["detector"]["architecture"] = "${DETECTOR_ARCH:-}"
if "${NUM_SEEDS:-}": cfg["detector"]["num_seeds"] = int("${NUM_SEEDS:-1}")
y.dump(cfg, open("$EVAL/pipeline_$TAG.yaml", "w"))
PY

hbd --log-level INFO detect \\
    --config $EVAL/pipeline_$TAG.yaml \\
    --input-dir $EVAL/images \\
    --output-dir $EVAL/run_$TAG \\
    --resume --no-progress --no-report --no-dashboard

python scripts/evaluate_visits.py score \\
    --run $EVAL/run_$TAG \\
    --labels data/raw/roboflow_v4 \\
    --config $EVAL/pipeline_$TAG.yaml \\
    --det-thresholds 0.1 0.25 0.4 0.5 0.6 \\
    --hb-thresholds 0.3 0.5 0.7 0.9 0.95 \\
    --out reports/visit_eval_$TAG
CONTAINER
