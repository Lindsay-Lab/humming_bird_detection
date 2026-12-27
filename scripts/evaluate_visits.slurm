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
# CLASSIFIER: a file in models/ (default: the v1 classifier, released file or its
# training run).  DETECTOR_ARCH (default yolo11m) and NUM_SEEDS (default 3) pick
# the detector ensemble; scripts/slurm_models.sh finds the released files or the
# training-run files with the same weights.
# The validation frames trained neither model only for the classifier v2 and the
# released detectors, which used the same split (seed 0); they share cameras with
# training, so this is not a held-out estimate.

set -eo pipefail
TAG=${TAG:-default}
ROOT=/scratch/rg5022/Humming_Bird_Detection
EVAL=data/processed/eval_v12
cd $ROOT
source scripts/slurm_models.sh
DETECTORS=$(hbd_detectors "${DETECTOR_ARCH:-yolo11m}" "${NUM_SEEDS:-3}") || exit 1
if [ "${CLASSIFIER:-}" = hbd_hummingbird_classifier_v1.pt ] && [ ! -f models/$CLASSIFIER ]; then
    # A checkout that trained v1 itself has the training-run file instead.
    CLS_PATH=$(hbd_classifier_v1) || exit 1
elif [ -n "${CLASSIFIER:-}" ]; then
    CLS_PATH=models/$CLASSIFIER
    [ -f "$CLS_PATH" ] || { echo "classifier $CLS_PATH not found" >&2; exit 1; }
else
    CLS_PATH=$(hbd_classifier_v1) || exit 1
fi
echo "Detectors: $DETECTORS"
echo "Classifier: $CLS_PATH"

module purge
mkdir -p $ROOT/logs

singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -s <<CONTAINER
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
# The repository's code wins over whatever version is installed in the env.
export PYTHONPATH=/scratch/rg5022/Humming_Bird_Detection:\${PYTHONPATH:-}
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
import os
cfg["detector"]["confidence_threshold"] = 0.05
# Absolute paths: detector.model names files in models/YOLO, classifier.model in models/.
cfg["detector"]["model"] = [os.path.abspath(p) for p in "$DETECTORS".split()]
cfg["detector"]["bird_class_id"] = 0
cfg["classifier"]["model"] = os.path.abspath("$CLS_PATH")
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
