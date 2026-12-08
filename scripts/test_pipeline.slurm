#!/bin/bash
#SBATCH --job-name=hbd_test
#SBATCH --output=/scratch/rg5022/Humming_Bird_Detection/logs/test_pipeline_%j.log
#SBATCH --error=/scratch/rg5022/Humming_Bird_Detection/logs/test_pipeline_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_628_general

# Run the full detection pipeline (YOLO + SAHI -> classifier -> OCR ->
# deduplication -> report/plots) over a directory of camera photos.
#
# Prerequisites — items 1-3 arrive with the rsynced project directory:
#   1. data/raw/test_data/                163 camera JPEGs (1.3 GB)
#   2. models/YOLO/yolo11n.pt             detector weights
#   3. models/hummingbird_classifier.pt   classifier weights
#   4. ~/.EasyOCR/model/*.pth             EasyOCR weights; lives in $HOME, not
#                                         in the project, and is downloaded on
#                                         first use. Compute nodes are usually
#                                         offline, so populate it once on a
#                                         login node:
#       python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"
# The preflight block below verifies 1-4 before any work starts.
#
# The job calls the `hbd` console script registered in pyproject.toml. If the
# container env predates it, reinstall the package in the overlay:
#   pip install -e /scratch/rg5022/Humming_Bird_Detection
#
# Runtime: detection cost is dominated by the SAHI tiled fallback on blank
# photos (~85 % of the photos here). On CPU that is ~21 s per blank photo,
# ~55 min in total; with detector.device: auto the tiles run on the allocated
# GPU. EasyOCR stays on CPU (~7 s per photo with birds). The walltime keeps
# the CPU-bound case as headroom; the preflight fails if a GPU was allocated
# but the pipeline would not use it.
#
# Submit with:
#   sbatch scripts/test_pipeline.slurm
#
# Outputs (all on scratch; output/ is gitignored):
#   output/test_data_run/observations.csv            one row per detected bird
#   output/test_data_run/observations_per_photo.csv  one row per photo with birds
#   output/test_data_run/summary.json                machine-readable summary
#   output/test_data_run/plots/                      confidence/activity figures
#
# SLURM splits the streams: the pipeline logs to stderr (the .err file), while
# the analysis report and file paths go to stdout (the .log file).
#
# If the job is killed at the walltime, resubmit with --resume appended to the
# hbd detect line; records already in observations.partial.csv are skipped.

# ── environment ──────────────────────────────────────────────────────────────
module purge

# Ensure log directory exists; SLURM cannot create missing parent directories.
mkdir -p /scratch/rg5022/Humming_Bird_Detection/logs

# The container script is fed via a quoted heredoc rather than `bash -c "…"`
# so that inner quoting and variable expansion stay unambiguous.
singularity exec --nv \
    --overlay /scratch/rg5022/images/rva.ext3:ro \
    /share/apps/images/cuda12.2.2-cudnn8.9.4-devel-ubuntu22.04.3.sif \
    bash -s <<'CONTAINER'
# `set -euo pipefail` comes after activation: some conda activate scripts
# reference unset variables and would abort under `set -u`.
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate hbd
set -euo pipefail

cd /scratch/rg5022/Humming_Bird_Detection

# Make this checkout authoritative for imports and for project_paths.  Without
# this, an editable install left over from another checkout would resolve
# config and model paths to that other tree.
export HBD_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

INPUT_DIR=data/raw/test_data
CONFIG=data/interim/pipeline.yaml
RUN_DIR=output/test_data_run

echo "== host $(hostname), job ${SLURM_JOB_ID:-none}, start $(date -Is) =="

# ── preflight ────────────────────────────────────────────────────────────────
# Everything here fails the job loudly instead of letting it run to completion
# with wrong inputs: a missing classifier checkpoint is only a WARNING inside
# the library (it falls back to an untrained head) and a missing detector
# checkpoint makes Ultralytics try to download one.
mkdir -p "$RUN_DIR"

python - <<'PY'
import os
import sys
from pathlib import Path

INPUT_DIR = Path("data/raw/test_data")
CONFIG = Path("data/interim/pipeline.yaml")
REQUIRED_MODULES = ("torch", "ultralytics", "sahi", "easyocr", "cv2", "pandas")

ok = True


def check(label, passed, detail=""):
    global ok
    mark = "ok  " if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{mark}] {label}{suffix}")
    ok = ok and passed


print("--- preflight ---")
check("config", CONFIG.is_file(), str(CONFIG.resolve()))

deps_ok = True
for mod in REQUIRED_MODULES:
    try:
        __import__(mod)
        check(f"import {mod}", True)
    except Exception as exc:
        deps_ok = False
        check(f"import {mod}", False, f"{type(exc).__name__}: {exc}")

if not deps_ok:
    print("\nMissing or broken dependencies — rebuild the hbd env in the overlay.")
    sys.exit(1)

if not CONFIG.is_file():
    print(f"\nPreflight failed — {CONFIG} not found in {Path.cwd()}.")
    sys.exit(1)

import torch

from humming_bird_detection.config import load_config
from humming_bird_detection.project_paths import project_paths

# Paths must resolve to this checkout; otherwise the run would silently use
# another tree's config or weights.
check(
    "project root",
    project_paths.root == Path.cwd().resolve(),
    f"HBD_ROOT={project_paths.root}",
)

cfg = load_config(CONFIG)
detector_path = project_paths.models / "YOLO" / cfg["detector"]["model"]
classifier_path = project_paths.models / cfg["classifier"]["model"]

for label, path in (
    ("detector weights", detector_path),
    ("classifier weights", classifier_path),
):
    size = f"{path.stat().st_size / 1e6:.1f} MB" if path.is_file() else "missing"
    check(label, path.is_file(), f"{path} ({size})")

images = (
    [p for p in INPUT_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}]
    if INPUT_DIR.is_dir()
    else []
)
check("input images", bool(images), f"{len(images)} JPEGs in {INPUT_DIR}")

# EasyOCR downloads its weights on first use; verify the cache is present so an
# offline compute node does not fail an hour into the run.
try:
    import easyocr

    easyocr.Reader(["en"], gpu=False, verbose=False)
    check("easyocr weights", True)
except Exception as exc:
    check(
        "easyocr weights",
        False,
        f"{type(exc).__name__}: {exc} — populate ~/.EasyOCR on a login node "
        "or point EASYOCR_MODULE_PATH at a cached copy",
    )

print(
    f"[info] torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
    + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "")
)

# Resolve devices exactly as build_detector/build_classifier do.  When Slurm
# allocated a GPU, a CPU run would silently take ~5x longer, so fail instead.
from humming_bird_detection.config import resolve_device

gpu_allocated = bool(
    os.environ.get("SLURM_JOB_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES")
)
for section in ("detector", "classifier"):
    requested = cfg[section].get("device")
    try:
        device = resolve_device(requested)
    except ValueError as exc:
        check(f"{section} device", False, str(exc))
        continue
    on_gpu = device.startswith("cuda")
    check(
        f"{section} device",
        on_gpu or not gpu_allocated,
        f"{requested or 'auto'} -> {device}"
        + ("" if on_gpu or not gpu_allocated else " (GPU allocated but unused)"),
    )
print(
    f"[info] detector {cfg['detector']['model']} @ conf "
    f"{cfg['detector']['confidence_threshold']}, slice_size "
    f"{cfg['detector'].get('slice_size')}, classifier conf "
    f"{cfg['classifier']['confidence_threshold']}"
)

if not ok:
    print("\nPreflight failed — nothing was processed.")
    sys.exit(1)

print("--- preflight passed ---\n")
PY

# ── run ──────────────────────────────────────────────────────────────────────
echo "+ hbd detect --input-dir $INPUT_DIR --output-csv $RUN_DIR/observations.csv"

hbd --log-level INFO detect \
    --input-dir    "$INPUT_DIR" \
    --output-csv   "$RUN_DIR/observations.csv" \
    --config       "$CONFIG" \
    --json-summary "$RUN_DIR/summary.json" \
    --plots-dir    "$RUN_DIR/plots" \
    --no-progress
# --no-progress: a tqdm bar writes carriage returns into a non-TTY log file;
# the fallback logs one line every 10 images instead.
# Add --resume to continue an interrupted run (see header).

echo "== finished $(date -Is) =="
CONTAINER

# Propagate the container's exit status; a trailing echo would otherwise make
# every failed run look COMPLETED to Slurm.
status=$?
if [ "${status}" -ne 0 ]; then
    echo "Pipeline FAILED with exit status ${status}" >&2
fi
exit "${status}"
