# Training Scripts

Scripts for preparing training data and fine-tuning the EfficientNetV2-S hummingbird classifier. Training is designed to run on an HPC cluster with Slurm and Singularity — the SLURM scripts reference NYU Torch–specific paths and must be adapted for other clusters.

---

## Scripts overview

| Script | Purpose |
|--------|---------|
| `prepare_training_data.py` | Build `train/` and `val/` ImageFolder directories from raw data sources. |
| `train_classifier.py` | Fine-tune the classifier (standalone or launched by SLURM). |
| `train_classifier.slurm` | Submit a single training run to Slurm. |
| `train_classifier_seed_sweep.slurm` | Submit a seed sweep (10 seeds, array job) to Slurm. |
| `test_pipeline.slurm` | Run the full detection pipeline over a directory of photos on Slurm. |
| `prepare_classifier_data.py` / `.slurm` | Three-class crops (hummingbird / other_bird / no_bird) from a Roboflow export, with mined and random negatives and the motion-event split (release v2). |
| `train_classifier_v2.slurm` | Train the three-class classifier, 3 seeds. |
| `train_probe.py` / `.slurm` | Linear probe on frozen DINOv2 / BioCLIP features, a benchmark for the classifier. |
| `evaluate_visits.py` / `.slurm` | Visit-level recall and precision with 95 % intervals against box labels. |
| `export_prelabels.py` | Draft labels from a run for correction in Roboflow, with a training-leakage check. |

The v2 order of steps: [docs/how-to/train-v2-models.md](../docs/how-to/train-v2-models.md).

---

## Prerequisites

### 1. Annotated training data

The classifier requires labeled images of hummingbirds and non-hummingbird birds visiting the feeder.  Two data-preparation modes are supported:

- **Mode A — Roboflow export (recommended).**  Export your annotated dataset from Roboflow in YOLOv8/v11 format.  The export produces a directory tree with `train/`, `valid/`, and `test/` splits, each containing `images/` and `labels/` subdirectories.

- **Mode B — Pre-collected directories.**  Directories of hummingbird images (e.g. downloaded from iNaturalist) and directories of other bird images.  Images are copied as-is without cropping.

### 2. WandB API key

Training logs metrics to Weights & Biases.  Store your key:

```bash
# One-time setup
echo "your-api-key-here" > ~/.wandb_api_key
chmod 600 ~/.wandb_api_key
```

### 3. Slurm account

The SLURM scripts use `--account=torch_pr_628_general`.  If you are on a different cluster or account, edit the `#SBATCH --account=…` line in both `.slurm` files.

### 4. Singularity container (Greene-specific)

Training runs inside a Singularity container with CUDA 12.2.2 and a Conda overlay.  The overlay path (`/scratch/rg5022/images/rva.ext3`) is hardcoded in the SLURM scripts — adapt to your cluster's image setup.

---

## Step 1 — Prepare training data

### Mode A — from Roboflow YOLOv8/v11 export

```bash
# 1. Download the dataset from Roboflow as YOLOv11
# 2. Unzip into data/raw/, e.g.:
#    data/raw/label-birdfeeder-camera-observations-3/

# 3. Crop birds from YOLO annotations and write train/val splits
python scripts/prepare_training_data.py \
    --roboflow-dir data/raw/label-birdfeeder-camera-observations-3 \
    --out-root data/interim/train_data
```

This pools images from all Roboflow splits, crops each annotated bounding box (+10 % padding) to 224×224, assigns crops to `hummingbird/` or `other/` by class name, and performs a fresh 80/20 stratified split.  Annotations whose class name contains "nobird" / "no_bird" are skipped.

Output layout:

```
data/interim/train_data/
├── train/
│   ├── hummingbird/   (1823 crops)
│   └── other/         (2165 crops)
└── val/
    ├── hummingbird/   (456 crops)
    └── other/         (542 crops)
```

### Mode B — from pre-collected image directories

```bash
python scripts/prepare_training_data.py \
    --hummingbird-src data/raw/Trochilidae/images \
    --other-src data/raw/other_birds/Tyrannidae data/raw/other_birds/Corvidae \
    --out-root data/interim/train_data
```

Images are copied as-is (no cropping).  Multiple `--other-src` directories are merged.  One image = one training sample.

### Customizing the split

```bash
python scripts/prepare_training_data.py \
    --roboflow-dir data/raw/label-birdfeeder-camera-observations-3 \
    --out-root data/interim/train_data \
    --val-split 0.15 \
    --seed 123
```

---

## Step 2 — Submit a training job

### Single training run

```bash
# From the project root:
export WANDB_API_KEY=$(cat ~/.wandb_api_key)
sbatch scripts/train_classifier.slurm
```

This submits one job requesting 1 GPU, 8 CPUs, 64 GB RAM, and a 6-hour walltime.  The script runs:

```bash
python scripts/train_classifier.py \
    --train-dir  data/interim/train_data/train \
    --val-dir    data/interim/train_data/val \
    --epochs     50 \
    --batch-size 128 \
    --lr         1.2e-3 \
    --weight-decay 1e-4 \
    --early-stopping-patience 5
```

### Seed sweep (10 seeds)

```bash
export WANDB_API_KEY=$(cat ~/.wandb_api_key)
sbatch scripts/train_classifier_seed_sweep.slurm
```

Submits an array job with `--array=0-9`, one task per seed (0–9).  Each task runs the same hyperparameters with a different random seed.

### Monitoring

```bash
# Job status
squeue -u $USER

# Job output
tail -f /scratch/rg5022/Humming_Bird_Detection/logs/train_classifier_<jobid>.log

# WandB dashboard
# The run URL is printed at the top of the log output.
```

### Customizing hyperparameters

Edit the SLURM script directly:

```bash
python scripts/train_classifier.py \
    --train-dir  data/interim/train_data/train \
    --val-dir    data/interim/train_data/val \
    --epochs     100 \              # more epochs
    --batch-size 64 \               # smaller batch
    --lr         3e-4 \             # lower learning rate
    --weight-decay 1e-4 \
    --early-stopping-patience 10    # more patience
```

Or run locally (no Slurm, no WandB):

```bash
python scripts/train_classifier.py \
    --train-dir data/interim/train_data/train \
    --val-dir data/interim/train_data/val \
    --epochs 10 \
    --no-wandb
```

---

## Step 3 — View results

### Output files

For each run, the script writes to `models/`:

```
models/
├── hummingbird_classifier_YYYYMMDD_HHMMSS.pt            # best checkpoint
├── hummingbird_classifier_YYYYMMDD_HHMMSS_metadata.json  # provenance & hyperparams
├── hummingbird_classifier_YYYYMMDD_HHMMSS_wandb_model_metrics.csv   # per-epoch metrics
├── hummingbird_classifier_YYYYMMDD_HHMMSS_wandb_system_metrics.csv  # GPU/CPU/memory
└── hummingbird_classifier_YYYYMMDD_HHMMSS_wandb_output.log          # captured stdout
```

### Metadata file

The `_metadata.json` file records:

```json
{
  "run_id": "20260430_193523",
  "timestamp_utc": "2026-04-30T19:35:23.123456+00:00",
  "slurm_job_id": "12345678",
  "git_commit": "3ad7016",
  "wandb": {
    "run_id": "abc123",
    "run_url": "https://wandb.ai/…",
    "project": "hummingbird-detection",
    "metadata": { … },
    "summary": { "best_val_loss": 0.042, "best_epoch": 23 }
  },
  "hyperparameters": {
    "epochs": 50,
    "batch_size": 128,
    "lr": 0.0012,
    "seed": 42
  },
  "results": {
    "best_val_loss": 0.042,
    "best_epoch": 23
  }
}
```

### Generating a training report

```bash
python docs/scripts/generate_training_report.py \
    models/hummingbird_classifier_YYYYMMDD_HHMMSS.pt \
    --output-dir docs/training-reports
```

### Using the trained checkpoint

Copy or symlink the best checkpoint to the expected path:

```bash
cp models/hummingbird_classifier_YYYYMMDD_HHMMSS.pt models/hummingbird_classifier.pt
```

---

## Step 4 — Run the pipeline on a test set

`test_pipeline.slurm` runs `hbd detect` over `data/raw/test_data` and writes the
observation CSVs, a JSON summary, and plots to `output/test_data_run/`.

### Prerequisites on the cluster

The first three items arrive with the rsynced project directory. The EasyOCR
cache lives in `$HOME`, outside the project:

| Item | Path | Size |
|------|------|------|
| Test images | `data/raw/test_data/*.JPG` | 1.3 GB (163 files) |
| Detector weights | `models/YOLO/yolo11n.pt` | 5.6 MB |
| Classifier weights | `models/hummingbird_classifier.pt` | 82 MB |
| EasyOCR weights | `~/.EasyOCR/model/` (in `$HOME`, downloaded on first use) | ~100 MB |

Populate the EasyOCR cache once on a login node, where there is internet:

```bash
python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"
```

A missing classifier checkpoint is only a WARNING inside the library — the run
then classifies crops with an untrained head and still writes a CSV. The
preflight block in `test_pipeline.slurm` checks all four items, plus that the
allocated GPU will actually be used, and aborts before processing any image. Detection runs in the same `hbd` env as training;
if the env predates the CLI, reinstall the package in the overlay with
`pip install -e /scratch/rg5022/Humming_Bird_Detection`.

### Submit

```bash
sbatch scripts/test_pipeline.slurm
```

Detection is dominated by the SAHI tiled fallback on blank photos: ~21 s each
on CPU, ~55 min for the whole set. `detector.device` and `classifier.device`
(default `auto`) put YOLO, SAHI and the classifier on the allocated GPU;
EasyOCR stays on CPU. Set `detector.slice_size: null` in the config (or pass
`--no-tiling`) for a ~10× faster run that may miss small, distant birds.

### Outputs and logs

```
output/test_data_run/observations.csv            one row per detected bird
output/test_data_run/observations_per_photo.csv  one row per photo with birds
output/test_data_run/summary.json                machine-readable summary
output/test_data_run/plots/                      confidence / activity figures
logs/test_pipeline_<jobid>.log                   report and file paths (stdout)
logs/test_pipeline_<jobid>.err                   pipeline logs (stderr)
```

`output/` is gitignored — copy results back explicitly.

### Resume an interrupted run

Records are appended to `observations.partial.csv` as each image finishes. If
the job hits the walltime, append `--resume` to the `hbd detect` line and
resubmit; completed images are skipped. The sidecar is deleted on success.

---

## Detector fine-tuning (1-class bird detector)

Design and status: `SPECS.md` (F6–F8).  Four steps, all on the cluster:

| Step | Where | Command |
|---|---|---|
| 1. Download Roboflow v4 (27 GB) | login node | `python3 scripts/fetch_roboflow_labels.py --workspace humming-bird-detection --project label-birdfeeder-camera-observations --version 4 --format yolov11 --out data/raw/roboflow_v4 --full-zip data/raw/roboflow_v4.zip`, then `unzip -q data/raw/roboflow_v4.zip -d data/raw/roboflow_v4` |
| 2. Cache Ultralytics assets | login node | inside the container: `python -c "from ultralytics.utils.checks import check_font; check_font('Arial.ttf'); from ultralytics import YOLO; from ultralytics.utils import WEIGHTS_DIR; YOLO(WEIGHTS_DIR / 'yolo26n.pt')"` |
| 3. Build the dataset | CPU job | `sbatch scripts/prepare_detection_data.slurm` → `data/processed/detection_v4/` |
| 4. Train | GPU array | `sbatch scripts/train_detector.slurm` → 6 runs (yolo11m, yolo11x × seeds 0–2) |

The download resumes when rerun after an interruption.  Step 2 matters only if
compute nodes are offline: Ultralytics fetches a font for its plots and
`yolo26n.pt` for its AMP check.  The COCO starting weights
(`models/YOLO/yolo11m.pt`, `yolo11x.pt`) arrive with the rsync.

Each run writes `models/YOLO/bird_detector_<model>_s<seed>_<stamp>.pt` and a
`_metadata.json` (dataset manifest hash, seeds, git commit, val precision,
recall, mAP).  To use one in the pipeline set `detector.model` to the file and
`detector.bird_class_id: 0`.  Run directories with curves and plots:
`models/YOLO/runs/detect/hummingbird-detector/`.  wandb project:
`hummingbird-detector`, when `~/.wandb_api_key` exists.

---

## Adapting to a different cluster

1. **SLURM account** — change `#SBATCH --account=…` to your account.
2. **Output paths** — change `#SBATCH --output` and `#SBATCH --error` paths.
3. **Singularity container** — replace the `.sif` path and `--overlay` path.
4. **Log directory** — update the `mkdir -p` line.
5. **Project root** — update the `cd /scratch/rg5022/Humming_Bird_Detection` line.
6. **Conda environment** — replace `conda activate hbd` with your environment name.
