# Run the pipeline on a full dataset

How to process a season of photos (thousands to hundreds of thousands)
reliably, on a workstation or a SLURM cluster. First-time setup is in
[Getting started](../tutorials/getting-started.md).

## Before you start

1. **Models present:** `hbd models check` reports `ok` for both files.
2. **Photos in one folder tree.** Sub-folders per camera or memory card are
   fine; use `--recursive`. Copy the cards completely: truncated files show
   up as `status = unreadable`.
3. **Disk space for outputs:** small, about 1 KB per photo in the tables. The
   dashboard embeds thumbnails, ~0.3 MB.
4. **Time.** Measured on a laptop CPU: ~1.1 s per photo with the default
   settings, ~3 h per 10 000 photos. Detection is 0.35 s of that (three
   models); reading the 37-megapixel photo and its metadata strip is most of
   the rest. A GPU speeds up detection and classification, not reading.

## On a workstation

```bash
hbd detect --input-dir /data/feeder_2024 --output-dir results/feeder_2024 --recursive
```

If the run is interrupted (power cut, closed laptop, Ctrl-C), start it again
with `--resume` added. Photos already processed are skipped:

```bash
hbd detect --input-dir /data/feeder_2024 --output-dir results/feeder_2024 --recursive --resume
```

For long runs on a remote machine, run inside `tmux` or `screen` so the run
survives a closed connection.

## On a SLURM cluster

`scripts/run_pipeline.slurm` is a ready job script. It checks the models,
then runs `hbd detect` with `--recursive --resume`. Adapt the account and
container lines to your cluster once. Then, from the repository root:

```bash
mkdir -p logs
sbatch --export=ALL,INPUT_DIR=/scratch/$USER/feeder_2024,RUN_DIR=output/feeder_2024 \
       scripts/run_pipeline.slurm
```

If the job hits its time limit, submit the same command again; it continues
from where it stopped. Compute nodes often have no internet access, so
download the models on a login node beforehand (`hbd models download`).

### Splitting a very large dataset

One run directory per camera or per memory card keeps jobs short and lets
them run in parallel:

```bash
for cam in /scratch/$USER/feeder_2024/*/; do
  name=$(basename "$cam")
  sbatch --export=ALL,INPUT_DIR="$cam",RUN_DIR=output/feeder_2024/$name scripts/run_pipeline.slurm
done
```

Each run has its own tables and dashboard. To analyse them together,
concatenate the `photos.csv` files. Their `filename` values are relative to
each run's input folder, so add a column with the run name first.

## Options that change results

| Option / setting | Default | Effect |
|---|---|---|
| `detector.architecture` | `yolo11m` | which released detector: `yolo11m` or `yolo11x`. Equally accurate on the test set; yolo11x takes twice the detection time |
| `detector.num_seeds` | 3 | how many seed models of that architecture run as an ensemble (1–3). 3 found 92 % of hummingbird photos, 1 found 87 %; each seed adds ~0.12 s per photo (yolo11m). See [the evaluation](../reference/detector-evaluation.md#choosing-the-architecture-and-the-number-of-seeds) |
| `detector.confidence_threshold` | 0.2 | minimum detector confidence; between 0.1 and 0.4 the results barely change ([evaluation](../reference/detector-evaluation.md)) |
| `classifier.confidence_threshold` | 0.5 | P(hummingbird) needed to call a bird a hummingbird |
| `deduplication.window_seconds` | 18 | photos of one camera within this time after the first photo of a burst are flagged `is_duplicate`; with minute timestamps, anything under 60 s means one visit per camera-minute |
| `deduplication.split_by_hummingbird` | true | hummingbird photos form bursts only with hummingbird photos, so another bird cannot absorb a hummingbird visit |
| `metadata.ocr_all_photos` | true | read date/time on blank photos too; needed to know each camera's recording span (first and last photo) and days without birds. `false` skips OCR on blank photos (faster; blank rows then lack timestamps) |
| `detector.slice_grid` | null | tiled fallback for distant birds. **Keep off** with the released detector: it causes false detections on blank photos |
| `--no-deduplication`, `--no-suspected-duplicates` | off | skip the duplicate flags |

Settings live in `data/interim/pipeline.yaml`. To keep a run's settings
separate, copy the file and pass it with `--config my_settings.yaml`.
`run.json` stores the settings each run actually used.

## Rebuilding the dashboard

The dashboard can be rebuilt from a finished run without reprocessing. This
is useful when the photos moved and the thumbnails are missing:

```bash
hbd dashboard results/feeder_2024 --images /new/location/of/feeder_2024
```

## From Python

```python
from humming_bird_detection.config import load_config
from humming_bird_detection.models.classifier import build_classifier
from humming_bird_detection.models.detector import build_detector
from humming_bird_detection.workflow.pipeline import process_directory

cfg = load_config()
df = process_directory("photos/", "results/detections.csv",
                       build_detector(cfg), build_classifier(cfg), cfg,
                       photos_csv="results/photos.csv", recursive=True)
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `detector weights not found … Run hbd models download` | models not downloaded, or `HBD_ROOT` points to another checkout |
| `No download location is configured` | the release URL is not set yet; ask the maintainers, or set `HBD_MODELS_URL` to a folder holding the model files |
| many `ocr_incomplete` photos | a different camera model or strip height; check `image.margin_px` (272 px for the Wingscapes frames) |
| run much slower than ~1 s per photo | another process is using the CPU, or `detector.slice_grid` is set |
| results differ between two runs | compare the `config` and `models` sections of the two `run.json` files |
