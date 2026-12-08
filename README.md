# Hummingbird Detection

[![Docs](https://github.com/Lindsay-Lab/Humming_Bird_Detection/actions/workflows/docs.yml/badge.svg)](https://Lindsay-Lab.github.io/Humming_Bird_Detection/)
[![Lint](https://github.com/Lindsay-Lab/Humming_Bird_Detection/actions/workflows/black.yml/badge.svg)](https://github.com/Lindsay-Lab/Humming_Bird_Detection/actions/workflows/black.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)


Automated detection and classification of hummingbirds in wildlife camera-trap images.

The pipeline processes batches of camera-trap JPEGs and outputs a structured CSV of bird observations. Each image is:
1. **Cropped** — the camera metadata strip is separated from the clean image frame.
2. **Detected** — three YOLO11m detectors, fine-tuned on labelled feeder-camera photos with different seeds, find a bounding box around each bird; their boxes are merged.
3. **Classified** — an EfficientNetV2-S model labels each letterboxed crop as hummingbird or other.
4. **Annotated** — date, time, temperature, and camera ID are extracted via OCR.

> **Test-set performance** (163 held-out photos, release v1, default settings): **92 %** of hummingbird
> photos found, **96 %** of hummingbird calls correct, 4 of 69 blank photos falsely flagged.
> See the [model card](docs/reference/model-card.md) and [evaluation](docs/reference/detector-evaluation.md).

## Pipeline overview

```
  Camera-trap JPEGs
  (input directory)
        │
        ▼
┌───────────────────┐
│   Crop margin     │  Split image into clean frame
│  (preprocessing)  │  and metadata strip (bottom)
└────────┬──────────┘
         │
         ├─────────────────────────────────────────┐
         │ clean image                             │ metadata strip
         ▼                                         ▼
┌──────────────────────────────────┐    ┌──────────────────────┐
│  Bird detection (detector.py)    │    │   OCR metadata       │
│                                  │    │  (metadata.py)       │
│  1. Direct full-image YOLO pass  │    │  date, time,         │
│     (fast; catches large birds)  │    │  temperature, camera │
│  2. SAHI tiling fallback         │    └──────────┬───────────┘
│     (catches small distant birds)│              │
└────────┬─────────────────────────┘              │
         │ per-bird bounding boxes                │
         ▼                                        │
┌───────────────────┐                             │
│  Crop & resize    │  letterbox to square,       │
│ (preprocessing)   │  then resize to 224×224     │
└────────┬──────────┘                             │
         ▼                                        │
┌───────────────────┐                             │
│  Classification   │  EfficientNetV2-S           │
│  (classifier.py)  │  hummingbird / other        │
│                   │  + class confidence         │
└────────┬──────────┘                             │
         │                                        │
         └─────────────────┬──────────────────────┘
                           ▼
             ┌─────────────────────────┐
             │   Combine per-bird      │
             │       records           │
             └─────────────┬───────────┘
                           │
                           ▼
             ┌──────────────────────────────────────┐
             │  reports/<input_name>_<timestamp>.csv │
             │        (one row per bird)             │
             └──────────────────────────────────────┘
                  from OCR metadata ──► filename, date, time, temperature, camera
                  from detection    ──► bird_index, detection_confidence
                  from classifier   ──► classification_confidence, hummingbird (bool)
```

## Quick start

```bash
git clone https://github.com/Lindsay-Lab/humming_bird_detection.git
cd humming_bird_detection
conda env create -f environment.yml
conda activate humming_bird_detection
pip install -e .

hbd models download                      # released weights, checksum-verified (~200 MB)
hbd detect --input-dir path/to/photos --output-dir results/my_run --recursive
```

`results/my_run/` then holds:

| File | Content |
|---|---|
| `dashboard.html` | key figures, activity charts, per-camera statistics, review gallery (open in a browser) |
| `photos.csv` | one row per photo, blanks included: date, time, camera, temperature, bird counts, flags |
| `detections.csv` | one row per detected bird: box, detector confidence, P(hummingbird) |
| `run.json` | software and model versions with checksums, settings, timing |

Full datasets and clusters: [Run the pipeline](docs/how-to/run-pipeline.md).
Every column: [Output reference](docs/reference/outputs.md).

## Documentation

Full documentation is available at **[Lindsay-Lab.github.io/Humming_Bird_Detection](https://Lindsay-Lab.github.io/Humming_Bird_Detection/)**.

| Section | Purpose |
|---------|---------|
| [Tutorial](https://Lindsay-Lab.github.io/Humming_Bird_Detection/tutorials/getting-started/) | Step-by-step first run |
| [How-to guides](https://Lindsay-Lab.github.io/Humming_Bird_Detection/how-to/run-pipeline/) | Task-oriented recipes |
| [Explanation](https://Lindsay-Lab.github.io/Humming_Bird_Detection/explanation/architecture/) | Architecture and design rationale |
| [Reference](https://Lindsay-Lab.github.io/Humming_Bird_Detection/reference/config/) | Config options and Python API |

## Project layout

```
humming_bird_detection/   Python package
  config.py               Load pipeline.yaml
  data/
    metadata.py           OCR metadata extraction
    preprocessing.py      Crop, pad, resize
  models/
    detector.py           YOLO bird detection
    classifier.py         EfficientNetV2-S classifier
  workflow/
    pipeline.py           Orchestration
scripts/
  prepare_training_data.py  Build train/val image sets
  train_classifier.py       Fine-tune the classifier
docs/
  scripts/
    generate_doc_images.py  Generate documentation image assets
data/interim/pipeline.yaml  Runtime configuration
```

## Licence

| Component | Licence |
|---|---|
| Code in this repository | MIT ([`LICENSE`](LICENSE)) |
| Hummingbird classifier weights | MIT |
| Bird detector weights (fine-tuned Ultralytics YOLO11) | AGPL-3.0 ([`LICENSES/AGPL-3.0.txt`](LICENSES/AGPL-3.0.txt)), as required for a derivative of Ultralytics' AGPL-3.0 weights |
| Training labels (Roboflow) | CC BY 4.0 |

The weights are attached to the GitHub release
[`models-v1`](https://github.com/Lindsay-Lab/humming_bird_detection/releases/tag/models-v1)
and fetched with `hbd models download`. Details in the
[model card](docs/reference/model-card.md#licence).
