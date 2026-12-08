# Hummingbird Detection

**Automated hummingbird identification from wildlife camera-trap images.**

This package provides a complete pipeline for detecting and classifying hummingbirds in JPEG images from field camera traps. It combines a fine-tuned YOLO11m bird detector with a fine-tuned EfficientNetV2-S binary classifier, and extracts metadata (date, time, temperature, camera ID) directly from the OCR strip burned into each image.  A comprehensive analysis module produces camera-efficiency statistics, temporal activity distributions, duplicate analysis, and publication-quality plots.

---

## How it works

The pipeline transforms every camera-trap JPEG into a structured observation record through four main stages, plus post-processing and analysis:

![Hummingbird Detection Pipeline](assets/images/pipeline_overview.png)

1. **OCR metadata extraction** — reads the burned-in timestamp and temperature from the bottom strip
2. **Bird detection** — a YOLO11m detector fine-tuned on labelled feeder-camera photos locates every bird
3. **Letterbox & resize** — each crop is padded to a square and resized to 224 × 224 px without distortion
4. **Hummingbird classification** — EfficientNetV2-S outputs a probability score; results are written to CSV
5. **Post-processing** — motion-event deduplication and composition-based suspected-duplicate flagging
6. **Analysis & reporting** — camera efficiency, temporal distributions, confidence statistics, and plots

---

## Quick start

```bash
git clone https://github.com/Lindsay-Lab/humming_bird_detection.git
cd humming_bird_detection
conda env create -f environment.yml && conda activate humming_bird_detection
pip install -e .
hbd models download
hbd detect --input-dir path/to/photos --output-dir results/my_run --recursive
```

Open `results/my_run/dashboard.html` for an overview. The tables
`photos.csv` (one row per photo) and `detections.csv` (one row per bird) are
described in the [output reference](reference/outputs.md). Accuracy and
limitations are in the [model card](reference/model-card.md).

---

## What the classifier sees

Hummingbirds share the feeder with other bird species. The classifier distinguishes them from the 224 × 224 px crops produced by the detector.

![Classifier input examples](assets/images/classification_examples.png)

---

## Documentation

This documentation follows the [Diátaxis](https://diataxis.fr) framework.

| | Learn | Solve a problem |
|---|---|---|
| **Practical** | [Tutorial](tutorials/getting-started.md) — guided first run | [How-to guides](how-to/run-pipeline.md) — task recipes |
| **Theoretical** | [Explanation](explanation/architecture.md) — how it works | [Reference](reference/config.md) — complete specs |
