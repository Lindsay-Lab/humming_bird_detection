# Getting started

This tutorial takes you from a fresh computer to a finished run on a folder
of camera-trap photos, with tables and a dashboard. It takes about 20 minutes,
most of which is waiting for downloads.

You need:

- a computer with Linux, macOS or Windows (WSL), 8 GB RAM and ~5 GB free disk;
  a GPU is optional;
- [Miniforge](https://github.com/conda-forge/miniforge) (or Anaconda) and `git`;
- photos from the Wingscapes feeder cameras (JPEG, with the black metadata
  strip at the bottom).

## 1. Install

```bash
git clone https://github.com/Lindsay-Lab/humming_bird_detection.git
cd humming_bird_detection

conda env create -f environment.yml
conda activate humming_bird_detection
pip install -e .
```

Check that the command-line tool works:

```bash
hbd --help
```

## 2. Download the models

The models are not part of the code repository. Fetch them once:

```bash
hbd models download
```

This downloads the four files the default settings use, about 200 MB: three
bird detectors and the hummingbird classifier. It checks their SHA-256
checksums and puts them into `models/`. The files come from the project's
GitHub releases (`models-v1` for the detectors, `models-v2` for the
classifier). Confirm with:

```bash
hbd models check
```

```
Release v2  (* = used by the configuration)
* ok       detector   …/models/YOLO/hbd_bird_detector_v1_yolo11m_s0.pt
* ok       detector   …/models/YOLO/hbd_bird_detector_v1_yolo11m_s1.pt
* ok       detector   …/models/YOLO/hbd_bird_detector_v1_yolo11m_s2.pt
  missing  detector   …/models/YOLO/hbd_bird_detector_v1_yolo11x_s0.pt
  …
  missing  classifier …/models/hbd_hummingbird_classifier_v1.pt
* ok       classifier …/models/hbd_hummingbird_classifier_v2.pt
```

Lines without `*` are optional files the default settings do not use.

If the download stops, run the command again; it continues where it stopped.
If your institution provides a copy of the model files (e.g. on a cluster
file system), point to it: `export HBD_MODELS_URL=/path/to/model/files`.
What the models are and how well they work is described in the
[model card](../reference/model-card.md).

## 3. Process a folder of photos

```bash
hbd detect --input-dir path/to/photos --output-dir results/first_run
```

A progress bar shows the estimated time remaining. On a laptop CPU, expect
about one second per photo. For example, the 163 test photos took 3 minutes.

Useful options:

| Option | Effect |
|---|---|
| `--recursive` | also process photos in sub-folders (e.g. one folder per memory card) |
| `--resume` | after an interruption, continue instead of starting over |
| `--no-report` | do not print the text summary at the end |

## 4. Look at the results

Open `results/first_run/dashboard.html` in a web browser. It shows:

- key figures: photos, photos with birds, photos with hummingbirds, visits;
- activity per day and per hour of the day;
- results per camera;
- detection quality;
- a gallery of crops to check by eye.

[Read the results](../how-to/read-results.md) explains each part.

For your own analysis, use the tables:

- `photos.csv`: one row per photo, including photos without birds, with
  date, time, camera, temperature and bird counts.
- `detections.csv`: one row per detected bird, with its box and the
  hummingbird probability.

Every column is described in the [output reference](../reference/outputs.md).
`run.json` records which software, models and settings produced the results.
Keep it with the tables.

## 5. Check a sample

Before you use the numbers, open the dashboard's **Review** section and look
at the crops:

- **Uncertain classifications:** the classifier could not decide.
- **Lowest detection confidence:** the most likely false detections, such as
  shadows, leaves or people.

If many of them are wrong for your photos, read the model card's limitations
and [Read the results](../how-to/read-results.md#choosing-thresholds) before
changing settings.

## Next steps

- Process a whole season on a computing cluster:
  [Run the pipeline](../how-to/run-pipeline.md).
- Change settings: [Configuration reference](../reference/config.md).
