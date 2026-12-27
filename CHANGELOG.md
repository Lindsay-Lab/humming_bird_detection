# Changelog

Model releases change the pipeline's results. Runs made with different
releases are not directly comparable: rerun all photos with one release
before you compare or pool them.

## Model weights v2 — 2026-12-27

GitHub release `models-v2`.

- **Classifier v2** (`hbd_hummingbird_classifier_v2.pt`) replaces v1 as the
  default. It has three classes, `hummingbird`, `other_bird` and `no_bird`,
  instead of two. v1 called most background patches a hummingbird, because
  it had never seen a crop without a bird.
- **Default hummingbird threshold 0.9** (`classifier.confidence_threshold`,
  was 0.5). The detection threshold stays 0.25.
- **Outputs** (code of 2026-12-15, written with either classifier):
  `detections.csv` gains `class`, `p_other_bird` and `p_no_bird`;
  `photos.csv` gains `num_no_bird`. Boxes called `no_bird` stay in
  `detections.csv` but are not counted as birds anywhere
  (`docs/reference/outputs.md`).
- **Results on the Roboflow validation split** (same cameras as training,
  not held-out): visit recall 0.970 (160/165), visit precision 0.964
  (160/166). With v1: recall 0.988, precision 0.836.
  Details: `docs/reference/detector-evaluation.md`.
- The bird detectors are unchanged and stay in the `models-v1` release.

## Model weights v1 — 2026-12-09

GitHub release `models-v1`.

- Fine-tuned single-class bird detectors: yolo11m and yolo11x, seeds 0–2
  (AGPL-3.0). The default runs the three yolo11m seeds as an ensemble.
- Two-class hummingbird classifier v1, hummingbird vs other bird (MIT).
