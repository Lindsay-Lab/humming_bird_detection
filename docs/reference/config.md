# Configuration reference

All settings live in `data/interim/pipeline.yaml`. Values marked **TUNABLE** are the first candidates for adjustment when adapting the pipeline to a new camera setup.

## `image`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `margin_px` | int | `272` | **TUNABLE.** Height (in pixels) of the camera metadata strip at the bottom of each image. Cropped before detection. Measure the strip height for your specific camera model. |
| `input_extension` | str | `".jpg"` | File extension glob used by `process_directory`. Case-insensitive (both `.jpg` and `.JPG` are always matched). |

## `detector`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `architecture` | str | `"yolo11m"` | **TUNABLE.** Released fine-tuned detector: `yolo11m` or `yolo11x`. Equally accurate on the test set; `yolo11x` takes twice the detection time. Ignored when `model` is set. |
| `num_seeds` | int | `3` | **TUNABLE.** Number of seed models of `architecture` run on each photo (1–3, seeds 0, 1, 2 in order). Their boxes are merged by non-maximum suppression at `nms_iou_threshold`. More seeds find more birds and add a few false detections; see [the evaluation](detector-evaluation.md#choosing-the-architecture-and-the-number-of-seeds). |
| `model` | str, list or `null` | `null` | Explicit detector weight file in `models/YOLO/` (or a path). When set, it replaces `architecture`/`num_seeds`, e.g. a COCO model (`yolo11x.pt`) with `bird_class_id: 14`. A list of files runs them as an ensemble, like `num_seeds` > 1. |
| `model_dir` | str | `"models/YOLO"` | Directory of the detector weights, relative to the project root. |
| `bird_class_id` | int | `0` | Class index of "bird": `0` for the released 1-class detector, `14` for COCO models. |
| `confidence_threshold` | float | `0.25` | **TUNABLE.** Minimum detector confidence. Up to release v1 the configured 0.2 had no effect: YOLO applied its own floor of 0.25, so the evaluation's thresholds below 0.25 all scored as 0.25 ([evaluation](detector-evaluation.md)). Since 2026-12-15 the configured value is passed to YOLO; 0.25 reproduces the v1 results. |
| `imgsz` | int | `640` | Detector input size in pixels; the released detector was trained at 640. Larger values lowered recall on close birds. |
| `slice_grid` | `[cols, rows]` or `null` | `null` | SAHI tiled fallback, run only when the whole-photo pass finds no bird. **Keep `null` with the released detector:** tiles cause many false detections on blank photos. `[3, 2]` helped COCO models find small, distant birds. The `--no-tiling` option forces `null`. |
| `slice_size` | int or `null` | `null` | Legacy fixed tile size in pixels; ignored when `slice_grid` is set. |
| `overlap_ratio` | float | `0.2` | Fractional overlap between adjacent SAHI tiles. |
| `nms_iou_threshold` | float | `0.5` | IoU above which two boxes count as one bird, when merging boxes from adjacent SAHI tiles or from the seed models of an ensemble; ~0.3 if two nearby birds are merged. |
| `device` | str | `"auto"` | **TUNABLE.** Torch device: `auto` (first available of CUDA, MPS, CPU), `cpu`, `cuda`, `cuda:N`, `mps`. An unavailable accelerator raises an error instead of falling back to CPU. |

## `metadata`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `ocr_all_photos` | bool | `true` | **TUNABLE.** Read date, time and camera from the metadata strip of every photo, blanks included, so the recording span of each camera (first to last photo) and days without birds are known. `false` reads it only on photos with birds; blank rows then have `status = ocr_skipped` and no timestamp. If the key is absent, it behaves as `false` (the behaviour before release v1). |
| `time_source` | str | `"exif"` | `exif`: capture time from the photo's EXIF `DateTimeOriginal` (seconds precision), falling back per photo to the OCR strip (minute precision). `ocr`: the strip only, for a batch whose EXIF clock is wrong. `photos.csv` column `time_source` records which source each photo used. |
| `night_saturation` | float | `0.05` | **TUNABLE.** A photo whose flash did not fire is labelled `night` when its mean HSV saturation (0–1) is below this value (grey infrared frames). Day frames of camera 1 measured ≥ 0.25. |
| `night_brightness` | float | `0.15` | **TUNABLE.** … or when its mean brightness (0–1) is below this value. Day frames of camera 1 measured ≥ 0.39. A fired flash always means `night`. |

## `classifier`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `model` | str | `"hbd_hummingbird_classifier_v2.pt"` | Classifier weight file in `models/` (`hbd models download`). v2 has three classes (hummingbird, other bird, no bird); `hbd_hummingbird_classifier_v1.pt` is the previous two-class model. The pipeline stops if it is missing; it never runs an untrained classifier. |
| `model_dir` | str | `"models"` | Directory containing the classifier checkpoint. |
| `image_size` | int | `224` | Input size fed to EfficientNetV2-S. Do not change unless you retrain with a different input resolution. |
| `hummingbird_label` | int | `1` | Numeric label assigned to positive (hummingbird) predictions. |
| `confidence_threshold` | float | `0.9` | **TUNABLE.** Minimum P(hummingbird) to classify a box as hummingbird; below it, the more probable of other bird and no bird. 0.9 gives the fewest missed plus false visits with v2 ([evaluation](detector-evaluation.md#visit-evaluation-and-the-v2-classifier)); v1 used 0.5. |
| `device` | str | `"auto"` | **TUNABLE.** Torch device for the classifier; same values as `detector.device`. |

## `training`

Used by `scripts/train_classifier.py` and overridable via CLI flags.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `base_model` | str | `"efficientnet_v2_s"` | **TUNABLE.** Backbone architecture. |
| `epochs` | int | `30` | **TUNABLE.** Total training epochs. |
| `batch_size` | int | `32` | **TUNABLE.** Batch size. Scale LR linearly when changing (`new_lr = old_lr * new_bs / old_bs`). |
| `learning_rate` | float | `0.0003` | **TUNABLE.** Head-phase learning rate. |
| `weight_decay` | float | `0.0001` | L2 regularisation. |
| `val_split` | float | `0.2` | Fraction of data reserved for validation (when val_dir is not supplied). |
| `early_stopping_patience` | int | `5` | Stop training if val loss does not improve for this many epochs. |

## `background_filter`

Optional. Drops detector boxes whose pixels do not differ from the scene
background: the per-pixel median of `k` other photos of the same camera and
the same light regime (`photos.csv` `light`: day or night). Targets static
false positives such as the feeder's glass or a wall edge. Off by default.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `false` | **TUNABLE.** Switch the filter on. |
| `k` | int | `8` | Photos whose median forms the background. |
| `min_neighbours` | int | `4` | With fewer usable photos the box is kept (`bg_status = too_few_neighbours`). |
| `min_separation_seconds` | number | `120` | Photos closer in time are not used (same burst; a bird that stays would become background). |
| `max_span_seconds` | number | `1800` | Photos further away are not used (light changes over the day). |
| `thumb_width` | int | `544` | Width in pixels at which photos are compared. |
| `pixel_threshold` | number | `0.10` | **TUNABLE.** A pixel counts as changed when it differs from the background by more than this (0–1 scale, after matching overall brightness). |
| `min_changed_fraction` | number | `0.05` | **TUNABLE.** A box with a smaller fraction of changed pixels is dropped. |
| `protect_confidence` | number | `0.7` | **TUNABLE.** Boxes with detection confidence at or above this are never dropped. |
| `cache_size` | int | `256` | Decoded thumbnails kept in memory. |

## `visits`

Groups the bird photos of each camera into visits (`visits.csv`, `is_duplicate`,
`visit_id`). See [Visits](outputs.md#visits).

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `rule` | str | `"gap"` | **TUNABLE.** `gap`: a photo joins the current visit when it is at most `max_gap_seconds` after the visit's previous photo. `window`: at most `window_seconds` after the visit's first photo. |
| `max_gap_seconds` | number | `60` | **TUNABLE.** Gap rule. On camera 1 the median gap between consecutive photos was 2 s and 85 % of gaps were ≤ 60 s. |
| `max_duration_seconds` | number or null | `null` | Gap rule: a visit never lasts longer than this; `null` = no cap. |
| `window_seconds` | number | `18` | Window rule only. |
| `fallback_rule` | str | `"window"` | Rule for comparisons involving a photo without EXIF capture time (minute precision from the strip). |
| `fallback_seconds` | number | `59` | Limit of the fallback rule. Window 59 s = one visit per camera-minute. |
| `split_by_hummingbird` | bool | `true` | Hummingbird photos form visits only with hummingbird photos, other-bird photos only with each other. |
| `hummingbird_rule` | str | `"any"` | **TUNABLE.** When a visit is a hummingbird visit: `any` (≥ `min_photos` hummingbird photos), `majority` (more than half of its photos), `mean_p` (mean of each photo's highest P(hummingbird) ≥ `p_threshold`). Matters only with `split_by_hummingbird: false`, where one visit can hold photos of both kinds. |
| `min_photos` | int | `1` | **TUNABLE.** A visit with fewer photos is never a hummingbird visit. `2` suppresses single-frame false positives, and loses single-frame visits. |
| `p_threshold` | number | `classifier.confidence_threshold` | Threshold of the `mean_p` rule. |

A config with the older `deduplication` section (`window_seconds`,
`split_by_hummingbird`) still loads; it maps to `rule: window`.

## `suspected_duplicates`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `window_seconds` | int | `60` | **TUNABLE.** Photos within this time window at the same camera with identical bird-composition signatures are grouped for `ceil(N/3)` reduction. Default 60 groups photos taken in the same clock minute. |

## `preprocessing`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `pad_fraction` | float | `0.10` | **TUNABLE.** Fractional padding added around each detected bounding box before cropping the bird patch. 0.10 adds 10 % padding on each side. |
