# Output reference

`hbd detect --output-dir RUN` writes one directory per run:

| File | Content |
|---|---|
| `photos.csv` | one row per photo, **including photos without birds** |
| `detections.csv` | one row per detected bird |
| `visits.csv` | one row per visit: bird photos of one camera close in time |
| `dashboard.html` | overview of the run: key figures, charts, review gallery. Self-contained; opens offline |
| `report.txt` | the text summary printed at the end of the run |
| `run.json` | provenance: software, model files and checksums, full configuration, timing, counts, warnings |

While a run is in progress, `photos.partial.csv` and `detections.partial.csv`
grow photo by photo. `--resume` continues from them after an interruption. A
finished run removes them.

The two tables join on `filename`. Empty cells mean "not available", for
example a temperature that OCR could not read.

## `photos.csv`

Use this table for anything that needs every photo, including those without
birds: each camera's recording span, days without birds, or data quality. It
is the only table that contains blank photos. The photo count itself is not a
measure of effort, because the cameras fire on any movement (see
[Read the results](../how-to/read-results.md#photos-are-not-a-measure-of-effort)).

| Column | Type | Meaning |
|---|---|---|
| `filename` | text | photo file name; with `--recursive`, the path relative to the input directory (e.g. `card2/03_WSCT0001.JPG`) |
| `datetime` | ISO time | capture time as `YYYY-MM-DDTHH:MM:SS`. From the photo's EXIF `DateTimeOriginal` (seconds) when present, else from the strip's `date` + `time` (seconds `00`); `time_source` says which. Empty if neither is readable |
| `time_source` | text | `exif` (seconds precision) or `ocr` (minute precision, from the metadata strip); empty without a time. `metadata.time_source: ocr` forces the strip |
| `light` | text | `night` when the flash fired (EXIF `Flash`), or when the frame is grey (mean saturation < `metadata.night_saturation`) or dark (mean brightness < `metadata.night_brightness`); else `day`. Flash photos show birds bleached white |
| `date` | text | date read from the photo's metadata strip, e.g. `07 APR 2025` |
| `time` | text | time read from the strip, e.g. `06:32 AM` |
| `temperature` | number | temperature printed by the camera, °F (sensor in the housing, so sunlight on the camera raises it) |
| `camera` | text | camera name printed on the strip, e.g. `CAMERA 3` |
| `status` | text | processing outcome, see [Photo status](#photo-status) |
| `has_bird` | true/false | at least one bird detected |
| `has_hummingbird` | true/false | at least one detected bird classified as a hummingbird |
| `num_total_birds` | integer | birds detected in the photo |
| `num_hummingbirds` | integer | of these, classified as hummingbird |
| `num_other` | integer | of these, classified as another bird |
| `num_no_bird` | integer | detector boxes the classifier called `no_bird`; not counted in `num_total_birds` |
| `detector_pass` | text | which detector pass produced the result: `direct` (whole photo), `sahi` (tiled fallback, only if enabled), `none` (no bird) |
| `num_detections` | integer | boxes returned by the detector after the background filter (`num_total_birds` + `num_no_bird`) |
| `num_background_dropped` | integer | boxes the background filter removed (0 when it is off) |
| `image_width` | integer | photo width in pixels |
| `image_height` | integer | photo height in pixels, including the metadata strip |
| `seconds` | number | processing time for this photo |
| `ocr_repairs` | text | metadata fields that OCR misread and the pipeline corrected (e.g. `time`), comma-separated; empty if none. See [OCR repairs](#ocr-repairs) |
| `mean_detection_conf` | number 0–1 | mean detector confidence over the birds in the photo; empty for blank photos |
| `max_detection_conf` | number 0–1 | highest detector confidence in the photo |
| `mean_classifier_certainty` | number 0.5–1 | mean certainty of the classifier in the label it gave (1 = fully certain, 0.5 = undecided), over the birds in the photo |
| `max_classifier_certainty` | number 0.5–1 | highest such certainty in the photo |
| `is_duplicate` | true/false | the photo belongs to a visit that started with an earlier photo. See [Visits](#visits) |
| `visit_id` | text | the visit the photo belongs to (`<camera>\|<stream>\|<number>`, joins with `visits.csv`); empty for blank photos |
| `is_suspected_duplicate` | true/false | within one camera and clock minute, several photos show the same number of hummingbirds and other birds; all but ⌈N/3⌉ of them are flagged |

### Photo status

| Value | Meaning | What to do |
|---|---|---|
| `ok` | photo read; date, time and camera found | — |
| `ocr_incomplete` | date, time or camera could not be read | check the photo; the bird results are still valid |
| `ocr_skipped` | blank photo, and `metadata.ocr_all_photos` is `false` | expected with that setting |
| `unreadable` | the file is not a readable image (truncated copy, not a JPEG) | re-copy the file from the card |
| `error` | processing raised an error; the run continued | see the log; rerun the photo |

## `detections.csv`

One row per detected bird. A photo without birds has no row here.

| Column | Type | Meaning |
|---|---|---|
| `filename` | text | photo the bird is in (joins with `photos.csv`) |
| `datetime`, `date`, `time`, `temperature`, `camera` | | as in `photos.csv` |
| `bird_index` | integer | number of the bird within the photo, from 0 |
| `bbox_x1`, `bbox_y1` | integer | top-left corner of the bird's box, pixels in the full photo |
| `bbox_x2`, `bbox_y2` | integer | bottom-right corner of the box |
| `detection_confidence` | number 0–1 | detector confidence that the box holds a bird |
| `classification_confidence` | number 0–1 | **P(hummingbird)** from the classifier (same as `p_hummingbird`). High for hummingbirds and low for other birds, so it is *not* a certainty. Do not average it over both classes |
| `class` | text | the classifier's call: `hummingbird` when P(hummingbird) ≥ `classifier.confidence_threshold`, else the more probable of `other_bird` and `no_bird`. `no_bird` boxes are detector false positives: they stay in this table but are not counted as birds anywhere |
| `p_hummingbird` | number 0–1 | P(hummingbird) |
| `p_other_bird` | number 0–1 | P(other bird); with a two-class (v1) classifier 1 − P(hummingbird) |
| `p_no_bird` | number 0–1 | P(no bird); empty with a two-class (v1) classifier, which has no such class |
| `is_hummingbird` | true/false | `class` is `hummingbird` |
| `bg_changed_fraction` | number 0–1 | share of the box's pixels that differ from the background; empty when not computed |
| `bg_status` | text | background filter outcome for the box: `off`, `kept`, `protected` (confidence ≥ `protect_confidence`), `too_few_neighbours` (kept, fail open). Dropped boxes do not appear |
| `ocr_repairs` | text | as in `photos.csv` |
| `is_duplicate` | true/false | as in `photos.csv` (the same value for every bird in a photo) |
| `visit_id` | text | as in `photos.csv` |
| `is_suspected_duplicate` | true/false | as in `photos.csv` |

## `visits.csv`

One row per visit. A visit is a run of bird photos of one camera close in time,
formed by the rule in the `visits` configuration (see [Visits](#visits)).

| Column | Type | Meaning |
|---|---|---|
| `visit_id` | text | `<camera>\|<stream>\|<number>`; joins with `photos.csv` and `detections.csv` |
| `camera` | text | camera name from the metadata strip |
| `stream` | text | `hummingbird` or `other` with `visits.split_by_hummingbird: true`; else `bird` |
| `start`, `end` | ISO time | capture time of the first and last photo |
| `duration_seconds` | number | `end` − `start` |
| `n_photos` | integer | photos in the visit |
| `n_hummingbird_photos` | integer | of these, photos with a bird classified as hummingbird |
| `max_p_hummingbird` | number 0–1 | highest P(hummingbird) of any bird in the visit |
| `mean_p_hummingbird` | number 0–1 | mean over photos of each photo's highest P(hummingbird) |
| `is_hummingbird_visit` | true/false | the visit counts as a hummingbird visit under `visits.hummingbird_rule` and `visits.min_photos` |
| `rule` | text | rule that joined its photos: `gap`, `window`, `fallback` (photos timed by OCR only), combined with `+`; empty for a one-photo visit |
| `time_source` | text | `exif` if every photo had an EXIF time, else `ocr` |
| `light` | text | most common `light` of its photos |
| `first_photo` | text | file name of the visit's first photo |

## `run.json`

| Field | Meaning |
|---|---|
| `run_record_version` | version of this format |
| `started`, `finished`, `duration_seconds` | wall-clock times of the run (a resumed run reports the last session) |
| `input_dir`, `output_dir` | absolute paths |
| `outputs` | files written into the run directory |
| `options` | command-line options that change results (`recursive`, `resume`, `no_tiling`, …) |
| `software` | package version, git commit (`-dirty` = uncommitted changes), Python, platform, torch, ultralytics, sahi, easyocr versions |
| `models` | for each model file: file name, path, size and SHA-256. Roles: `detector` (one model) or `detector_1`, `detector_2`, … (seed ensemble), and `classifier`. Compare with the release checksums to confirm which models produced the results |
| `config` | the full configuration used, including command-line overrides |
| `results` | counts: `photos`, `photos_by_status`, `photos_with_bird`, `photos_with_hummingbird`, `photos_blank`, `detector_pass`, `no_bird_detections` (three-class classifier only), `bird_detections`, `hummingbird_detections`, `photos_flagged_duplicate`, `photos_flagged_suspected_duplicate`, `seconds_per_photo_mean`, `first_photo`, `last_photo`, `cameras` |
| `warnings` | number of warnings logged and the first 50 messages |

## Notes

### Visits

Camera traps take bursts of photos, so one visit usually yields several
photos. The `visits` configuration groups the bird photos of each camera:

- `rule: gap` (default): a photo joins the current visit when it was taken at
  most `max_gap_seconds` (default 60 s) after the visit's previous photo, and,
  if `max_duration_seconds` is set, at most that long after its first photo.
- `rule: window`: a photo joins when it was taken at most `window_seconds`
  after the visit's first photo (the rule before this release).
- Photos without an EXIF capture time carry only the minute from the
  metadata strip. Comparisons involving such a photo use `fallback_rule` and
  `fallback_seconds` (default: window 59 s, one visit per camera-minute).

With `split_by_hummingbird: true` (default), hummingbird photos form visits
only with other hummingbird photos, and photos of other birds only with each
other. `is_duplicate` marks every photo of a visit after its first. The
dashboard counts a hummingbird **visit** as a hummingbird photo with
`is_duplicate = false`. The rule does not check whether the photos show the
same bird.

A configuration with the older `deduplication` section still works: it maps
to `rule: window` with its `window_seconds`.

### OCR repairs

The metadata strip is read by OCR. Characters it commonly confuses (`I`/`1`,
`S`/`5`, …) are corrected when the result would otherwise not be a valid date
or time, and the corrected field is named in `ocr_repairs`. Photos where a
field stayed unreadable get `status = ocr_incomplete`.
