# Detector evaluation (fine-tuned vs. COCO)

Evaluation of the fine-tuned 1-class bird detectors against the off-the-shelf
COCO YOLO models on the held-out test set, and the configuration adopted for
release (SPECS.md F9/F10, 2026-12-07). The visit-level evaluation of the v1
and v2 classifiers, and the thresholds adopted with v2 (SPECS.md V11,
2026-12-27), are in [Visit evaluation](#visit-evaluation-and-the-v2-classifier).

## Test set

`data/raw/test_data`: 163 photos from cameras 3, 4 and 5 (January–February
2024), labelled per photo by hand (`data/interim/test_data_labels.csv`):

| Camera | Hummingbird | Other bird only | No bird |
|---|---|---|---|
| 3 | 7 | 6 | 34 |
| 4 | 3 | 12 | 2 |
| 5 | 66 | 0 | 33 |
| **Total** | **76** | **18** | **69** |

None of these photos is in the training data. 116 test photos share a
camera + counter name with a training photo, but their labels disagree for 81
of them, so they are most likely different photos (camera counters restart).
The dataset builder excluded all 116 names anyway.

## Method

`scripts/evaluate_detector.py run` caches each detector's raw output once:
the direct full-frame pass, plus the SAHI 2×1 and 3×2 fallbacks, and the
classifier's P(hummingbird) for every box. `score` then replays the
pipeline's decision rule for each detection threshold and SAHI setting:
use the direct detections if any pass the threshold, otherwise the SAHI ones.
A photo counts as a hummingbird photo if one of its boxes has
P(hummingbird) ≥ 0.5.

- **Bird recall**: share of the 94 photos with a bird in which a bird was detected.
- **FP**: number of the 69 bird-free photos in which a bird was detected.
- **Hummingbird precision and recall**: per photo, detector plus classifier, against the 76 hummingbird photos.
- **CPU s/img** in this table: four evaluations ran in parallel with 6 threads each, including SAHI bookkeeping; uncontended times are in the next section.

Results for every model, threshold and SAHI setting: `reports/detector_eval.csv`
(regenerate with the commands at the end of this page).

## Results (SAHI off)

| Detector | Threshold | Bird recall | FP | HB precision | HB recall | HB F1 | CPU s/img |
|---|---|---|---|---|---|---|---|
| COCO yolo11n (previous default) | 0.3 | 0.20 | 0 | 1.00 | 0.16 | 0.27 | 0.39 |
| COCO yolo11x | 0.2 | 0.72 | 0 | 1.00 | 0.76 | 0.87 | 1.03 |
| COCO yolo11x + yolo26x | 0.2 | 0.80 | 0 | 1.00 | 0.79 | 0.88 | 1.81 |
| Fine-tuned yolo11m, seed 0 | 0.2 | 0.89 | 3 | 0.97 | 0.87 | 0.92 | 0.74 |
| Fine-tuned yolo11m, seeds 1, 2 | 0.2 | 0.89, 0.87 | 3, 3 | 0.97, 0.96 | 0.87, 0.84 | 0.92, 0.90 | 0.70 |
| Fine-tuned yolo11x, seeds 0–2 | 0.2 | 0.88, 0.87, 0.92 | 0, 2, 2 | 1.00, 0.91, 0.94 | 0.86, 0.84, 0.90 | 0.92, 0.88, 0.92 | 1.3–1.5 |
| **Fine-tuned yolo11m, 3 seeds (adopted)** | **0.2** | **0.94** | **4** | **0.96** | **0.92** | **0.94** | 2.15 |

Bird recall per camera for the adopted ensemble: camera 3 1.00, camera 4
1.00, camera 5 0.91 (COCO yolo11x: 0.62, 0.53, 0.79).

## Findings

1. **Fine-tuning closes most of the gap.** Hummingbird recall went from 0.16
   (yolo11n) and 0.76 (COCO yolo11x) to 0.87, and precision stayed at 0.97.
2. **Model size does not matter here.** The fine-tuned yolo11m and yolo11x
   models are within each other's seed spread. With 94 bird photos, the 95 %
   interval on a recall of 0.89 is about ±0.065, so no single model is
   distinguishable from another. yolo11m needs half the CPU time.
3. **SAHI must stay off with the fine-tuned detectors.** The tiled fallback
   added 14–60 false positives on the 69 blank photos (2×1 and 3×2 grids, all
   seeds). The models learned how large a bird is relative to the whole frame,
   and a tile magnifies the scene beyond that. With COCO models SAHI was
   harmless but added little (+0.01–0.04 recall).
4. **The confidence threshold hardly matters between 0.1 and 0.4.** The
   fine-tuned models are confident: the outcome changes by at most two photos.
5. **The remaining misses are camera 5 hummingbirds.** All photos missed by
   single models are hovering, motion-blurred hummingbirds below the feeder
   (e.g. 05_WSCT0442); the 3-seed ensemble still misses 6 of them. This is the
   clearest target for more training labels.
6. **False positives.** Seed 0's three false positives are dark
   shapes at the left frame edge (05_WSCT0382, 0397) and part of a person
   (05_WSCT0475). Two other models flagged a dark shape at the right edge of
   04_WSCT0067 and 0070. Those were taken one minute before and after the
   bananaquit photos 0068/0069 at the same spot, so they may be birds leaving
   the frame, i.e. label errors rather than detector errors.

## Choosing the architecture and the number of seeds

Two settings choose the released detector: `detector.architecture`
(`yolo11m` or `yolo11x`) and `detector.num_seeds` (1–3). Three models were
trained per architecture, identical except for the random seed. With
`num_seeds` > 1 the pipeline runs that many of them on each photo and merges
their boxes (boxes overlapping by IoU ≥ 0.5 count as one bird, keeping the
most confident). Different seeds miss different birds, so the union finds
more of them.

Test set, threshold 0.2, SAHI off. The 3-seed yolo11m row is a real pipeline
run; the other rows come from the cached evaluation, which reproduced that
run exactly.

| Detector | Seeds | Bird recall | FP (of 69) | HB precision | HB recall | HB F1 | Detection s/photo |
|---|---|---|---|---|---|---|---|
| yolo11m | 1 | 0.89 | 3 | 0.97 | 0.87 | 0.92 | 0.12 |
| yolo11m | 2 | 0.93 | 3 | 0.97 | 0.91 | 0.94 | 0.23 |
| **yolo11m** | **3 (default)** | **0.94** | **4** | **0.96** | **0.92** | **0.94** | **0.35** |
| yolo11x | 1 | 0.88 | 0 | 1.00 | 0.86 | 0.92 | 0.23 |
| yolo11x | 2 | 0.90 | 2 | 0.92 | 0.88 | 0.90 | 0.45 |
| yolo11x | 3 | 0.93 | 4 | 0.91 | 0.91 | 0.91 | 0.68 |

Detection time is per photo on one laptop CPU (24 threads, uncontended),
after loading. Reading the photo and its metadata strip adds about 0.8 s per
photo whatever the detector, so the whole pipeline took 0.93 s per photo with
one yolo11m and 1.09 s with three.

Observed impact:

- **More seeds find more birds.** From 1 to 3 yolo11m seeds, hummingbird
  recall rose from 0.87 to 0.92 (6 instead of 10 missed photos). The second
  seed brought most of the gain.
- **More seeds add a few false detections.** Every model's occasional false
  box is kept, so blank photos flagged rose from 3 to 4 and hummingbird
  precision fell from 0.97 to 0.96.
- **yolo11x is not better.** Single models of both sizes lie within each
  other's seed spread (single-seed F1: yolo11m 0.90–0.92, yolo11x 0.88–0.92).
  yolo11x ensembles gained recall but lost more precision. With 94 bird
  photos, differences below about ±0.06 in recall are within noise.

**Recommendation: yolo11m with 3 seeds** (the default). It finds the most
hummingbird photos at precision ≥ 0.95 and adds about 0.2 s per photo. Use
`num_seeds: 1` when run time matters more than the last few percent of
recall, e.g. a first look at a large dataset. There is no case on this test
set for yolo11x.

## Visit evaluation and the v2 classifier

Release v2 replaces the two-class classifier (hummingbird vs bananaquit) with
three classes: `hummingbird`, `other_bird` and `no_bird`
([model card](model-card.md)). This section compares the two classifiers per
**visit**, the unit of the ecological analysis, and gives the reasons for the
adopted thresholds.

### Data and method

- **Frames:** the Roboflow v4 validation split, 1860 frames from all
  validation motion events, blank frames included. These events trained
  neither the v2 classifier nor the detectors (same split, seed 0). They
  come from the same ten cameras as the training frames, so this is **not a
  held-out estimate** for a new camera or site. Held-out visit numbers wait
  for the biologist's labels (SPECS.md V8b/V13).
- **v1 is optimistic here:** its random crop split put some of these frames
  into its training.
- **Labels:** 309 frames with a labelled hummingbird, forming 165 hummingbird
  visits under the configured visit rule (`visits` in `pipeline.yaml`).
- **Run:** `scripts/evaluate_visits.slurm` runs the pipeline (yolo11m × 3
  seeds, background filter off) once per classifier at detection threshold 0.05. `evaluate_visits.py
  score` then replays the decision rule for each pair of detection and
  hummingbird thresholds. A labelled visit is found if one of its frames has
  a predicted hummingbird box matching a labelled hummingbird box
  (IoU ≥ 0.3) inside a predicted hummingbird visit. Intervals are Wilson
  95 %.
- **Reports:** `reports/visit_eval_v1/`, `reports/visit_eval_v2/`; grid
  detection 0.1–0.6 × hummingbird 0.3–0.95. A finer grid (detection from
  0.05, hummingbird 0.1–0.99), the v1+v2 ensembles and `min_photos` 2 were
  scored from the same run files.

### Results

| Classifier | Detection / hummingbird threshold | Visit recall | Visit precision | Photo recall | Photo precision |
|---|---|---|---|---|---|
| v1 | 0.25 / 0.5 (v1 default) | 163/165 = 0.988 [0.957, 0.997] | 163/195 = 0.836 [0.778, 0.881] | 0.990 | 0.845 |
| v1 | 0.25 / 0.9 | 162/165 = 0.982 [0.948, 0.994] | 162/182 = 0.890 [0.836, 0.928] | 0.987 | 0.900 |
| v2 | 0.25 / 0.5 | 160/165 = 0.970 [0.931, 0.987] | 160/168 = 0.952 [0.909, 0.976] | 0.981 | 0.953 |
| **v2 (adopted)** | **0.25 / 0.9** | **160/165 = 0.970 [0.931, 0.987]** | **160/166 = 0.964 [0.923, 0.983]** | **0.977** | **0.959** |
| v2 | 0.6 / 0.9 | 160/165 = 0.970 [0.931, 0.987] | 160/164 = 0.976 [0.939, 0.990] | 0.968 | 0.974 |

### Visit findings

1. **v2 removes most background false positives.** Boxes on no labelled bird
   called hummingbird, at 0.25 / 0.9: v1 53, v2 21. At each classifier's
   default, v1 makes 32 false hummingbird visits and v2 at the adopted
   setting 6.
2. **v2 finds 3 fewer visits than v1 at its default (0.25 / 0.5).** All 5
   visits v2 misses are
   single-frame visits:

   | Frame | Camera | Cause | Detection confidence | P(hummingbird) v1 / v2 |
   |---|---|---|---|---|
   | 02_WSCT0008 | 2 | no box | — | — |
   | 13_WSCT0141 | 5 | weak box | 0.074 | 1.00 / 1.00 |
   | 01_WSCT0796 | 1 | v2 classifier: `no_bird` | 0.713 | 0.998 / 0.233 |
   | 10_WSCT0311 | 1 | v2 classifier: `no_bird` | 0.472 | 0.988 / 0.000 |
   | 04_WSCT0675 | 4 | v2 classifier: `other_bird` | 0.900 | 0.960 / 0.004 |

   v2 rejects 2 of these 3 with near certainty, so no threshold recovers
   them. Box size does not explain them: 4 of the 5 boxes are below the
   85th percentile of labelled hummingbird box area. The crops are not yet
   inspected.
3. **Ensembles of v1 and v2 do not pay.** Mean, maximum and geometric mean
   of the two P(hummingbird) values, at each recall level, are at most one
   false visit better than the better single classifier, at twice the
   classifier cost.
4. **`visits.min_photos` must stay 1.** With 2, recall falls to 91/165: many
   hummingbird visits are a single frame.
5. **The detection threshold must stay 0.25.** On this split, 0.6 removes
   2 false visits. On the held-out test set it loses detections:

   | Detection threshold | Bird photos detected (of 94) | Blank photos flagged (of 69) | Hummingbird photos found (of 76) |
   |---|---|---|---|
   | 0.25 | 0.936 | 4 | 70 |
   | 0.4 | 0.915 | 2 | 68 |
   | 0.5 | 0.904 | 1 | 67 |
   | 0.6 | 0.872 | 1 | 64 |

   Yolo11m × 3 seeds, SAHI off, from `reports/eval_cache`. The hummingbird
   column uses the v1 classifier at 0.5; the first two columns do not depend
   on the classifier. The losses are mostly camera 5's motion-blurred
   hummingbirds (camera 5 bird recall 0.909 at 0.25, 0.818 at 0.6).

### Choice of thresholds

The hummingbird threshold minimises missed plus false hummingbird visits,
counted equally, on the validation split: 0.9 gives 5 + 6 = 11, against
13 at 0.5. The detection threshold stays 0.25 by visit finding 5. The target of
visit recall ≥ 0.99 is not reached; it stays the target for the next
release (SPECS.md V11, decisions dec-28536710, dec-74394579, dec-16210948,
dec-21887828).

Both thresholds were chosen on the frames they are reported on, so expect
somewhat lower numbers on new data. The differences between neighbouring
settings are 1–2 visits, inside the intervals.

### Steps toward visit recall ≥ 0.99

- **Inspect the 3 crops v2 rejects** (finding 2) and add similar crops to
  the classifier's training data if they are valid hummingbirds.
- **Label the detector misses** on cameras 2 and 5 and retrain the detector
  with them (SPECS.md V9/V13).
- **Score v2 on the held-out test set.** The test cache holds v1
  probabilities only.
- **Report the missed visits from `evaluate_visits.py score` directly**, so
  each evaluation lists them without a separate script.

## Adopted configuration

| Setting | Value | Reason |
|---|---|---|
| `detector.architecture` | `yolo11m` | as accurate as yolo11x at half the cost |
| `detector.num_seeds` | 3 | highest recall; see above |
| `detector.confidence_threshold` | 0.25 | highest recall without additional false positives; up to v1 the configured 0.2 acted as 0.25 (YOLO's floor). Higher values lose held-out hummingbird photos ([finding 5](#visit-findings)) |
| `detector.slice_grid` | `null` (SAHI off) | finding 3 |
| `classifier.model` | `hbd_hummingbird_classifier_v2.pt` (v2, 2026-12-27) | far fewer background false positives ([visit evaluation](#visit-evaluation-and-the-v2-classifier)) |
| `classifier.confidence_threshold` | 0.9 (v1: 0.5) | fewest missed + false visits on the validation split |
| `visits` | `rule: gap`, `max_gap_seconds: 60`, `split_by_hummingbird: true`, `min_photos: 1` | the configured visit rule, used for labels and predictions alike; `min_photos: 2` loses 74 of 165 visits |
| `background_filter.enabled` | `false` | both visit runs had it off; not yet compared on the validation split. With v2's `no_bird` class it is less needed (SPECS.md V3) |

Seeds are used in order 0, 1, 2. Seed 0 of each architecture was not chosen
by its test score; all seeds were trained identically.

## Caveats

- The thresholds and the model choice were judged on the same 163 photos
  they are reported on. The seed was chosen on validation data, but expect
  somewhat lower numbers on new data.
- 70 % of the test bird photos come from camera 5. Cameras 3 and 4 contribute 28.
- All non-hummingbirds in the training data are bananaquits. Species the
  detector never saw may be missed more often.

## Reproduce

```bash
for w in models/YOLO/bird_detector_*.pt models/YOLO/yolo11{n,x}.pt models/YOLO/yolo26x.pt; do
  python scripts/evaluate_detector.py run --weights "$w" --images data/raw/test_data --out reports/eval_cache
done
python scripts/evaluate_detector.py score --cache reports/eval_cache \
  --labels data/interim/test_data_labels.csv --out reports/detector_eval.csv
```
