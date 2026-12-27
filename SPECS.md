# Detector fine-tuning — implementation checklist

Goal: replace the COCO `yolo11n` + 45-tile SAHI detector with a detector
fine-tuned on the labelled camera-trap set (~10k full frames on the cluster:
1170 hummingbird, 2524 other bird, rest blank). SAHI stays only as a coarse
fallback of a few tiles.

Done when: the fine-tuned detector beats the COCO `yolo11x` baseline on
`data/raw/test_data` (photo-level recall 0.72 at 0 false positives, measured
2026-12-02), the pipeline uses it by config, and the test-set rerun is reported.

One exit criterion per item. Tick an item only after running its verification.

## Settled (2026-12-02)

- Detector input stays at 640 px; larger inputs lowered recall (11x: 0.72 at
  640, 0.60 at 1280).
- SAHI only as a fallback, with a few tiles set by a column × row grid instead
  of a pixel size.
- Detector classes (F1, dec-51975008): one class `bird`. Hummingbird vs other stays with the
  EfficientNetV2-S classifier. Both labelled classes map to `bird` in training.
- Split unit (F1): motion events. Consecutive WSCT numbers of one camera with
  no large gap form a group; no group spans two splits.
- Blank-frame share (F1): 25–30 % of training images (~1500 of ~6300 blanks);
  raise it if fine-tuned models produce false positives on blank frames.
- The fine-tuning data is Roboflow `label-birdfeeder-camera-observations`
  version 4, YOLOv11 export (facts under F6).

## Open

- [x] **F1 · Rule on the design forks** — detector classes (1-class `bird` +
  classifier, or 2-class `hummingbird`/`other_bird`), split unit (motion
  event, or held-out camera), blank-frame share in training.
  *Exit:* the three rulings are recorded under "Settled".
  touches: SPECS.md
  depends: —
  model: user
  needs: ruling
  verify: manual: "Settled" lists the class scheme, the split unit and the blank-frame share

- [x] **F2 · Detector at 640 px with coarse SAHI** — `detector.py` takes `imgsz`,
  `slice_grid: [cols, rows]`
  (tile size derived from the grid and the overlap). Direct pass first, SAHI
  only when it finds nothing, without SAHI's repeated full-image pass.
  `pipeline.yaml`: `yolo11x.pt`, `imgsz: 640`, `slice_grid: [3, 2]`,
  `confidence_threshold: 0.2`. The old `slice_size` key still loads.
  *Exit:* the detector tests cover the grid arithmetic against SAHI's slicer,
  `imgsz` and the legacy key, and pass.
  touches: humming_bird_detection/models/detector.py, humming_bird_detection/config.py, data/interim/pipeline.yaml, tests/test_detector.py, tests/test_config.py
  depends: —
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_detector.py tests/test_config.py -q

- [x] **F3 · Test-set ground truth as a file** — photo-level labels for the
  163 frames (`none`, `hummingbird`, `other`), built from
  `output/test_data_run/manual-review.md` plus the pipeline's correct
  detections. Prefixes `04_`/`05_` corrected, 05_WSCT0399 = hummingbird,
  03_WSCT1155 = none.
  *Exit:* the user confirms the CSV, which has 163 rows.
  touches: data/interim/test_data_labels.csv, scripts/build_test_labels.py, tests/test_build_test_labels.py, .gitignore
  depends: —
  model: claude-sonnet-5-5
  review: yes
  verify: manual: the user confirms data/interim/test_data_labels.csv (163 rows; 94 with a bird)

- [x] **F4 · Dataset inspection script** — reads the Roboflow export and reports
  image resolution (whether Roboflow downscaled it), class names and counts, how
  `nobird` is encoded, boxes inside the 272 px metadata strip, recoverable
  original filenames (camera prefix, WSCT number), and overlap with
  `data/raw/test_data`.
  *Exit:* the script runs on a fixture export (built in the test) and writes the report as JSON.
  touches: scripts/inspect_detection_dataset.py, tests/test_inspect_detection_dataset.py
  depends: —
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_inspect_detection_dataset.py -q

- [x] **F5 · Fetch the labels and run the inspection** — Roboflow version 4,
  YOLOv11 format. `scripts/fetch_roboflow_labels.py` reads only the labels and
  sampled image headers out of the remote export zip by HTTP range requests,
  then `inspect_detection_dataset.py` runs on that copy. The agent's sandbox
  blocks api.roboflow.com, so the user runs it or allows the domain.
  *Exit:* the report shows resolution, classes, `nobird` encoding and
  test-set overlap.
  touches: reports/detection_dataset_inspection.json, scripts/fetch_roboflow_labels.py, scripts/inspect_detection_dataset.py, tests/test_inspect_detection_dataset.py
  depends: F4
  model: user
  needs: work
  verify: manual: reports/detection_dataset_inspection.json lists resolution, class counts, nobird encoding and test-set overlap

- [x] **F6 · Detection dataset builder** — reads Roboflow v4 (labels-only copy
  in `data/raw/roboflow_v4_labels`, images on the cluster). Facts from
  `reports/detection_dataset_inspection.json` (2026-12-03): 9424 full-resolution
  frames (8704×4896), classes `bananaquit`/`hummingbird`, no `nobird` class,
  5065 frames without boxes, no augmentation copies.
  The builder maps both classes to `bird`; crops the 272 px metadata strip and
  clips boxes (376 reach into it); drops degenerate boxes (side < 16 px at full
  resolution) and lists them; downscales to a 1920 px long side; excludes test
  frames by name (116 of 163 share a camera + WSCT name, so 1.2 % of the data;
  labels disagree on 81 of them, so they are probably other photos with reused
  counter names, but exclusion costs little).
  Motion events: WSCT numbers are dense (1–1000 per camera), so a number gap
  marks no event. A group is a run of bird frames with at most 2 blank frames
  between them (316 runs, median 6 frames); the blank stretches between runs
  are cut into groups of 20 frames. Camera 09 holds two photos per number for
  459 numbers (different labels, so two card rounds); a group key of
  (camera, number) keeps both rounds in one group. Image identity is the full
  Roboflow filename, not the camera + WSCT name.
  It splits groups with a fixed seed (no group in two splits), subsamples blanks
  to the F1 share, and writes `dataset.yaml` plus a manifest (image → split,
  group, box count). Dry run on the labels-only copy (2026-12-03): 729 groups,
  5958 frames kept (train 4745 / val 1214), val holds 20.4 % of bird frames,
  blanks 27.5 % per split, 7 sliver boxes dropped, no group in two splits.
  *Exit:* tests show no group across splits, no test frame in any split, both
  camera-09 copies kept apart by filename, boxes correct after the strip crop,
  and the blank share hits the target.
  touches: scripts/prepare_detection_data.py, scripts/prepare_detection_data.slurm, tests/test_prepare_detection_data.py
  depends: F1, F5
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_prepare_detection_data.py -q

- [x] **F7 · Training script and SLURM job** — Ultralytics fine-tuning from
  COCO weights (`yolo11m`, `yolo11x`), `imgsz=640`, no vertical flip, scale
  jitter 0.3, AdamW lr0 1e-3 with cosine decay, early stopping (patience 20),
  wandb logging. A SLURM array runs both sizes × 3 seeds. It writes weights plus a
  metadata JSON (dataset manifest hash, split seed, git commit, val mAP per
  class) to `models/YOLO/`, with the same layout as the classifier.
  *Exit:* a 1-epoch smoke run on a test fixture writes weights and metadata.
  touches: scripts/train_detector.py, scripts/train_detector.slurm, tests/test_train_detector.py, scripts/README.md, .gitignore
  depends: F6
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_train_detector.py -q -m integration

- [x] **F8 · Build the dataset and train on the cluster** — both model sizes,
  3 seeds each.
  *Exit:* six weight files with metadata copied to `models/YOLO/`.
  touches: models/YOLO/**
  depends: F7
  model: user
  needs: work
  verify: manual: models/YOLO holds 6 fine-tuned weight files, each with its metadata JSON

- [x] **F9 · Evaluation script** — on the F3 labels: photo-level bird recall
  and false positives per threshold, hummingbird precision and recall end to end
  (detector + classifier), per-camera breakdown, CPU
  seconds per image, with SAHI off / 2×1 / 3×2. Baselines: COCO `yolo11n`,
  `yolo11x`, and the 11x + 26x ensemble.
  *Exit:* the script reproduces the COCO `yolo11x` baseline (R = 0.72 at 0.3,
  0 FP).
  touches: scripts/evaluate_detector.py, tests/test_evaluate_detector.py, reports/eval_cache/**
  depends: F2, F3
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_evaluate_detector.py -q

- [x] **F10 · Evaluate and choose the detector** — run F9 on the F8 weights (decision dec-15319779).
  *Exit:* a report names the adopted weights, threshold, and SAHI grid.
  Adopted (2026-12-07): fine-tuned yolo11m seed 0, threshold 0.2, SAHI off
  (SAHI adds 14–60 false positives on blank photos with fine-tuned models).
  touches: docs/reference/detector-evaluation.md
  depends: F8, F9
  model: claude-sonnet-5-5
  review: yes
  verify: manual: docs/reference/detector-evaluation.md compares all weights against the baselines and names the adopted configuration

- [x] **F11 · Adopt and rerun** — set the chosen weights and parameters in
  `pipeline.yaml`, rerun `data/raw/test_data`, update the docs.
  *Exit:* the new `observations_per_photo.csv` is scored against F3, and the
  docs describe the fine-tuned detector.
  Result: HB recall 0.20 → 0.87, precision 0.94 → 0.97, bird recall 0.25 →
  0.89, identical to the cached evaluation.
  touches: data/interim/pipeline.yaml, output/test_data_run_ft/**, docs/**, README.md, tests/test_config.py
  depends: F10
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection python scripts/evaluate_detector.py score --predictions output/test_data_run_ft/photos.csv --labels data/interim/test_data_labels.csv

---

# Phase 2 — deployable tool for the biologists

Goal: a biologist installs the package, downloads the released weights with
one command, runs one command on a full camera-trap dataset, and gets
documented CSV tables plus a self-contained HTML dashboard.

Done when: on a clean environment, `pip install` + `hbd models download` +
`hbd detect --input-dir … --output-dir …` produce `detections.csv`,
`photos.csv`, `run.json` and `dashboard.html` for `data/raw/test_data`, and
the user guide describes every step and every output column.

## Settled (2026-12-07)

- Dashboard: one self-contained `dashboard.html` per run (matplotlib figures
  embedded as images, jinja2 template). No server, no new dependency, opens
  offline and can be archived or emailed with the CSVs.
- `photos.csv` lists every processed photo, blanks included, so each camera's
  recording span (first to last photo) is known. OCR then runs on every photo
  (`metadata.ocr_all_photos`, default true).
- Photo counts are not an effort measure (user, 2026-12-07): the cameras fire on
  movement, so wind alone adds photos. No dashboard statistic divides by photos.
  Effort = recording time in camera-days (first to last photo per camera);
  rates = visits per camera-day, 95 % interval by bootstrap over days.
- Visits (Q1, user agreed 2026-12-07): hummingbird photos form bursts only with
  hummingbird photos (`deduplication.split_by_hummingbird: true`).
- Weights are hosted as assets of the GitHub release `models-v1` of the lab (dec-14889330)
  repository (user, 2026-12-08). Licences, most permissive possible per
  component: code and classifier MIT; detectors AGPL-3.0 (derivative of
  Ultralytics' AGPL-3.0 weights, so no more permissive licence is allowed).
- Detector choice is configurable (user, 2026-12-08): `detector.architecture`
  (yolo11m | yolo11x) and `detector.num_seeds` (1–3, default 3) run as an
  NMS-merged seed ensemble. Default yolo11m × 3: test HB recall 0.92,
  precision 0.96, 4/69 blank FP (pipeline run = cached evaluation).
- Dashboard figures follow the adopted `tufte-data-viz` skill (trial); its text
  had a humanizer pass. Four test labels (04_WSCT0067/0070, 05_WSCT0382/0397)
  are deferred to a later test scenario (user, 2026-12-07).
- Weights are fetched by `hbd models download` from a registry in the package
  (URL + SHA-256 per file); the pipeline stops with that instruction when a
  weight file is missing.
- The released detector stores its class as `bird`, not Ultralytics'
  single-class default `item`.

## Open

- [x] **R0 · Rule on weight hosting and licence** — where the release assets
  live (GitHub release of the lab repo, Hugging Face Hub, or Zenodo), and the
  licence of the fine-tuned detector weights (Ultralytics YOLO is AGPL-3.0;
  the repository is MIT).
  *Exit:* both rulings recorded under "Settled".
  touches: SPECS.md
  depends: —
  model: user
  needs: ruling
  verify: manual: "Settled" names the weight host and the weight licence

- [x] **R1 · Package the release weights** — `scripts/package_models.py`
  writes `dist/models/`: the adopted detector with class name `bird`, the
  production classifier, `SHA256SUMS`, and a model card (training data,
  splits, metrics on val and on the test set, limitations, licence).
  `train_detector.py` names the class `bird` in new runs.
  *Exit:* tests show the packaged detector loads with names `{0: 'bird'}` and
  the checksums match.
  touches: scripts/package_models.py, scripts/train_detector.py, humming_bird_detection/models/registry.py, humming_bird_detection/models/registry.json, tests/test_registry.py, tests/test_train_detector.py, docs/reference/model-card.md
  depends: F10
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_registry.py tests/test_train_detector.py -q

- [x] **R2 · Model registry and download command** — `hbd models download`
  and `hbd models check` read `humming_bird_detection/models/registry.json`
  (file name, URL, SHA-256, size); downloads resume and are checksum-verified.
  `build_detector`/`build_classifier` raise a message naming the command when
  a weight file is missing.
  *Exit:* tests download from a local HTTP server, reject a corrupted file,
  and cover the missing-weights message.
  touches: humming_bird_detection/models/registry.py, humming_bird_detection/models/registry.json, humming_bird_detection/cli.py, humming_bird_detection/models/detector.py, humming_bird_detection/models/classifier.py, tests/test_registry.py, tests/test_cli.py, tests/conftest.py
  depends: R1
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_registry.py tests/test_cli.py -q

- [x] **R3 · Upload the release assets** — upload `dist/models/*` to the R0
  host and fill the URLs into `registry.json`.
  *Exit:* `hbd models download` into an empty directory succeeds from the
  public URLs.
  Done 2026-12-09 (release `models-v1`, 11 assets); verified 2026-12-27:
  `hbd models download --all` into an empty directory fetched and verified
  the six detectors and classifier v1.
  touches: humming_bird_detection/models/registry.json
  depends: R0, R2
  model: user
  needs: work
  Command: `gh release create models-v1 dist/models/*` (docs/how-to/release-models.md);
  `registry.json` already points to that tag.
  verify: manual: `hbd models download --all --dest /tmp/x` fetches and verifies every file from the public URLs

- [x] **O1 · Run directory with complete tables** — `hbd detect --output-dir
  DIR` writes `detections.csv` (one row per bird), `photos.csv` (one row per
  photo, blanks included, with OCR metadata, counts, flags and a `status`
  column for unreadable files or failed OCR), and `run.json` (package version,
  git commit, model files with SHA-256, full config, start/end time, seconds
  per photo, counts, warnings). Resume covers both tables. `--output-csv`
  keeps working.
  *Exit:* tests cover blank photos in `photos.csv`, resume, and `run.json`
  fields.
  Also: one corrupt photo no longer stops a run (status `error`);
  `--recursive` keys photos by relative path; `flag_duplicates` now works per
  camera (it compared photos across cameras).
  touches: humming_bird_detection/workflow/pipeline.py, humming_bird_detection/workflow/postprocessing.py, humming_bird_detection/workflow/run_record.py, humming_bird_detection/models/detector.py, humming_bird_detection/cli.py, data/interim/pipeline.yaml, tests/test_pipeline_outputs.py, tests/test_postprocessing.py, tests/test_cli.py
  depends: F11
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_pipeline_outputs.py tests/test_cli.py -q

- [x] **O2 · Dashboard** — `dashboard.html` per run, also buildable from an
  existing run directory (`hbd dashboard DIR`). Key figures (photos, photos
  with birds, with hummingbirds, visits after de-duplication, blank share,
  data-quality issues); visits per day per camera (small multiples);
  visits per camera-day by hour of day; visits per camera-day per camera with
  bootstrap intervals; temperature at visits by hour; confidence distributions with
  the share of uncertain classifications; a review gallery of uncertain and
  sample detections (embedded thumbnails); run parameters and models.
  *Exit:* tests build the dashboard from a synthetic run directory and check
  every section renders; it opens without network access.
  touches: humming_bird_detection/workflow/dashboard.py, humming_bird_detection/workflow/templates/dashboard.html.j2, humming_bird_detection/cli.py, pyproject.toml, tests/test_dashboard.py
  depends: O1
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_dashboard.py -q

- [x] **D1 · User documentation** — a biologist-facing user guide (install,
  download models, run on a full dataset incl. cluster/resume, read the
  outputs and the dashboard, choose thresholds, limitations), an output data
  dictionary for every column of both CSVs and every `run.json` field, the
  model card, README quick start, mkdocs nav. `mkdocs build --strict` passes.
  *Exit:* the docs build strictly and the data dictionary lists exactly the
  columns the pipeline writes (checked by a test).
  touches: README.md, docs/**, mkdocs.yml, tests/test_docs_columns.py, scripts/run_pipeline.slurm
  depends: O1, O2, R2
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_docs_columns.py -q

- [x] **Q1 · Rule on what counts as a visit** — `is_duplicate` flags any bird
  photo within 18 s after an earlier bird photo of the same camera, whatever
  the species. So a hummingbird photo right after a bananaquit photo is not a
  visit (test run: 03_WSCT1120 after 03_WSCT1119). Option A: keep it.
  Option B: de-duplicate hummingbird photos only among hummingbird photos.
  *Exit:* the ruling is recorded under "Settled" and, for B, implemented with
  a test.
  Ruled B; implemented in `flag_duplicates(split_by_hummingbird=True)`.
  touches: SPECS.md, humming_bird_detection/workflow/postprocessing.py, tests/test_postprocessing.py, data/interim/pipeline.yaml
  depends: —
  model: user
  needs: ruling
  verify: manual: "Settled" records how visits are de-duplicated

---

# Phase 3 — hummingbird visits above 99 %

Goal: every hummingbird is detected and classified correctly, with no false
positives, on photos from cameras and dates the models never saw. Recall and
precision ≥ 0.99 is the lower bar; 0.9999 is the aim.

The unit is the hummingbird visit (user, 2026-12-15, dec-89348917). Photo-level numbers are
reported but do not decide adoption.

Done when: the updated workflow is delivered with visit recall and precision
estimated on the Roboflow validation split (V12 ruling c), each with its 95 %
interval; held-out numbers come from the biologist's post-hoc labels (V8b).
Showing an error rate below 1 % at 95 % confidence takes ≥ 300 cases with 0
errors, below 0.01 % takes ≥ 30 000 (rule of three: upper bound 3/n), per
measure: hummingbird cases for recall, hummingbird calls for precision.

## Findings (2026-12-14, `01_Amarylis` camera 01, released models)

- The classifier only knows hummingbird vs bananaquit. It calls 94 % of 300
  random background patches hummingbird (55 % with P > 0.9). Feeder glass,
  wall edges, shadows, a cat and grackles all got P(hummingbird) 0.59–0.99.
- In the colleague's dashboard, 8 of 24 sampled confident hummingbird calls
  were hummingbirds (precision ≈ 0.33, 95 % CI 0.16–0.55).
- Detector false positives on non-birds scored 0.26–0.52 except one blurred
  shape (0.78); real birds scored ≈ 0.9.
- Training crops are stretched to a square
  (`scripts/prepare_training_data.py:132`); inference crops are letterboxed
  (`preprocessing.py`). The change flips 5 of 81 local labels, all uncertain.
- Camera 01 WSCT0001–1000 of card `02Feb2024` are Roboflow training frames
  (labels match 0277, 0845, 0853, 0972); they cannot be test data.
- EXIF `DateTimeOriginal` agrees with the OCR minute on 163/163 test photos
  and adds seconds. EXIF `Flash` = 1 on 84 of 6531 camera-01 photos, all at
  06 h and 21 h (night/dawn). Median gap between photos of one card: 2 s;
  75 % of gaps ≤ 30 s, 85 % ≤ 60 s.
- The detector threshold below 0.25 had no effect: Ultralytics applies its
  default `conf=0.25` unless `conf` is passed, and `_detect_direct` did not
  pass it (measured on 01_WSCT7252: boxes at 0.027 and 0.062 appear only with
  `conf=0.01`). So the F10 sweep below 0.25 scored 0.25 every time, and the
  shipped 0.2 acted as 0.25. Fixed 2026-12-15: the threshold is passed, and
  `pipeline.yaml` says 0.25 to keep v1 results.
- Background filter on 81 local camera-01 boxes (V3 defaults, 2026-12-15):
  it removes the wall edge (7252_1) and a dark strip (1911), changed fraction
  0.0. Feeder glass (0.35) and shadow blobs (0.20–0.38) stay: the feeder
  swings and its liquid level changes. The lowest real bird was a grackle on
  the lawn at 0.093, so the 0.05 threshold dropped no bird. The filter stays
  off by default; it is not the main lever.
- Mining no_bird boxes on the detectors' own training frames finds almost
  nothing at full-frame scale (15 boxes on 946 camera-01 frames). On a 3 × 2
  tile grid it finds 0.6 per frame (80-frame sample), and they are the
  structured false positives: feeder perches, feeder base, glass, wall edges,
  a shadow. `prepare_classifier_data.py` mines on tiles by default.
- CPU pilot of the three-class design (2026-12-15,
  `reports/pilot_three_class/`, local only): v1 crops plus no_bird mined on
  camera-01 frames 1–1000, 8 epochs. On 78 later camera-01 boxes (user labels
  where the reviewed box is clear, else agent labels): hummingbird calls 22 →
  6, correct 4 → 4, no_bird boxes called hummingbird 11/11 → 1/11, background
  patches called hummingbird 0.96 → 0.00. Only 5 true hummingbirds, and the
  negatives come from the same camera, so this supports the design but
  measures nothing to 99 %.
- Pilot on the full local camera-01 set (6531 photos, 2026-12-15; v1
  detectors at 0.25, boxes rescored with stretched crops): v1 makes 99
  hummingbird box calls and 64 hummingbird visits, the pilot 45 calls and 30
  visits; 69 boxes become no_bird. By the agent's visual check, about 43 of
  the 45 pilot calls are hummingbirds. Most of the calls v1 alone made are
  grackles on the lawn, feeder glass, wall edges and shadows. The pilot loses
  at least two hummingbird visits whose only frames show a wing at the frame
  edge (WSCT0327, WSCT4573; P(no_bird) 0.99). A second pilot with partial
  views of the labelled crops did not fix them. Partial birds need boxes in
  the labels; the labelling guide now asks for them, and V6b/V13 must count
  such misses.
- Part `-004` of the camera-01 download lies in
  `data/raw/roboflow_v4_labels/` instead of `data/raw/`.

## Settled (2026-12-14)

- The user's review labels are per box (dashboard thumbnail), not per photo
  (dec-08003466).
- Classifier: three classes — `hummingbird`, `other_bird`, `no_bird` (option A).
- Target: > 99 % of hummingbird visits detected and classified correctly.
- The colleague's run directory is not accessible; reruns happen on
  `data/raw/01_Amarylis_*`.
- Training labels: Roboflow version 4, 9423 images, 3155 bananaquit and 1462
  hummingbird boxes; v4 is the newest version (dec-80905664).
- Targets (V0a): recall and precision ≥ 0.99 as the lower bar, 0.9999 the aim.
  Precision matters as much as recall: no false positives (dec-31837840).
- Visit rule (V0b): gap-based, default `max_gap_seconds: 60`, final value set
  from the gap histogram after V1. A fallback rule applies when a batch lacks
  EXIF capture times (dec-26350224).
- Test labels (V0c): the biologist labels new data post hoc, after delivery of
  the updated workflow (dec-52599481). Pre-delivery numbers come from V12.
- Unit of the target: the hummingbird visit, not the photo (user, 2026-12-15).
- Pre-delivery evaluation (V12, option c): Roboflow validation split only, at
  visit level (visits there are formed by the fallback rule on OCR minutes and
  file counters). It shares cameras with training, so it is not held out; every
  held-out number waits for V8b.

## Open

- [x] **V0 · Rule on visit precision, visit rule default and test-set labels**
  — (a) the visit-precision floor (a recall target alone is met by calling
  every box a hummingbird); (b) the default visit rule from V2 (gap-based with
  `max_gap_seconds`, or the current window anchored on a burst's first photo)
  and its default seconds; (c) who labels the V8 test set and from which
  cameras and dates; (d) which Roboflow version: the user's counts (3147
  bananaquit, 1470 hummingbird) differ from the v4 inspection (3155 / 1462
  boxes).
  *Exit:* the four rulings are recorded under "Settled".
  touches: SPECS.md
  depends: —
  model: user
  needs: ruling
  verify: manual: "Settled" names the precision floor, the visit rule default, the test-set source and labeller, and the Roboflow version

- [x] **V1 · EXIF timestamps and light regime** — `metadata.py` reads EXIF
  `DateTimeOriginal` (seconds) and falls back to OCR; `photos.csv` gains
  `datetime` with seconds, `time_source` (exif | ocr) and `light`
  (day | night). `light` is night when EXIF `Flash` fired, else when the mean
  HSV saturation of a downscaled frame is below `metadata.night_saturation`
  (infrared frames are grey). Both rules are configurable.
  *Exit:* tests cover EXIF present, EXIF missing (OCR fallback), flash night,
  and saturation night on synthetic JPEGs; the docs column test passes.
  touches: humming_bird_detection/data/metadata.py, humming_bird_detection/workflow/pipeline.py, data/interim/pipeline.yaml, docs/reference/outputs.md, tests/test_metadata.py, tests/test_docs_columns.py
  depends: —
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_metadata.py tests/test_docs_columns.py -q

- [x] **V2 · Configurable visit rule and visit table** — a `visits` config
  section replaces `deduplication`: `rule` (gap | window), `max_gap_seconds`,
  `max_duration_seconds`, `split_by_hummingbird`, and the visit-level call
  `hummingbird_rule` (any | majority | mean_p) with `min_photos`. Photos of one
  camera form a visit by the rule; the run writes `visits.csv` (camera, start,
  end, photos, P(hummingbird) summary, call). The old `deduplication` keys
  still load and map to `rule: window`. Fallback for photos without an EXIF
  capture time (`time_source: ocr`, minute resolution): `fallback_rule`
  (default `window`, 60 s: one visit per camera-minute), photos in a minute
  ordered by file counter; `visits.csv` records which rule formed each visit.
  *Exit:* tests cover both rules, the duration cap, the split by hummingbird,
  each visit call rule, the legacy keys, and a batch mixing EXIF and OCR times.
  touches: humming_bird_detection/workflow/postprocessing.py, humming_bird_detection/workflow/visits.py, humming_bird_detection/workflow/pipeline.py, humming_bird_detection/config.py, data/interim/pipeline.yaml, docs/reference/outputs.md, docs/reference/config.md, tests/test_visits.py, tests/test_postprocessing.py, tests/test_docs_columns.py
  depends: V0, V1
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_visits.py tests/test_postprocessing.py tests/test_docs_columns.py -q

- [x] **V3 · Optional background filter, day/night aware** — config
  `background_filter.enabled` (default false). For each photo, the background
  is the per-pixel median of the `k` nearest photos in time of the same camera
  and the same `light` regime within `max_span_seconds`, decoded at reduced
  size (JPEG draft mode). A box is dropped when its fraction of changed pixels
  is below `min_changed_fraction`. With fewer than `min_neighbours` matching
  photos the filter keeps the box (fail open) and marks `bg_status`.
  `detections.csv` gains `bg_changed_fraction` and `bg_status`.
  *Exit:* tests on synthetic sequences show a static object dropped, a moved
  object kept, night frames never compared with day frames, and fail-open
  with too few neighbours.
  touches: humming_bird_detection/workflow/background.py, humming_bird_detection/workflow/pipeline.py, data/interim/pipeline.yaml, docs/reference/config.md, docs/reference/outputs.md, tests/test_background.py, tests/test_docs_columns.py
  depends: V1
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_background.py tests/test_docs_columns.py -q

- [x] **V4 · Three-class classifier training data** — `prepare_training_data.py`
  crops with the package's `crop_and_resize` (letterbox, same as inference).
  Classes: `hummingbird`; `other_bird` (bananaquit plus any extra species
  folder); `no_bird`, mined by running the detector at confidence 0.05 on
  Roboflow blank frames and on bird frames (boxes with IoU < 0.1 to every
  labelled box), plus random patches. Split by motion event with the grouping
  of `prepare_detection_data.py`, so no event spans two splits. Writes a
  manifest with per-class counts.
  *Exit:* tests on a fixture export show letterboxed crops, the three class
  folders, mined negatives that overlap no labelled box, and no group in two
  splits.
  Implemented as a new script, `scripts/prepare_classifier_data.py`;
  `prepare_training_data.py` keeps the old two-class path.
  touches: scripts/prepare_classifier_data.py, scripts/prepare_classifier_data.slurm, tests/test_prepare_classifier_data.py
  depends: —
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_prepare_classifier_data.py -q

- [x] **V5 · Three-class classifier in the package** — softmax head with
  class-weighted cross-entropy; `predict` returns the class and the three
  probabilities. `detections.csv` gains `p_hummingbird`, `p_other_bird`,
  `p_no_bird`, `class`; `no_bird` boxes stay in `detections.csv` but leave the
  bird counts. Binary v1 checkpoints still load. Registry entries for v2.
  A regression test asserts P(hummingbird) < 0.5 on ≥ 95 % of random patches
  of a fixture background (runs when v2 weights are present).
  *Exit:* tests cover 3-class training on a tiny fixture, v1 loading, the new
  columns and counts; the docs column test passes.
  Done 2026-12-15 except the registry entries: they need the V6 weights' URL
  and SHA-256, so they move to V11. `scripts/train_classifier_v2.slurm` trains
  the three seeds.
  touches: humming_bird_detection/models/classifier.py, humming_bird_detection/workflow/pipeline.py, humming_bird_detection/workflow/dashboard.py, humming_bird_detection/models/registry.json, scripts/train_classifier.py, docs/reference/outputs.md, tests/test_classifier.py, tests/test_pipeline_outputs.py, tests/test_docs_columns.py
  depends: V4
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_classifier.py tests/test_pipeline_outputs.py tests/test_docs_columns.py -q

- [x] **V6 · Train the three-class classifier on the cluster** — build the V4
  data and train 3 seeds.
  *Exit:* three weight files with metadata in `models/`.
  touches: models/**
  depends: V4, V5
  model: user
  needs: work
  verify: manual: models/ holds 3 three-class classifier weight files, each with its metadata JSON

- [x] **V7 · Foundation-model benchmark** — BioCLIP and DINOv2 image
  features with a linear 3-class head, trained and validated on the V4 crops
  and split; script plus SLURM job.
  *Exit:* a 1-epoch smoke run on a fixture writes a head and metrics.
  Run on the cluster with `scripts/train_probe.slurm` after V4's data exists;
  the probe compares against the V6 classifier by its `metrics.json`
  (validation crops). Pipeline integration of a probe only if it wins (V11).
  touches: scripts/train_probe.py, scripts/train_probe.slurm, tests/test_train_probe.py
  depends: V4
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_train_probe.py -q -m integration

- [x] **V8 · Pre-label export and leakage check** — `scripts/export_prelabels.py`
  exports pipeline boxes of chosen cameras and dates as Roboflow-importable
  YOLO labels (3 classes) and checks by perceptual hash that no frame
  duplicates a Roboflow training frame. The biologist uses it in V8b.
  *Exit:* tests cover the export format and the duplicate check.
  touches: scripts/export_prelabels.py, tests/test_export_prelabels.py, docs/how-to/label-new-data.md
  depends: V2
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_export_prelabels.py -q

- [ ] **V8b · Biologist labels new data (post-delivery)** — the biologist
  corrects the V8 pre-labels in Roboflow: a test pool and, from other dates,
  a hard-negative pool for a later V9 round.
  *Exit:* labelled exports with the case counts reported against the rule of
  three.
  touches: data/interim/visit_test_labels/**
  depends: V8
  model: user
  needs: work
  verify: manual: data/interim/visit_test_labels holds the corrected labels, no frame shared with training, case counts reported

- [ ] **V9 · Retrain the detector with hard negatives** —
  `prepare_detection_data.py` accepts extra labelled exports (V12 frames
  assigned to training, later the V8b hard-negative pool: new cameras, frames
  with false positives), keeps their blanks at a configurable
  share, and keeps the motion-event split. SLURM job for yolo11m × 3 seeds.
  *Exit:* tests show extra exports merged, their blanks at the set share, and
  no test frame in any split; the user's cluster run writes 3 weight files.
  Code done 2026-12-15 (`--extra-export`, `--keep-extra-blanks`,
  `--exclude-stems`; SLURM env `EXTRA`, `EXCLUDE`, `OUT`, `DATA`). Open: the
  labelled new-camera frames (V8b) and the cluster run.
  touches: scripts/prepare_detection_data.py, scripts/train_detector.slurm, tests/test_prepare_detection_data.py, models/YOLO/**
  depends: V8, V12
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_prepare_detection_data.py -q

- [x] **V12 · Rule on pre-delivery evaluation labels** — the done-criterion
  needs held-out labels before delivery; V8b comes after it. Options: (a) the
  user labels camera-01 card `15Feb2024` (526 photos) plus WSCT > 1000 of
  `02Feb2024` from V8 pre-labels; (b) the agent pre-labels from contact sheets
  and the user checks only disagreements; (c) report only Roboflow validation
  metrics (same cameras, leaky in time) and defer every held-out number to V8b.
  *Exit:* the ruling is recorded under "Settled".
  touches: SPECS.md
  depends: —
  model: user
  needs: ruling
  verify: manual: "Settled" names the pre-delivery evaluation labels

- [x] **V10 · Visit-level evaluation** — `evaluate_detector.py score` reads
  box labels and reports box metrics per class, photo metrics, and visit
  recall and precision with Wilson 95 % intervals and the rule-of-three bound;
  per camera and per light regime; with and without the background filter;
  over a sweep of detection and class thresholds, including a threshold per
  camera.
  Label sources: a box-label CSV (V8b) and a Roboflow YOLO export (the V12
  validation split, via the detection manifest).
  *Exit:* tests on a synthetic label set check each metric and interval
  against hand-computed values, for both label sources.
  Implemented as `scripts/evaluate_visits.py` (stage + score) and
  `scripts/evaluate_visits.slurm`; `evaluate_detector.py` keeps the F9 caches.
  The background filter is compared by scoring two runs (filter on, off).
  touches: scripts/evaluate_visits.py, scripts/evaluate_visits.slurm, tests/test_evaluate_visits.py
  depends: V2, V3, V5
  model: claude-sonnet-5-5
  verify: conda run -n humming_bird_detection pytest tests/test_evaluate_visits.py -q

- [x] **V6b · Run the visit evaluation on the cluster** — after V6 (and V7),
  run `scripts/evaluate_visits.slurm` with `TAG=v1`
  (`CLASSIFIER=hbd_hummingbird_classifier_v1.pt`) and `TAG=v2`
  (`CLASSIFIER=hbd_hummingbird_classifier_v2.pt`); copy `reports/visit_eval_*`
  back. The v1 numbers are optimistic: its random crop split put validation
  frames into its training.
  *Exit:* `reports/visit_eval_v1/` and `reports/visit_eval_v2/` exist locally.
  touches: reports/visit_eval_*/**
  depends: V6, V10
  model: user
  needs: work
  verify: manual: reports/visit_eval_v1/visit_eval.json and reports/visit_eval_v2/visit_eval.json exist

- [x] **V11 · Choose, adopt and report (delivery)** — from the V6b reports
  and the V7 probe metrics, adopt the classifier, detection and hummingbird
  thresholds and `visits.min_photos` that maximise visit precision at the
  highest visit recall reached on the Roboflow validation split. Visit recall
  ≥ 0.99 stays the target but does not gate delivery (ruling 2026-12-26, dec-28536710: v2
  reaches 160/165 = 0.970 at every threshold pair); the report states the gap
  and the steps proposed to close it. The highest recall is taken over the v2
  configurations only (dec-74394579): v1 reaches 163/165, but its training saw
  validation frames and it makes 4× the false visits. Thresholds
  (dec-16210948, dec-21887828): the hummingbird threshold minimises missed +
  false visits on the validation split; the detection threshold stays where
  the held-out test set (F10) loses no hummingbird photos. Adopted: v2,
  detection 0.25, hummingbird 0.9, `min_photos` 1. Add the v2 classifier to the
  registry (URL, SHA-256); update `pipeline.yaml`, the model card and the
  evaluation report. States plainly that these numbers share cameras with
  training and that held-out numbers wait for V8b.
  *Exit:* the report names the adopted models, thresholds, visit rule and
  filter setting, with visit recall and precision and their intervals.
  touches: data/interim/pipeline.yaml, humming_bird_detection/models/registry.json, docs/reference/model-card.md, docs/reference/detector-evaluation.md
  depends: V6b, V7, V12
  model: claude-sonnet-5-5
  review: yes
  verify: manual: docs/reference/detector-evaluation.md reports visit recall and precision with 95 % intervals on the Roboflow validation split for the adopted configuration

- [ ] **V13 · After delivery: held-out evaluation and detector retraining** —
  score the delivered workflow on the biologist's V8b labels (V10); add the
  labelled hard negatives to the detector data and retrain (V9); readopt if
  the held-out numbers improve.
  *Exit:* the evaluation report holds held-out visit recall and precision
  with 95 % intervals.
  touches: docs/reference/detector-evaluation.md, data/interim/pipeline.yaml
  depends: V8b, V9, V11
  model: claude-sonnet-5-5
  review: yes
  verify: manual: docs/reference/detector-evaluation.md reports held-out visit recall and precision with 95 % intervals
