# Model card — release v1

Release v1 holds six bird detectors and one hummingbird classifier. The
default configuration uses three of the detectors (yolo11m, seeds 0–2) as an
ensemble, plus the classifier.

| File | Role | Size | Licence |
|---|---|---|---|
| `hbd_bird_detector_v1_yolo11m_s{0,1,2}.pt` | find birds in a photo (bounding boxes); default | 41 MB each | AGPL-3.0 |
| `hbd_bird_detector_v1_yolo11x_s{0,1,2}.pt` | the same, larger model; optional | 114 MB each | AGPL-3.0 |
| `hbd_hummingbird_classifier_v1.pt` | decide for each box: hummingbird or other bird | 82 MB | MIT |

Checksums: `SHA256SUMS` in the release, and
`humming_bird_detection/models/registry.json` in the package.
`hbd models download` fetches and verifies the files the configuration uses
(`--all` fetches all seven).

## Intended use

Counting hummingbird visits at feeders in Wingscapes camera-trap photos
(8704×4896 px, metadata strip at the bottom), as recorded in the Lindsay Lab
feeder study. Results are photo-level detections for ecological analysis. They
are not species identification and not individual identification.

Outside this setting (other cameras, resolutions, feeders, habitats or bird
communities), accuracy is unknown. Check a sample with the dashboard's review
gallery before relying on the numbers.

## Bird detector

- **Architecture:** Ultralytics YOLO11m and YOLO11x, fine-tuned from the
  COCO-pretrained weights as single-class (`bird`) detectors at 640 px input.
  Three models per architecture, identical except for the training seed
  (0, 1, 2). With `detector.num_seeds` > 1 the pipeline runs several and
  merges their boxes by non-maximum suppression (IoU 0.5).
- **Training data:** Roboflow project `label-birdfeeder-camera-observations`,
  version 4 (CC BY 4.0). 9424 full-resolution frames from 10 cameras; boxes
  labelled `hummingbird` (1462) and `bananaquit` (3155), both merged into
  `bird`; 5065 frames without birds.
- **Preparation** (`scripts/prepare_detection_data.py`):
  - the metadata strip is cropped and boxes are clipped to it;
  - frames are grouped into motion events and split by group into train (4745
    frames) and validation (1214), so no event appears in both;
  - frames whose name matches a test photo are excluded;
  - blank frames are kept at 27.5 % of each split.
- **Training** (`scripts/train_detector.py`): AdamW, lr 1e-3 with cosine
  decay, up to 100 epochs, early stopping after 20 epochs without improvement,
  no vertical flips, scale jitter 0.3. All six runs used the same dataset
  (manifest SHA-256 `2d95834a6690…`).
- **Validation** (1214 frames, same cameras, held-out motion events), range
  over the six models: precision 0.96–0.98, recall 0.95–0.97, mAP50
  0.98–0.99, mAP50-95 0.77–0.78.

## Hummingbird classifier

- **Architecture:** EfficientNetV2-S (ImageNet-pretrained), binary output
  P(hummingbird), on 224×224 crops of the detector boxes with 10 % padding.
- **Training data:** 4617 crops from the labelled camera-trap boxes,
  hummingbird vs other; random 80/20 split. Run `20260702_155236`, seed 7.
- **Validation** (best epoch 7): accuracy 0.989, precision 0.967, recall 1.000,
  F1 0.983.
- **Caveat:** the split is random over crops. Near-identical crops from one
  burst of photos can sit in both train and validation, so these numbers are
  probably optimistic. The test-set numbers below avoid this problem.

## Performance on the held-out test set

163 photos from cameras 3–5 (Jan–Feb 2024), labelled by hand, none used in
training. Default settings: yolo11m × 3 seeds, detection threshold 0.2, SAHI
off, classifier threshold 0.5. Details, and the effect of the other settings:
[detector evaluation](detector-evaluation.md).

| Measure (per photo) | yolo11m × 3 (default) | yolo11m × 1 |
|---|---|---|
| Photos with a bird that were detected | 0.94 (88 of 94) | 0.89 |
| Blank photos wrongly flagged as containing a bird | 4 of 69 | 3 of 69 |
| Hummingbird photos found (recall) | 0.92 (70 of 76) | 0.87 |
| Photos called hummingbird that are correct (precision) | 0.96 (70 of 73) | 0.97 |
| Detection time per photo (laptop CPU) | 0.35 s | 0.12 s |

For comparison, the previous default (COCO yolo11n) found 0.16 of the
hummingbird photos.

## Known limitations

- **The v1 classifier has no "no bird" class** (found 2026-12-14 on camera 1,
  `01_Amarylis`, January 2024). It learned hummingbird versus bananaquit only,
  so it calls almost anything that is not a bananaquit a hummingbird: 94 % of
  300 random background patches, feeder glass, wall edges, shadows, a cat and
  grackles, often with P(hummingbird) above 0.9. Of 24 sampled confident
  hummingbird calls on that camera, 8 were hummingbirds (precision ≈ 0.33,
  95 % interval 0.16–0.55). The test-set precision below (0.96) came from
  cameras where hummingbirds were common and few non-birds were detected.
  Release v2 adds the classes `other_bird` and `no_bird`
  ([train the v2 models](../how-to/train-v2-models.md)).
- **The detection threshold below 0.25 had no effect** up to v1: YOLO
  applied its own floor of 0.25. The configuration now says 0.25, which
  reproduces the v1 results.

- **Hovering, motion-blurred hummingbirds** close below the feeder are the
  main source of misses (all 6 test photos the default ensemble missed are
  such frames from camera 5).
- **Other species:** the only non-hummingbird in the training data is the
  bananaquit. Other species may be missed by the detector or misclassified.
- **Dark shapes at the frame edge** and people are occasionally detected as
  birds, usually with confidence below 0.45.
- **Do not enable SAHI tiling** (`detector.slice_grid`) with this detector.
  It produces many false positives on blank photos.
- **The test set is small** (94 photos with birds, 70 % from one camera). The
  95 % interval on the recall figures is about ±0.07.

## Licence

- **Detectors: AGPL-3.0** (`LICENSE-AGPL-3.0.txt` in the release). They are
  fine-tuned from Ultralytics YOLO11 weights, which Ultralytics distributes
  under AGPL-3.0. A derivative of AGPL-3.0 work must stay under AGPL-3.0, so
  no more permissive licence is possible. If you distribute the detectors, or
  modified versions, or offer them to others over a network, you must make
  the corresponding source available under AGPL-3.0. The training code
  (`scripts/train_detector.py`, `scripts/prepare_detection_data.py`) is in
  this repository.
- **Classifier: MIT** (`LICENSE-MIT.txt`). It is fine-tuned from torchvision's
  EfficientNetV2-S ImageNet weights (BSD-3-Clause, which permits this).
- **Code: MIT** (`LICENSE` in the repository). The pipeline imports the
  `ultralytics` package at run time, which is AGPL-3.0; anyone redistributing
  the pipeline together with Ultralytics should check what that implies for
  their use.
- **Training labels:** Roboflow project `label-birdfeeder-camera-observations`,
  CC BY 4.0. Cite it when you use the detectors.

## Citation and provenance

Training runs: `models/YOLO/bird_detector_yolo11{m,x}_s{0,1,2}_*_metadata.json`
(detectors) and `models/hummingbird_classifier_20260702_155236_metadata.json`
(classifier), git commit `eb4ac5f9`.
