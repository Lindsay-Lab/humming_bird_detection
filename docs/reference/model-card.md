# Model card — release v2

Release v2 replaces the hummingbird classifier: v2 has three classes
(`hummingbird`, `other_bird`, `no_bird`) instead of two. The six bird
detectors are unchanged from release v1. The default configuration uses three
of the detectors (yolo11m, seeds 0–2) as an ensemble, plus the v2 classifier
at P(hummingbird) ≥ 0.9.

| File | Role | Size | Licence |
|---|---|---|---|
| `hbd_bird_detector_v1_yolo11m_s{0,1,2}.pt` | find birds in a photo (bounding boxes); default | 41 MB each | AGPL-3.0 |
| `hbd_bird_detector_v1_yolo11x_s{0,1,2}.pt` | the same, larger model; optional | 114 MB each | AGPL-3.0 |
| `hbd_hummingbird_classifier_v2.pt` | decide for each box: hummingbird, other bird or no bird; default | 82 MB | MIT |
| `hbd_hummingbird_classifier_v1.pt` | previous classifier: hummingbird or other bird | 82 MB | MIT |

Checksums: `SHA256SUMS` in each GitHub release (`models-v1`: the detectors
and classifier v1; `models-v2`: classifier v2), and
`humming_bird_detection/models/registry.json` in the package.
`hbd models download` fetches and verifies the files the configuration uses
(`--all` fetches all eight).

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

## Hummingbird classifier v2 (default)

- **Architecture:** EfficientNetV2-S (ImageNet-pretrained), three outputs
  (softmax), on 224×224 crops of the detector boxes. A box is a hummingbird
  if P(hummingbird) ≥ `classifier.confidence_threshold` (0.9), otherwise the
  more probable of `other_bird` and `no_bird`.
- **Training data** (`scripts/prepare_classifier_data.py`): crops from the
  Roboflow v4 frames, made exactly as at inference.
  - `hummingbird` and `other_bird` (bananaquit): the labelled boxes;
  - `no_bird`: boxes a detector finds that overlap no label, and random
    patches of bird size; detections with confidence ≥ 0.5 on frames without
    a label are left out, as probable unlabelled birds;
  - split by motion event as for the detectors, so no event is in both
    splits; test-set frames excluded.

  | Split | hummingbird | other_bird | no_bird |
  |---|---|---|---|
  | train | 1129 | 2528 | 5485 |
  | validation | 320 | 594 | 1371 |

- **Training** (`scripts/train_classifier_v2.slurm`): class-weighted
  cross-entropy, batch 128, lr 1.2e-3 for the head with the backbone frozen
  for 5 epochs, then lr 1.2e-4 for the whole network, weight decay 1e-4,
  early stopping after 8 epochs without improvement. Three seeds; the one
  with the lowest validation loss is released: seed 2, run
  `20261222_122505`, best epoch 10, validation loss 0.040.
- **Validation** (2285 crops, hummingbird vs the other two classes): accuracy 0.992,
  precision 0.975, recall 0.981.
- **Foundation-model probes** (linear head on frozen features, same crops):
  DINOv2 ViT-B/14 precision 0.975, recall 0.988; ViT-L/14 0.961 / 0.994;
  BioCLIP 0.951 / 0.966. None is clearly better than v2 (2 of 320
  hummingbird crops at most), so v2 stays EfficientNetV2-S
  (`models/probes/*/metrics.json`).

## Hummingbird classifier v1 (previous)

- **Architecture:** EfficientNetV2-S (ImageNet-pretrained), binary output
  P(hummingbird), on 224×224 crops of the detector boxes with 10 % padding.
- **Training data:** 4617 crops from the labelled camera-trap boxes,
  hummingbird vs other; random 80/20 split. Run `20260702_155236`, seed 7.
- **Validation** (best epoch 7): accuracy 0.989, precision 0.967, recall 1.000,
  F1 0.983.
- **Caveat:** the split is random over crops. Near-identical crops from one
  burst of photos can sit in both train and validation, so these numbers are
  probably optimistic. The test-set numbers below avoid this problem.

## Visit performance on the Roboflow validation split

1860 frames of the validation motion events (165 labelled hummingbird
visits). They come from the training cameras, so these are **not held-out
numbers**; v1's are optimistic, because its training saw some of these
frames. Yolo11m × 3 seeds, detection threshold 0.25. 95 % intervals in
brackets.

| Classifier, threshold | Visit recall | Visit precision | False hummingbird visits |
|---|---|---|---|
| **v2, 0.9 (default)** | **0.970 (160/165) [0.931, 0.987]** | **0.964 (160/166) [0.923, 0.983]** | **6** |
| v1, 0.5 (previous default) | 0.988 (163/165) [0.957, 0.997] | 0.836 (163/195) [0.778, 0.881] | 32 |

The thresholds were chosen on these frames. Details, the 5 missed visits and
the steps toward recall ≥ 0.99:
[visit evaluation](detector-evaluation.md#visit-evaluation-and-the-v2-classifier).

## Performance on the held-out test set

163 photos from cameras 3–5 (Jan–Feb 2024), labelled by hand, none used in
training. Settings of release v1: yolo11m × 3 seeds, detection threshold 0.2
(acting as 0.25), SAHI off, **v1 classifier** at threshold 0.5. The v2
classifier is not yet scored on this set. Details, and the effect of the other settings:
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

- **v2 misses some hummingbirds v1 found.** On the validation split, v2
  rejects 3 detected hummingbirds that v1 accepted: 2 as `no_bird`, 1 as
  `other_bird`; two of the three with P(hummingbird) ≤ 0.004. Recall ≥ 0.99
  is the target and is not yet reached.
- **Single-frame visits are common.** Leave `visits.min_photos` at 1: 2 loses
  74 of the 165 validation visits.
- **The v1 classifier has no "no bird" class** (found 2026-12-14 on camera 1,
  `01_Amarylis`, January 2024). It learned hummingbird versus bananaquit only,
  so it calls almost anything that is not a bananaquit a hummingbird: 94 % of
  300 random background patches, feeder glass, wall edges, shadows, a cat and
  grackles, often with P(hummingbird) above 0.9. Of 24 sampled confident
  hummingbird calls on that camera, 8 were hummingbirds (precision ≈ 0.33,
  95 % interval 0.16–0.55). The test-set precision above (0.96) came from
  cameras where hummingbirds were common and few non-birds were detected.
  Release v2 adds the classes `other_bird` and `no_bird`
  ([train the v2 models](../how-to/train-v2-models.md)). Camera 1 has not
  been re-scored with v2.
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
(detectors), `models/hummingbird_classifier_v2_s2_20261222_122505_metadata.json`
(classifier v2) and `models/hummingbird_classifier_20260702_155236_metadata.json`
(classifier v1), git commit `eb4ac5f9`.
