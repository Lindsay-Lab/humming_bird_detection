# Release new model weights (maintainers)

Users get the weights with `hbd models download`, which reads
`humming_bird_detection/models/registry.json`. A release is that file plus
the weight files attached to a GitHub release of this repository.

## 1. Package

```bash
python scripts/package_models.py \
    --detectors  models/YOLO/bird_detector_yolo11*_s*_2026*.pt \
    --classifier models/hummingbird_classifier.pt \
    --tag v1 \
    --base-url https://github.com/Lindsay-Lab/humming_bird_detection/releases/download/models-v1
```

This writes `dist/models/` with:

- one file per detector, named `hbd_bird_detector_<tag>_<architecture>_s<seed>.pt`
  from its training metadata, with the class renamed from Ultralytics'
  default `item` to `bird`;
- the classifier, `hbd_hummingbird_classifier_<tag>.pt`;
- `SHA256SUMS`;
- `MODEL_CARD.md`, copied from `docs/reference/model-card.md` (update the card first);
- `LICENSE-AGPL-3.0.txt` (detectors) and `LICENSE-MIT.txt` (classifier).

It also rewrites `registry.json` with each file's name, size, checksum,
architecture, seed and licence (SPDX), and the download base URL.

## 2. Upload

GitHub allows files up to 2 GiB per release asset; the largest weight file
is 114 MB.

```bash
gh release create models-v1 dist/models/* \
    --title "Model weights v1" \
    --notes "Fine-tuned bird detectors (yolo11m, yolo11x; seeds 0-2; AGPL-3.0) and the hummingbird classifier (MIT). See MODEL_CARD.md."
```

The tag name must match the end of `--base-url`.

## 3. Verify and commit

```bash
hbd models download --all --dest /tmp/hbd_check   # fetch from the public URLs
hbd models check --dest /tmp/hbd_check
git add humming_bird_detection/models/registry.json docs/reference/model-card.md
git commit -m "Release models <tag>"
```

If the file names changed, update `classifier.model` in
`data/interim/pipeline.yaml` in the same commit. Detectors are found by
`detector.architecture` and `detector.num_seeds`, not by name.

## Licences

- Detectors are derivatives of Ultralytics YOLO11 weights (AGPL-3.0) and must
  be released under AGPL-3.0. Keep the training code public with them.
- The classifier (fine-tuned from torchvision's BSD-3-Clause EfficientNetV2-S
  weights) and the code are MIT.

## Before you release

- Evaluate on the held-out test set
  ([detector evaluation](../reference/detector-evaluation.md)). Never select a
  model by its score on the photos you then report.
- Results from different releases are not directly comparable, so record the
  release in the changelog and tell users to rerun if they mix releases.
