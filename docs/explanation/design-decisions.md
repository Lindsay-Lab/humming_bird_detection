# Design decisions

## Why EfficientNetV2-S?

EfficientNetV2-S offers a favourable accuracy/latency trade-off for binary classification on moderately sized training sets. Compared to ResNet-50 it is faster on CPU (important for field deployments) and has fewer parameters to overfit on datasets with hundreds rather than thousands of training images.

Pre-trained ImageNet weights give a strong feature initialisation, so only a small fine-tuning dataset is needed to achieve good separation between hummingbirds and other birds.

## Why a binary head with BCE loss?

The classification task is fundamentally binary: hummingbird vs. everything else. Using a single sigmoid output with `BCEWithLogitsLoss` directly optimises the two-class decision boundary. A two-neuron softmax head with cross-entropy would add a redundant parameter and impose an irrelevant constraint (probabilities sum to 1 for classes that are not mutually exclusive in the real world).

`pos_weight` in the BCE loss compensates automatically for class imbalance: it is computed at training time as `n_other / n_hummingbird` and passed to the loss function.

## Why a fine-tuned YOLO11m detector?

The first version used COCO-pretrained YOLO11n with a SAHI tiled fallback.
A manual check of 163 test photos showed that it found a bird in only 20 % of
the photos that had one. The birds are not small and distant but large,
close to the lens, motion-blurred, cut off by the frame edge, or seen from
behind. COCO contains few such views, and the nano model often called the red
feeder a "frisbee". More resolution made things worse, not better: at larger
inputs and with SAHI tiles the birds exceed the object sizes COCO covers.

The fix was in the data, not in the inference settings. A single-class
`bird` detector was fine-tuned on 9424 labelled frames from the same camera
setup, split by motion event so that no burst of photos sits in both
training and validation. Findings, with numbers in the
[detector evaluation](../reference/detector-evaluation.md):

- **Fine-tuning:** hummingbird recall rose from 0.16 (COCO yolo11n) and 0.76
  (COCO yolo11x) to 0.87.
- **Size:** fine-tuned yolo11m and yolo11x performed the same within seed
  variation, and yolo11m needs half the CPU time. Seed 0 was chosen by its
  validation score, not its test score.
- **SAHI is now harmful:** tiles magnify the scene beyond what the model saw
  in training and produce false detections on blank photos, so it is off by
  default.
- **One class, not two:** a single `bird` class keeps species decisions with
  the classifier, which has more training images and can be retrained alone.
- **Offline:** inference stays fully local, and the weights are downloaded
  once with `hbd models download`.

## Why INTER_AREA for downscaling?

OpenCV's `INTER_AREA` averages the pixel block when shrinking an image, which reduces aliasing compared to `INTER_LINEAR` or `INTER_CUBIC`. Camera-trap images are often 4000 × 3000 px and are downscaled significantly before inference; INTER_AREA preserves fine detail (feathers, colour patterns) better in this regime.

## Why ImageNet normalisation?

The EfficientNetV2-S backbone was pre-trained on ImageNet with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`. Normalising inputs with the same statistics ensures that the pre-trained weights operate in their expected numeric range. Deviating from these values would degrade the feature representations inherited from ImageNet pre-training and require more epochs of fine-tuning to recover.

## Why `pipeline.yaml` rather than code-level defaults?

Separating configuration from code allows:

1. **Reproducibility**: committing a YAML file to version control captures the exact settings used for a given analysis run.
2. **Deployment flexibility**: changing `margin_px` or `confidence_threshold` for a new camera model does not require editing Python.
3. **Validation**: `_validate_config()` checks for required keys at load time and fails loudly rather than silently using wrong defaults.

## Why letterbox padding before classifier resize?

When a bounding box is taller than it is wide (or vice versa), naively resizing it to a square (224 × 224) applies a non-uniform scale, stretching the content. During evaluation, a SAHI detection returned a 208 × 640 px bounding box (a narrow vertical sliver). Direct resize to 224 × 224 applied a ~3 × horizontal expansion, producing a smeared, unrecognisable image that the classifier correctly rejected as "not a hummingbird" — causing a false negative despite 99 % validation accuracy.

The fix is to pad the shorter dimension to match the longer one (using the per-channel mean colour of the crop) before resizing. This centres the content in a square canvas, so the resize is uniform and aspect ratio is preserved. Per-channel mean fill avoids a hard black or white border that would be absent from training crops.

## Why direct YOLO pass before SAHI tiling?

SAHI tiling was designed for *small objects* in large images: it works by dividing the image into tiles small enough that the object is large relative to the tile, then merging per-tile detections with NMS. The NMS merge step requires an IoU of at least `nms_iou_threshold` (default 0.5) between adjacent detections.

For *large objects* (bird much bigger than the tile), adjacent tile detections have very low IoU (≈ 0.11 for a bird spanning four tiles) and are never merged. The bird may only produce marginal detections at the edges of tiles where partial context is visible.

Running a direct full-image YOLO pass first solves this regime: the large bird maps to ≈ 300 × 170 px at YOLO's 640 px input — well above the detection floor — so it is detected cleanly in a single pass. The SAHI fallback then handles the opposite regime (small distant birds, ≈ 15 px after YOLO downscale) when the direct pass finds nothing.

This two-pass approach is strictly more capable than either strategy alone, at the cost of one extra YOLO inference call (< 0.5 s on CPU) before the ~34 s tiling step.

## Why repair OCR timestamps instead of leaving unreadable fields empty?

Left empty, one unreadable timestamp drops a photo from the hourly and daily
activity charts and makes it invisible to deduplication — a silent loss of
data. The failure, though, is not random: EasyOCR confuses digits with their
look-alikes (`1` with `I`, `0` with `O`), so a garbled timestamp usually
carries enough signal to be recovered, and the same file already trusts a
variant list for the `°F` glyph.

Recovery runs in two steps, cheapest first. First, homoglyph substitution
inside the timestamp region only (located relative to the year token, never by
pixel geometry), followed by validation against the 12-hour clock — `13:05 PM`
is rejected, so a substitution can repair a reading but cannot invent one.
Second, for tokens that substitution cannot fix, or that scored below 0.6, the
timestamp region is re-read with the alphabet `0123456789:APM`, which removes
the confusable letters at the source. On the reference photo the two steps
agree independently (`07 : 1IAM` → `07:11 AM`, re-read at 0.9997 confidence).

Two guards keep the repair honest. A rescued value must be named in the
`ocr_repairs` column and is logged at INFO, so a repaired field is never
presented as a clean read. And an already-valid time is only replaced when the
re-read is at least 0.1 more confident — a near-tie would otherwise churn
values that were already right.
