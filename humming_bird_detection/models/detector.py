"""YOLO-based bird detection wrapper with optional SAHI tiled inference."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO

from humming_bird_detection.config import resolve_device
from humming_bird_detection.project_paths import project_paths as _project_paths

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    confidence: float


class BirdDetector:
    def __init__(
        self,
        model_path: str | Path,
        bird_class_id: int = 14,
        confidence_threshold: float = 0.3,
        slice_size: int | None = None,
        overlap_ratio: float = 0.2,
        nms_iou_threshold: float = 0.5,
        device: str = "cpu",
        imgsz: int = 640,
        slice_grid: tuple[int, int] | None = None,
    ) -> None:
        """Load YOLO model from model_path ready for inference.

        When slice_size is set, inference uses SAHI tiled prediction so that
        small objects in high-resolution images are not lost during YOLO's
        internal downscale.  When slice_size is None the image is passed to
        YOLO directly (faster, suitable for already-cropped / small inputs).

        nms_iou_threshold controls SAHI's post-NMS merge step: detections
        from adjacent tiles whose IoU exceeds this value are collapsed into one
        box.  The default (0.5) matches SAHI's own default.  Lower it (e.g.
        0.3) if two birds in close proximity are being incorrectly merged.

        slice_grid=(cols, rows) is the preferred way to enable tiling: the
        tile size is derived per image so that cols × rows tiles with
        overlap_ratio overlap cover it exactly.  A few large tiles suit
        camera-trap frames where most birds are close to the lens; a fixed
        slice_size on an 8704×4624 frame produces dozens of tiles.  Set
        either slice_grid or slice_size, not both.

        imgsz is the YOLO input size for the direct pass and for each SAHI
        tile.  640 matches the COCO training scale; larger values lowered
        recall on near-camera birds (2026-12-02 test-set evaluation).

        device is a resolved torch device string ("cpu", "cuda", "cuda:0",
        "mps") used by both the direct YOLO pass and SAHI tiled inference.
        """
        if slice_size is not None and slice_grid is not None:
            raise ValueError("Set either slice_size or slice_grid, not both.")
        if slice_grid is not None:
            slice_grid = tuple(int(n) for n in slice_grid)
            if len(slice_grid) != 2 or min(slice_grid) < 1:
                raise ValueError(
                    f"slice_grid must be [cols, rows] with both >= 1, got {slice_grid}"
                )
        if not 0 <= overlap_ratio < 1:
            raise ValueError(f"overlap_ratio must be in [0, 1), got {overlap_ratio}")
        self.imgsz = int(imgsz)
        self.slice_grid = slice_grid
        self.bird_class_id = bird_class_id
        self.confidence_threshold = confidence_threshold
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio
        self.nms_iou_threshold = nms_iou_threshold
        self.device = device
        self._model_path = str(model_path)

        # Direct YOLO model — always initialised so unit tests can mock it.
        self._model = YOLO(self._model_path)

        # Validate that bird_class_id is present in the model's known classes.
        model_names: dict = self._model.names  # {int: str}
        if self.bird_class_id not in model_names:
            raise ValueError(
                f"bird_class_id={self.bird_class_id} is not a valid class index for "
                f"the loaded model (valid indices: 0–{max(model_names)}). "
                "For COCO-trained YOLO models the bird class is 14. "
                "Set bird_class_id explicitly if using a custom-trained model."
            )
        if len(model_names) > 1 and model_names[self.bird_class_id].lower() != "bird":
            logger.warning(
                "bird_class_id=%d maps to class '%s' (expected 'bird'). "
                "Verify that bird_class_id matches the model's class indexing.",
                self.bird_class_id,
                model_names[self.bird_class_id],
            )

        # SAHI wrapper — initialised lazily on first tiled call so that tests
        # using slice_size=None never touch the SAHI stack.
        self._sahi_model = None
        # Which pass produced the last detect() result: direct, sahi or none.
        self.last_pass: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Return bird detections.

        When slice_size is set, first tries a direct full-image YOLO pass.  If
        any birds are found, those detections are returned immediately (no
        tiling overhead).  Only if the direct pass finds nothing does the
        detector fall back to SAHI tiled inference.

        This two-stage approach handles both regimes:
        - Large / near-camera birds: YOLO sees them at full resolution even
          after its internal 640 px downscale (a 4130×2350 px bird maps to
          ~303×172 px in YOLO's input space — well above its detection floor).
        - Small / far-camera birds: YOLO misses them at full resolution
          (~15 px after downscale); SAHI tiling recovers them.

        When slice_size is None, only direct inference is used.
        """
        if not self.tiling_enabled:
            direct = self._detect_direct(image)
            self.last_pass = "direct" if direct else "none"
            return direct

        direct = self._detect_direct(image)
        if direct:
            self.last_pass = "direct"
            logger.info(
                "Direct YOLO pass: %d bird(s) found — skipping SAHI tiling",
                len(direct),
            )
            return direct

        logger.info("Direct YOLO pass: no birds found — running SAHI tiled inference")
        tiled = self._detect_tiled(image)
        self.last_pass = "sahi" if tiled else "none"
        return tiled

    @property
    def tiling_enabled(self) -> bool:
        return self.slice_size is not None or self.slice_grid is not None

    def tile_shape(self, image: np.ndarray) -> tuple[int, int]:
        """Return (tile_height, tile_width) for *image* at the current settings.

        With slice_grid=(cols, rows), n tiles of size t with overlap fraction o
        cover n·t − (n−1)·o·t pixels, so t = ceil(dim / (n − (n−1)·o)).
        """
        h, w = image.shape[:2]
        if self.slice_grid is None:
            return self.slice_size, self.slice_size
        cols, rows = self.slice_grid
        o = self.overlap_ratio

        def _t(dim: int, n: int) -> int:
            return min(dim, math.ceil(dim / (n - (n - 1) * o)))

        return _t(h, rows), _t(w, cols)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_direct(self, image: np.ndarray) -> list[Detection]:
        """Single-pass YOLO inference on the full (or pre-cropped) image."""
        try:
            # Pass the threshold to YOLO: its own default floor (conf=0.25)
            # otherwise silently overrides any lower configured threshold.
            results = self._model(
                image,
                verbose=False,
                device=self.device,
                imgsz=self.imgsz,
                conf=self.confidence_threshold,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise
            logger.exception("YOLO inference failed")
            return []
        except Exception:
            logger.exception("YOLO inference failed (unexpected error)")
            return []

        detections: list[Detection] = []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for row in boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = row[:6]
            if int(cls) == self.bird_class_id and conf >= self.confidence_threshold:
                detections.append(
                    Detection(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        confidence=float(conf),
                    )
                )
        return detections

    def _get_sahi_model(self):
        """Lazily build (and cache) the SAHI AutoDetectionModel."""
        if self._sahi_model is None:
            from sahi import AutoDetectionModel  # noqa: PLC0415

            self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics",
                model_path=self._model_path,
                confidence_threshold=self.confidence_threshold,
                device=self.device,
                image_size=self.imgsz,
            )
        return self._sahi_model

    def _expected_tile_count(self, image: np.ndarray) -> int:
        """Number of tiles SAHI will produce for *image* at the current settings.

        Mirrors SAHI's slicing arithmetic (stride = slice_size * (1 - overlap))
        so we can report an accurate tile count in logs without depending on
        SAHI internals, which do not expose the tile list on the result object.
        """
        if not self.tiling_enabled:
            return 1
        h, w = image.shape[:2]
        tile_h, tile_w = self.tile_shape(image)

        def _n(dim: int, tile: int) -> int:
            if dim <= tile:
                return 1
            stride = max(1, tile - int(tile * self.overlap_ratio))
            # ceil((dim - tile) / stride) + 1
            return (dim - tile + stride - 1) // stride + 1

        return _n(h, tile_h) * _n(w, tile_w)

    def _detect_tiled(self, image: np.ndarray) -> list[Detection]:
        """SAHI sliced prediction: tile the image, run YOLO per tile, merge."""
        n_tiles = self._expected_tile_count(image)
        tile_h, tile_w = self.tile_shape(image)
        try:
            # perform_standard_pred=False: detect() already ran the full-image
            # pass and found nothing, so SAHI must not repeat it.
            result = get_sliced_prediction(
                image,
                self._get_sahi_model(),
                slice_height=tile_h,
                slice_width=tile_w,
                perform_standard_pred=False,
                overlap_height_ratio=self.overlap_ratio,
                overlap_width_ratio=self.overlap_ratio,
                postprocess_match_threshold=self.nms_iou_threshold,
                verbose=0,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise
            logger.exception("SAHI tiled inference failed")
            return []
        except Exception:
            logger.exception("SAHI tiled inference failed (unexpected error)")
            return []

        detections: list[Detection] = []
        for pred in result.object_prediction_list:
            # SAHI category IDs mirror the underlying model's class indices.
            if pred.category.id != self.bird_class_id:
                continue
            if pred.score.value < self.confidence_threshold:
                continue
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            detections.append(
                Detection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=float(pred.score.value),
                )
            )
        logger.info(
            "SAHI tiled detection: %d tiles → %d bird detections",
            n_tiles,
            len(detections),
        )
        return detections


def detector_paths(cfg: dict) -> list[Path]:
    """Weight files of the configured detector.

    ``detector.model`` set: that file (a name in models/YOLO, or a path),
    e.g. a COCO model; a list of files runs them as an ensemble.  Otherwise the released fine-tuned detectors of
    ``detector.architecture``, ``detector.num_seeds`` of them (seeds 0, 1, …).
    """
    det = cfg["detector"]
    if det.get("model"):
        files = det["model"] if isinstance(det["model"], list) else [det["model"]]
        return [_project_paths.models / "YOLO" / str(f) for f in files]
    from humming_bird_detection.models.registry import detector_files  # noqa: PLC0415

    return [
        f.path() for f in detector_files(det["architecture"], det.get("num_seeds", 1))
    ]


class EnsembleDetector:
    """Several detectors run on the same image; their boxes are merged.

    Mirrors :meth:`BirdDetector.detect`: the direct full-image pass of every
    member runs first; only if none of them finds a bird does each member run
    its SAHI fallback (when tiling is enabled).  Boxes of all members that pass
    the confidence threshold are pooled and merged by class-agnostic NMS at
    ``iou_threshold``, keeping the most confident box, so one bird seen by
    three models is reported once.  Members trained with different random
    seeds miss different birds, so the union finds more of them.
    """

    def __init__(
        self, members: list[BirdDetector], iou_threshold: float = 0.5
    ) -> None:
        if not members:
            raise ValueError("EnsembleDetector needs at least one member")
        self.members = members
        self.iou_threshold = iou_threshold
        self.last_pass: str | None = None

    def _merge(self, dets: list[Detection]) -> list[Detection]:
        if len(dets) <= 1:
            return dets
        import torch  # noqa: PLC0415
        from torchvision.ops import nms  # noqa: PLC0415

        boxes = torch.tensor([d.bbox for d in dets], dtype=torch.float32)
        scores = torch.tensor([d.confidence for d in dets], dtype=torch.float32)
        keep = nms(boxes, scores, self.iou_threshold).tolist()
        return [dets[i] for i in keep]

    def detect(self, image: np.ndarray) -> list[Detection]:
        direct = [d for m in self.members for d in m._detect_direct(image)]
        if direct:
            self.last_pass = "direct"
            return self._merge(direct)
        if not self.members[0].tiling_enabled:
            self.last_pass = "none"
            return []
        tiled = [d for m in self.members for d in m._detect_tiled(image)]
        self.last_pass = "sahi" if tiled else "none"
        return self._merge(tiled)


def build_detector(cfg: dict) -> BirdDetector | EnsembleDetector:
    """Instantiate the detector from a pipeline config dict.

    One weight file gives a :class:`BirdDetector`; ``detector.num_seeds`` > 1
    gives an :class:`EnsembleDetector` over that many seed models.
    """
    from humming_bird_detection.models.registry import require  # noqa: PLC0415

    det_cfg = cfg["detector"]
    slice_grid = det_cfg.get("slice_grid")
    slice_size = det_cfg.get("slice_size")
    if slice_grid is not None and slice_size is not None:
        logger.warning(
            "detector.slice_grid and detector.slice_size are both set; "
            "using slice_grid=%s and ignoring slice_size=%s",
            list(slice_grid),
            slice_size,
        )
        slice_size = None
    paths = [require(p, "detector") for p in detector_paths(cfg)]
    members = [
        BirdDetector(
            model_path=p,
            bird_class_id=det_cfg["bird_class_id"],
            confidence_threshold=det_cfg["confidence_threshold"],
            slice_size=slice_size,
            slice_grid=tuple(slice_grid) if slice_grid is not None else None,
            imgsz=det_cfg.get("imgsz", 640),
            overlap_ratio=det_cfg.get("overlap_ratio", 0.2),
            nms_iou_threshold=det_cfg.get("nms_iou_threshold", 0.5),
            device=resolve_device(det_cfg.get("device")),
        )
        for p in paths
    ]
    if len(members) == 1:
        return members[0]
    return EnsembleDetector(
        members, iou_threshold=det_cfg.get("nms_iou_threshold", 0.5)
    )
