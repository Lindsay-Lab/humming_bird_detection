"""Tests for humming_bird_detection.models.detector."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from humming_bird_detection.models.detector import (
    BirdDetector,
    Detection,
    build_detector,
)


def _make_boxes(rows: list[list[float]]) -> MagicMock:
    """Build a mock ultralytics Boxes-like object from a list of [x1,y1,x2,y2,conf,cls] rows."""
    mock_boxes = MagicMock()
    if rows:
        mock_boxes.data = torch.tensor(rows, dtype=torch.float32)
    else:
        mock_boxes.data = torch.zeros((0, 6), dtype=torch.float32)
    mock_boxes.__len__ = lambda self: len(rows)
    return mock_boxes


def _make_results(rows: list[list[float]]) -> list[MagicMock]:
    result = MagicMock()
    result.boxes = _make_boxes(rows)
    return [result]


# ---------------------------------------------------------------------------


def test_detect_returns_detections(detector):
    # bird class 14 conf 0.8, non-bird class 2 conf 0.9
    rows = [
        [10.0, 20.0, 100.0, 200.0, 0.8, 14.0],
        [50.0, 60.0, 150.0, 250.0, 0.9, 2.0],
    ]
    detector._model.return_value = _make_results(rows)
    detections = detector.detect(np.zeros((300, 300, 3), dtype=np.uint8))
    assert len(detections) == 1
    assert isinstance(detections[0], Detection)
    assert detections[0].confidence == pytest.approx(0.8, abs=1e-4)


def test_detect_empty_on_no_birds(detector):
    detector._model.return_value = _make_results([])
    result = detector.detect(np.zeros((300, 300, 3), dtype=np.uint8))
    assert result == []


def test_detect_filters_low_confidence(detector):
    # bird class 14 but conf 0.1 < threshold 0.3
    rows = [[10.0, 20.0, 100.0, 200.0, 0.1, 14.0]]
    detector._model.return_value = _make_results(rows)
    result = detector.detect(np.zeros((300, 300, 3), dtype=np.uint8))
    assert result == []


def test_oom_error_is_reraised(detector):
    """RuntimeError containing 'out of memory' must propagate, not be swallowed."""
    detector._model.side_effect = RuntimeError(
        "CUDA out of memory. Tried to allocate 2.00 GiB."
    )
    with pytest.raises(RuntimeError, match="out of memory"):
        detector.detect(np.zeros((300, 300, 3), dtype=np.uint8))


def test_other_inference_error_returns_empty(detector):
    """Non-OOM RuntimeErrors are caught, logged, and return empty list."""
    detector._model.side_effect = RuntimeError("invalid model format")
    result = detector.detect(np.zeros((300, 300, 3), dtype=np.uint8))
    assert result == []


def test_unexpected_exception_returns_empty(detector):
    """Non-RuntimeError exceptions are caught and return empty list."""
    detector._model.side_effect = ValueError("unexpected")
    result = detector.detect(np.zeros((300, 300, 3), dtype=np.uint8))
    assert result == []


def test_sahi_oom_is_reraised(tiled_detector):
    """OOM during SAHI tiling must propagate, not be swallowed."""
    # Direct pass returns nothing so we fall through to SAHI
    empty = MagicMock()
    empty.boxes = None
    tiled_detector._model.return_value = [empty]

    with patch(
        "humming_bird_detection.models.detector.get_sliced_prediction",
        side_effect=RuntimeError("CUDA out of memory."),
    ):
        with patch.object(tiled_detector, "_get_sahi_model", return_value=MagicMock()):
            with pytest.raises(RuntimeError, match="out of memory"):
                tiled_detector.detect(np.zeros((4000, 6000, 3), dtype=np.uint8))


def test_sahi_non_oom_error_returns_empty(tiled_detector):
    """Non-OOM errors during SAHI tiling are caught and return empty list."""
    empty = MagicMock()
    empty.boxes = None
    tiled_detector._model.return_value = [empty]

    with patch(
        "humming_bird_detection.models.detector.get_sliced_prediction",
        side_effect=RuntimeError("model format error"),
    ):
        with patch.object(tiled_detector, "_get_sahi_model", return_value=MagicMock()):
            result = tiled_detector.detect(np.zeros((4000, 6000, 3), dtype=np.uint8))
    assert result == []


def test_invalid_bird_class_id_raises():
    """bird_class_id absent from model's class list must raise ValueError at init."""
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_instance = MagicMock()
        mock_instance.names = {0: "cat", 1: "dog"}  # no class 14
        mock_yolo_cls.return_value = mock_instance
        with pytest.raises(ValueError, match="bird_class_id"):
            BirdDetector(
                model_path=Path("/fake/model.pt"),
                bird_class_id=14,
            )


def test_wrong_class_name_logs_warning(caplog):
    """bird_class_id present but mapped to a non-'bird' class should log a warning."""
    import logging

    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_instance = MagicMock()
        mock_instance.names = {0: "person", 14: "fish"}  # id exists but name is wrong
        mock_yolo_cls.return_value = mock_instance
        with caplog.at_level(logging.WARNING):
            BirdDetector(
                model_path=Path("/fake/model.pt"),
                bird_class_id=14,
            )
    assert any("bird_class_id" in r.message for r in caplog.records)


def test_build_detector_factory():
    """build_detector() constructs a BirdDetector from a config dict."""
    cfg = {
        "detector": {
            "model": "yolo11n.pt",
            "bird_class_id": 14,
            "confidence_threshold": 0.3,
        }
    }
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {14: "bird"}
        d = build_detector(cfg)
    assert isinstance(d, BirdDetector)
    assert d.bird_class_id == 14
    assert d.confidence_threshold == 0.3
    assert d.slice_size is None


def test_build_detector_resolves_device():
    """build_detector() resolves detector.device and stores it on the detector."""
    cfg = {
        "detector": {
            "model": "yolo11n.pt",
            "bird_class_id": 14,
            "confidence_threshold": 0.3,
            "device": "cpu",
        }
    }
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {14: "bird"}
        d = build_detector(cfg)
    assert d.device == "cpu"


def test_build_detector_device_defaults_to_auto():
    """A config without detector.device resolves as auto."""
    cfg = {
        "detector": {
            "model": "yolo11n.pt",
            "bird_class_id": 14,
            "confidence_threshold": 0.3,
        }
    }
    with (
        patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls,
        patch(
            "humming_bird_detection.models.detector.resolve_device",
            return_value="cuda",
        ) as mock_resolve,
    ):
        mock_yolo_cls.return_value.names = {14: "bird"}
        d = build_detector(cfg)
    mock_resolve.assert_called_once_with(None)
    assert d.device == "cuda"


def test_direct_pass_uses_device(detector):
    """The direct YOLO pass runs on the detector's device."""
    detector.device = "cuda:0"
    detector._model.return_value = _make_results([])
    detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert detector._model.call_args.kwargs["device"] == "cuda:0"


def test_sahi_model_uses_device(tiled_detector):
    """SAHI is built on the detector's device, not hard-coded to CPU."""
    tiled_detector.device = "cuda"
    with patch("sahi.AutoDetectionModel.from_pretrained") as mock_from_pretrained:
        tiled_detector._get_sahi_model()
    assert mock_from_pretrained.call_args.kwargs["device"] == "cuda"


# ---------------------------------------------------------------------------
# Input size and coarse SAHI grid (SPECS.md F2)
# ---------------------------------------------------------------------------

# Camera-trap frame with the 272 px metadata strip removed.
_FRAME = np.zeros((4624, 8704, 3), dtype=np.uint8)


def _grid_detector(grid=(3, 2), overlap=0.2, **kw) -> BirdDetector:
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {14: "bird"}
        return BirdDetector(
            model_path=Path("/fake/model.pt"),
            bird_class_id=14,
            slice_grid=grid,
            overlap_ratio=overlap,
            **kw,
        )


@pytest.mark.parametrize("grid", [(1, 1), (2, 1), (3, 2), (4, 3)])
@pytest.mark.parametrize("overlap", [0.0, 0.2, 0.3])
def test_grid_yields_cols_times_rows_sahi_slices(grid, overlap):
    """The derived tile size makes SAHI's own slicer produce exactly cols x rows tiles."""
    from sahi.slicing import get_slice_bboxes

    d = _grid_detector(grid, overlap)
    tile_h, tile_w = d.tile_shape(_FRAME)
    boxes = get_slice_bboxes(
        image_height=_FRAME.shape[0],
        image_width=_FRAME.shape[1],
        slice_height=tile_h,
        slice_width=tile_w,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
    )
    assert len(boxes) == grid[0] * grid[1]
    assert d._expected_tile_count(_FRAME) == grid[0] * grid[1]
    # Tiles reach the far edges.
    assert max(b[2] for b in boxes) == _FRAME.shape[1]
    assert max(b[3] for b in boxes) == _FRAME.shape[0]


def test_grid_3x2_tile_shape():
    assert _grid_detector((3, 2), 0.2).tile_shape(_FRAME) == (2569, 3348)


def test_slice_size_and_grid_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        _grid_detector((2, 1), slice_size=1280)


@pytest.mark.parametrize("grid", [(0, 1), (2,), (2, 1, 1)])
def test_invalid_grid_raises(grid):
    with pytest.raises(ValueError, match="slice_grid"):
        _grid_detector(grid)


def test_direct_pass_uses_imgsz():
    d = _grid_detector(imgsz=960)
    d._model.return_value = _make_results([[10.0, 20.0, 100.0, 200.0, 0.8, 14.0]])
    d.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert d._model.call_args.kwargs["imgsz"] == 960


def test_direct_pass_passes_threshold_to_yolo():
    """YOLO's own conf floor (0.25) must not override a lower threshold."""
    d = _grid_detector(confidence_threshold=0.1)
    d._model.return_value = _make_results([[10.0, 20.0, 100.0, 200.0, 0.8, 14.0]])
    d.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert d._model.call_args.kwargs["conf"] == 0.1


def test_sahi_fallback_uses_grid_tiles_and_skips_standard_pred():
    """SAHI runs only after an empty direct pass, with grid tiles and no repeated full pass."""
    d = _grid_detector((3, 2), 0.2)
    d._model.return_value = _make_results([])
    sliced = MagicMock()
    sliced.object_prediction_list = []
    with (
        patch(
            "humming_bird_detection.models.detector.get_sliced_prediction",
            return_value=sliced,
        ) as mock_sliced,
        patch.object(d, "_get_sahi_model", return_value=MagicMock()),
    ):
        d.detect(_FRAME)
    kw = mock_sliced.call_args.kwargs
    assert (kw["slice_height"], kw["slice_width"]) == (2569, 3348)
    assert kw["perform_standard_pred"] is False


def test_sahi_model_uses_imgsz():
    d = _grid_detector(imgsz=640)
    with patch("sahi.AutoDetectionModel.from_pretrained") as mock_from_pretrained:
        d._get_sahi_model()
    assert mock_from_pretrained.call_args.kwargs["image_size"] == 640


def _cfg(**det):
    return {
        "detector": {
            "model": "yolo11x.pt",
            "bird_class_id": 14,
            "confidence_threshold": 0.2,
            "device": "cpu",
            **det,
        }
    }


def test_build_detector_reads_grid_and_imgsz():
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {14: "bird"}
        d = build_detector(_cfg(slice_grid=[3, 2], imgsz=800))
    assert d.slice_grid == (3, 2)
    assert d.slice_size is None
    assert d.imgsz == 800


def test_build_detector_grid_overrides_legacy_slice_size(caplog):
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {14: "bird"}
        with caplog.at_level("WARNING"):
            d = build_detector(_cfg(slice_grid=[2, 1], slice_size=1280))
    assert d.slice_grid == (2, 1) and d.slice_size is None
    assert any("ignoring slice_size" in r.message for r in caplog.records)


def test_build_detector_legacy_slice_size_still_loads():
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {14: "bird"}
        d = build_detector(_cfg(slice_size=1280))
    assert d.slice_size == 1280 and d.slice_grid is None and d.imgsz == 640


def test_single_class_model_needs_no_bird_name(caplog):
    """A 1-class fine-tuned model (Ultralytics may call its class 'item') loads silently."""
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {0: "item"}
        with caplog.at_level("WARNING"):
            BirdDetector(model_path=Path("/fake/model.pt"), bird_class_id=0)
    assert not caplog.records


# ---------------------------------------------------------------------------
# Seed ensemble (detector.architecture / detector.num_seeds)
# ---------------------------------------------------------------------------


def _member(rows, tiled=None):
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {0: "bird"}
        d = BirdDetector(
            model_path=Path("/fake.pt"),
            bird_class_id=0,
            confidence_threshold=0.2,
            slice_grid=(2, 1) if tiled is not None else None,
        )
    d._model.return_value = _make_results(rows)
    if tiled is not None:
        d._detect_tiled = MagicMock(return_value=tiled)
    return d


def test_ensemble_merges_overlapping_boxes_and_keeps_unique_ones():
    from humming_bird_detection.models.detector import EnsembleDetector

    a = _member(
        [[0, 0, 100, 100, 0.9, 0], [500, 500, 600, 600, 0.1, 0]]
    )  # 2nd below threshold
    b = _member([[5, 5, 102, 98, 0.7, 0]])  # same bird as a's first box
    c = _member([[300, 300, 380, 390, 0.4, 0]])  # a bird only c found
    ens = EnsembleDetector([a, b, c])
    dets = ens.detect(np.zeros((700, 700, 3), dtype=np.uint8))
    assert [d.confidence for d in dets] == pytest.approx([0.9, 0.4])
    assert ens.last_pass == "direct"


def test_ensemble_runs_sahi_only_when_no_member_finds_a_bird():
    from humming_bird_detection.models.detector import Detection, EnsembleDetector

    tiled = [Detection(bbox=(1, 1, 50, 50), confidence=0.5)]
    a, b = _member([], tiled=tiled), _member([[0, 0, 10, 10, 0.8, 0]], tiled=tiled)
    ens = EnsembleDetector([a, b])
    ens.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    a._detect_tiled.assert_not_called()
    b._model.return_value = _make_results([])
    out = EnsembleDetector([a, b]).detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert len(out) == 1 and a._detect_tiled.call_count == 1


def test_build_detector_returns_ensemble_for_several_seeds(monkeypatch):
    from humming_bird_detection.models.detector import EnsembleDetector

    paths = [Path(f"/fake/s{i}.pt") for i in range(3)]
    monkeypatch.setattr(
        "humming_bird_detection.models.detector.detector_paths", lambda cfg: paths
    )
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_yolo_cls.return_value.names = {0: "bird"}
        det = build_detector(
            {
                "detector": {
                    "architecture": "yolo11m",
                    "num_seeds": 3,
                    "bird_class_id": 0,
                    "confidence_threshold": 0.2,
                    "device": "cpu",
                }
            }
        )
    assert isinstance(det, EnsembleDetector) and len(det.members) == 3


def test_detector_model_list_is_an_ensemble(tmp_path):
    """detector.model may list files (e.g. training-run weights on a cluster)."""
    from humming_bird_detection.models.detector import EnsembleDetector, detector_paths

    files = [tmp_path / f"bird_detector_yolo11m_s{i}_x.pt" for i in range(3)]
    for f in files:
        f.write_bytes(b"")
    cfg = {
        "detector": {
            "model": [str(f) for f in files],
            "bird_class_id": 0,
            "confidence_threshold": 0.25,
        }
    }
    assert detector_paths(cfg) == files  # absolute paths survive the join
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo:
        mock_yolo.return_value.names = {0: "item"}
        det = build_detector(cfg)
    assert isinstance(det, EnsembleDetector) and len(det.members) == 3
