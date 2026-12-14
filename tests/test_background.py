"""Tests for the optional background filter (SPECS.md V3)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from humming_bird_detection.models.detector import Detection
from humming_bird_detection.workflow.background import (
    STATUS_FEW,
    STATUS_KEPT,
    STATUS_PROTECTED,
    BackgroundConfig,
    BackgroundFilter,
)

W, H, MARGIN = 400, 240, 20
T0 = datetime(2024, 1, 19, 10, 0, 0)


def _scene(rng, night=False):
    """A textured static scene with a bright 'feeder' block at (40-80, 40-120)."""
    base = rng.integers(60, 120, size=(H, W, 3)).astype(np.uint8)
    base = (base // 8 * 8).astype(np.uint8)
    if night:
        base = (base * 0.4).astype(np.uint8)
    base[40:120, 40:80] = (200, 30, 30)
    return base


def _save(path: Path, arr: np.ndarray, when: datetime, flash: int = 0):
    exif = Image.Exif()
    exif[0x8769] = {
        36867: when.strftime("%Y:%m:%d %H:%M:%S"),
        37385: flash,
        37500: b"0.00:75F:1:CAMERA 1:X.JPG",
    }
    Image.fromarray(arr).save(path, quality=95, exif=exif)
    return path


def _series(tmp_path, n=10, step=180, night_every=None, bird_at=None):
    rng = np.random.default_rng(0)
    day, night = _scene(rng), _scene(rng, night=True)
    paths = []
    for i in range(n):
        is_night = night_every is not None and i % night_every == 0
        arr = (night if is_night else day).copy()
        if bird_at is not None and i == bird_at:
            arr[150:200, 250:300] = (20, 200, 40)  # a moving object
        paths.append(
            _save(
                tmp_path / f"WSCT{i:04d}.JPG",
                arr,
                T0 + timedelta(seconds=step * i),
                flash=1 if is_night else 0,
            )
        )
    return paths


def _bf(paths, **kw):
    bc = BackgroundConfig(enabled=True, thumb_width=200, **kw)
    return BackgroundFilter(paths, bc, margin_px=MARGIN)


STATIC = (40, 40, 80, 120)  # the feeder block, full-resolution pixels
MOVING = (250, 150, 300, 200)


def test_static_object_dropped_moving_object_kept(tmp_path):
    paths = _series(tmp_path, bird_at=5)
    bf = _bf(paths)
    dets = [Detection(STATIC, 0.3), Detection(MOVING, 0.3)]
    kept, info, dropped = bf.decide(paths[5], dets)
    assert dropped == 1
    assert [d.bbox for d in kept] == [MOVING]
    assert info[0]["bg_status"] == STATUS_KEPT
    assert info[0]["bg_changed_fraction"] > 0.5


def test_protect_confidence_keeps_static_box(tmp_path):
    paths = _series(tmp_path)
    kept, info, dropped = _bf(paths).decide(paths[5], [Detection(STATIC, 0.9)])
    assert dropped == 0 and info[0]["bg_status"] == STATUS_PROTECTED


def test_fail_open_with_too_few_neighbours(tmp_path):
    paths = _series(tmp_path, n=3)
    kept, info, dropped = _bf(paths).decide(paths[1], [Detection(STATIC, 0.3)])
    assert dropped == 0 and info[0]["bg_status"] == STATUS_FEW
    assert info[0]["bg_changed_fraction"] is None


def test_min_separation_excludes_same_burst(tmp_path):
    # Photos 10 s apart: all within 120 s of each other except far ones.
    paths = _series(tmp_path, n=6, step=10)
    assert _bf(paths).neighbours(paths[2]) == []
    assert len(_bf(paths, min_separation_seconds=0).neighbours(paths[2])) == 5


def test_max_span_excludes_distant_photos(tmp_path):
    paths = _series(tmp_path, n=6, step=1000)
    assert _bf(paths).neighbours(paths[0]) == [paths[1]]


def test_night_never_compared_with_day(tmp_path):
    # Every second photo is a flash (night) photo.
    paths = _series(tmp_path, n=12, night_every=2)
    bf = _bf(paths)
    day_nbs = bf.neighbours(paths[5])
    night_nbs = bf.neighbours(paths[4])
    assert day_nbs and night_nbs
    assert all(int(p.stem[-4:]) % 2 == 1 for p in day_nbs)
    assert all(int(p.stem[-4:]) % 2 == 0 for p in night_nbs)


def test_config_from_section():
    assert BackgroundConfig.from_cfg({}).enabled is False
    bc = BackgroundConfig.from_cfg({"background_filter": {"enabled": True, "k": 5}})
    assert bc.enabled and bc.k == 5
    with pytest.raises(KeyError):
        BackgroundConfig.from_cfg({"background_filter": {"kk": 5}})


def test_shipped_config_disabled():
    from humming_bird_detection.config import load_config

    assert BackgroundConfig.from_cfg(load_config()).enabled is False


def test_pipeline_drops_static_box(tmp_path):
    """process_directory with the filter on: static box gone, counted in photos."""
    from unittest.mock import MagicMock, patch

    import pandas as pd

    from humming_bird_detection.data.metadata import PhotoMetadata
    from humming_bird_detection.workflow.pipeline import process_directory

    inp = tmp_path / "in"
    inp.mkdir()
    _series(inp, bird_at=5)
    det = MagicMock()
    det.detect.side_effect = lambda img: [Detection(STATIC, 0.3)]
    cls = MagicMock()
    cls.predict.side_effect = lambda crops: [(1, 0.9)] * len(crops)
    cfg = {
        "image": {"margin_px": MARGIN},
        "preprocessing": {"pad_fraction": 0.1},
        "classifier": {"image_size": 64},
        "metadata": {"ocr_all_photos": True},
        "background_filter": {"enabled": True, "thumb_width": 200},
    }
    meta = PhotoMetadata("x", 70.0, "CAMERA 1", "19 JAN 2024", "10:00 AM")
    with patch(
        "humming_bird_detection.workflow.pipeline.parse_metadata", return_value=meta
    ):
        process_directory(
            inp,
            tmp_path / "out" / "detections.csv",
            det,
            cls,
            cfg,
            photos_csv=tmp_path / "out" / "photos.csv",
            progress=False,
        )
    photos = pd.read_csv(tmp_path / "out" / "photos.csv")
    assert photos["num_background_dropped"].sum() == 10
    assert photos["num_total_birds"].sum() == 0
