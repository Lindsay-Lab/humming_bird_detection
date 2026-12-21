"""The output reference documents exactly the columns the pipeline writes (SPECS.md D1)."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd

from humming_bird_detection.data.metadata import PhotoMetadata
from humming_bird_detection.models.detector import Detection
from humming_bird_detection.workflow.pipeline import process_directory
from humming_bird_detection.workflow.run_record import build_run_record

DOC = Path(__file__).resolve().parents[1] / "docs" / "reference" / "outputs.md"


def _documented(section: str) -> set[str]:
    text = DOC.read_text()
    body = (
        text.split(f"## `{section}`", 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]
    )
    names = set()
    for line in body.splitlines():
        cells = line.split("|")
        if len(cells) > 2:
            names |= set(re.findall(r"`([a-z0-9_]+)`", cells[1]))
    return names


def _run(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    inp = tmp_path / "in"
    inp.mkdir()
    for n in ("a.jpg", "b.jpg"):
        cv2.imwrite(str(inp / n), np.zeros((60, 80, 3), dtype=np.uint8))
    det = MagicMock()
    det.detect.side_effect = [[Detection(bbox=(0, 0, 20, 20), confidence=0.8)], []]
    cls = MagicMock()
    cls.predict.side_effect = lambda crops: [(1, 0.9)] * len(crops)
    cfg = {
        "image": {"margin_px": 10},
        "preprocessing": {"pad_fraction": 0.1},
        "classifier": {"image_size": 224},
        "metadata": {"ocr_all_photos": True},
        "deduplication": {"window_seconds": 18},
        "suspected_duplicates": {"window_seconds": 60},
    }
    meta = PhotoMetadata(
        filename="x",
        temperature=80.0,
        camera_id="CAMERA 3",
        date="07 APR 2025",
        time="06:32 AM",
    )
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
    return (
        pd.read_csv(tmp_path / "out" / "photos.csv"),
        pd.read_csv(tmp_path / "out" / "detections.csv"),
    )


def test_photo_columns_documented(tmp_path):
    photos, _ = _run(tmp_path)
    assert set(photos.columns) == _documented("photos.csv")


def test_detection_columns_documented(tmp_path):
    _, birds = _run(tmp_path)
    assert set(birds.columns) == _documented("detections.csv")


def test_run_json_fields_documented(tmp_path):
    from datetime import datetime

    photos, birds = _run(tmp_path)
    rec = build_run_record(
        cfg={},
        input_dir=tmp_path,
        output_dir=tmp_path,
        started=datetime.now(),
        finished=datetime.now(),
        photos=photos,
        birds=birds,
        model_paths={},
        options={},
    )
    documented = _documented("run.json")
    assert set(rec) <= documented
    text = DOC.read_text()
    for key in rec["results"]:
        assert f"`{key}`" in text, key


def test_visit_columns_documented(tmp_path):
    _run(tmp_path)
    visits = pd.read_csv(tmp_path / "out" / "visits.csv")
    assert set(visits.columns) == _documented("visits.csv")
    assert len(visits) == 1
