"""Tests for scripts/export_prelabels.py (SPECS.md V8)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "export_prelabels", _ROOT / "scripts" / "export_prelabels.py"
)
ep = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ep
_spec.loader.exec_module(ep)

W, H = 400, 225


def _scene(seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (9, 16, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((W, H), Image.Resampling.BICUBIC))


def _setup(tmp_path):
    imgs = tmp_path / "photos"
    imgs.mkdir()
    for i, name in enumerate(("a.JPG", "b.JPG", "c.JPG", "d.JPG")):
        Image.fromarray(_scene(i)).save(imgs / name, quality=95)
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(
        {
            "filename": ["a.JPG", "b.JPG", "c.JPG", "d.JPG"],
            "image_width": W,
            "image_height": H,
        }
    ).to_csv(run / "photos.csv", index=False)
    pd.DataFrame(
        [
            # a: hummingbird + a no_bird box (left out)
            ("a.JPG", 40, 20, 80, 100, 0.9, "hummingbird", True),
            ("a.JPG", 200, 20, 240, 60, 0.3, "no_bird", False),
            # b: other bird
            ("b.JPG", 100, 50, 300, 150, 0.8, "other_bird", False),
        ],
        columns=[
            "filename",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "detection_confidence",
            "class",
            "is_hummingbird",
        ],
    ).to_csv(run / "detections.csv", index=False)
    return imgs, run


def test_export_yolo_labels(tmp_path):
    imgs, run = _setup(tmp_path)
    out = tmp_path / "out"
    args = ep.parse_args(["--run", str(run), "--images", str(imgs), "--out", str(out)])
    s = ep.export(args)
    assert s == {"photos": 2, "boxes": 2, "excluded_as_training_duplicates": 0}
    rows = (out / "labels" / "a.txt").read_text().split()
    assert rows[0] == "0"  # hummingbird, the no_bird box is left out
    cx, cy, w, h = map(float, rows[1:5])
    assert np.allclose([cx, cy, w, h], [60 / W, 60 / H, 40 / W, 80 / H], atol=1e-6)
    assert (out / "labels" / "b.txt").read_text().startswith("1 ")
    assert (out / "images" / "a.JPG").is_symlink()
    assert "hummingbird" in (out / "data.yaml").read_text()


def test_select_hummingbird_and_blank_sample(tmp_path):
    imgs, run = _setup(tmp_path)
    out = tmp_path / "out"
    args = ep.parse_args(
        [
            "--run",
            str(run),
            "--images",
            str(imgs),
            "--out",
            str(out),
            "--select",
            "hummingbird",
            "--blank-sample",
            "1",
        ]
    )
    ep.export(args)
    man = list(csv.DictReader((out / "manifest.csv").open()))
    reasons = {m["photo"]: m["reason"] for m in man}
    assert reasons["a.JPG"] == "hummingbird" and "b.JPG" not in reasons
    assert sorted(reasons.values()) == ["blank_sample", "hummingbird"]
    blank = next(p for p, r in reasons.items() if r == "blank_sample")
    assert (out / "labels" / f"{Path(blank).stem}.txt").read_text() == ""


def test_duplicate_of_training_frame_is_excluded(tmp_path):
    imgs, run = _setup(tmp_path)
    train = tmp_path / "train" / "images"
    train.mkdir(parents=True)
    # The same frame as a.JPG, recompressed and with a different metadata strip.
    arr = _scene(0).copy()
    arr[-15:] = 255
    Image.fromarray(arr).save(train / "01_WSCT0001_JPG.rf.x.jpg", quality=70)
    Image.fromarray(_scene(99)).save(train / "other.jpg")
    out = tmp_path / "out"
    args = ep.parse_args(
        [
            "--run",
            str(run),
            "--images",
            str(imgs),
            "--out",
            str(out),
            "--select",
            "all",
            "--exclude-like",
            str(tmp_path / "train"),
        ]
    )
    s = ep.export(args)
    assert s["excluded_as_training_duplicates"] == 1
    man = {m["photo"]: m for m in csv.DictReader((out / "manifest.csv").open())}
    assert man["a.JPG"]["excluded"] == "True"
    assert man["b.JPG"]["excluded"] == "False"
    assert int(man["b.JPG"]["hash_distance"]) > 4
    assert not (out / "labels" / "a.txt").exists()


def test_dhash_stable_under_recompression(tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    Image.fromarray(_scene(3)).save(a, quality=95)
    Image.fromarray(_scene(3)).save(b, quality=60)
    assert ep.hamming(ep.dhash(a), ep.dhash(b)) <= 2
