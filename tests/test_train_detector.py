"""Tests for scripts/train_detector.py (SPECS.md F7)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "train_detector", REPO / "scripts" / "train_detector.py"
)
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)

NANO = REPO / "models" / "YOLO" / "yolo11n.pt"


def _dataset(root: Path, n: int = 6) -> Path:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            arr = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
            arr[60:120, 100:180] = (0, 160, 40)
            Image.fromarray(arr).save(root / "images" / split / f"{i}.jpg")
            (root / "labels" / split / f"{i}.txt").write_text(
                "0 0.4375 0.5 0.25 0.3333\n"
            )
    (root / "summary.json").write_text(
        json.dumps(
            {"manifest_sha256": "ab" * 32, "params": {"seed": 0}, "per_split": {}}
        )
    )
    ds = root / "dataset.yaml"
    ds.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: bird\n"
    )
    return ds


def test_train_kwargs_respect_camera_geometry(tmp_path):
    w = tmp_path / "w.pt"
    w.write_bytes(b"x")
    args = td.parse_args(["--data", "d.yaml", "--weights", str(w)])
    kw = td.train_kwargs(args, "run")
    assert kw["imgsz"] == 640 and kw["flipud"] == 0.0 and kw["single_cls"] is True
    assert kw["project"] == "hummingbird-detector" and "/" not in kw["project"]


def test_missing_weights_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        td.parse_args(["--data", "d.yaml", "--weights", str(tmp_path / "none.pt")])


def test_write_artifacts(tmp_path):
    ds = _dataset(tmp_path / "ds", n=1)
    best = tmp_path / "best.pt"
    best.write_bytes(b"weights")
    w = tmp_path / "yolo11m.pt"
    w.write_bytes(b"x")
    args = td.parse_args(
        [
            "--data",
            str(ds),
            "--weights",
            str(w),
            "--seed",
            "2",
            "--out-dir",
            str(tmp_path / "models"),
        ]
    )
    dest = td.write_artifacts(
        args, best, {"mAP50": 0.9}, tmp_path / "run", "20261203_120000"
    )
    assert dest.name == "bird_detector_yolo11m_s2_20261203_120000.pt"
    meta = json.loads(dest.with_name(dest.stem + "_metadata.json").read_text())
    assert meta["pipeline_config"] == {
        "model": dest.name,
        "bird_class_id": 0,
        "imgsz": 640,
    }
    assert meta["dataset"]["manifest_sha256"] == "ab" * 32 and meta["train_seed"] == 2


@pytest.mark.integration
@pytest.mark.skipif(not NANO.exists(), reason="needs models/YOLO/yolo11n.pt")
def test_one_epoch_smoke_run(tmp_path):
    """A 1-epoch CPU run writes weights and metadata and leaves Ultralytics settings as found."""
    from ultralytics import settings

    before = {k: settings.get(k) for k in ("wandb", "runs_dir")}
    ds = _dataset(tmp_path / "ds")
    out = tmp_path / "models"
    td.main(
        [
            "--data",
            str(ds),
            "--weights",
            str(NANO),
            "--epochs",
            "1",
            "--imgsz",
            "160",
            "--batch",
            "4",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--cache",
            "false",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out-dir",
            str(out),
        ]
    )
    pts = list(out.glob("bird_detector_yolo11n_s0_*.pt"))
    assert len(pts) == 1
    meta = json.loads(pts[0].with_name(pts[0].stem + "_metadata.json").read_text())
    assert set(meta["val_metrics"]) == {"precision", "recall", "mAP50", "mAP50-95"}
    assert {k: settings.get(k) for k in ("wandb", "runs_dir")} == before
    from ultralytics import YOLO

    assert YOLO(str(pts[0])).names == {0: "bird"}  # not Ultralytics' default 'item'
