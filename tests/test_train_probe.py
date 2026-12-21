"""Smoke test for scripts/train_probe.py (SPECS.md V7)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "train_probe", _ROOT / "scripts" / "train_probe.py"
)
tp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tp
_spec.loader.exec_module(tp)


def _data(root: Path) -> Path:
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for i, cls in enumerate(tp.CLASSES):
            d = root / split / cls
            d.mkdir(parents=True)
            for j in range(6):
                arr = np.clip(rng.normal(80 * i + 20, 10, (48, 48, 3)), 0, 255).astype(
                    np.uint8
                )
                Image.fromarray(arr).save(d / f"{j}.jpg")
    return root


@pytest.mark.integration
def test_probe_smoke_run(tmp_path):
    data = _data(tmp_path / "data")
    out = tmp_path / "probe"
    m = tp.main(
        [
            "--data",
            str(data),
            "--backbone",
            "tiny",
            "--out",
            str(out),
            "--device",
            "cpu",
            "--epochs",
            "1",
        ]
    )
    assert (out / "head.pt").exists() and (out / "features_train.npz").exists()
    saved = torch.load(out / "head.pt", weights_only=True)
    assert saved["format"] == tp.FORMAT and saved["classes"] == list(tp.CLASSES)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n_train"] == 18 and metrics["n_val"] == 18
    assert sum(map(sum, metrics["confusion"]["rows_true_cols_pred"])) == 18
    assert m["best_epoch"] == 1


def test_probe_separates_easy_classes():
    """Linear head on separable features reaches perfect validation accuracy."""
    rng = np.random.default_rng(0)
    centres = np.eye(3) * 5
    y = np.repeat(np.arange(3), 30)
    x = centres[y] + rng.normal(0, 0.5, (90, 3))
    head, m = tp.train_head(x, y, x, y, epochs=200, lr=1e-2, weight_decay=0, seed=0)
    assert m["val_accuracy"] == 1.0
    assert m["hummingbird_precision"] == 1.0 and m["hummingbird_recall"] == 1.0


def test_wrong_class_folders_rejected(tmp_path):
    for cls in ("hummingbird", "other"):
        d = tmp_path / "train" / cls
        d.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(d / "a.jpg")
    model, tf = tp.load_backbone("tiny", "cpu")
    with pytest.raises(ValueError, match="classes"):
        tp.extract(model, tf, tmp_path / "train", "cpu", 4)
