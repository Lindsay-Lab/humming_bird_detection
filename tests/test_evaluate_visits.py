"""Tests for scripts/evaluate_visits.py (SPECS.md V10)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "evaluate_visits", _ROOT / "scripts" / "evaluate_visits.py"
)
ev = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ev
_spec.loader.exec_module(ev)

BOX = (100, 100, 200, 200)


def test_wilson_and_rule_of_three():
    lo, hi = ev.wilson(1, 2)
    assert lo == pytest.approx(0.0945, abs=1e-4) and hi == pytest.approx(
        0.9055, abs=1e-4
    )
    r = ev.rate(5, 5)
    assert r["value"] == 1 and r["rule_of_three_error_bound"] == pytest.approx(0.6)
    assert ev.rate(4, 5)["rule_of_three_error_bound"] is None
    assert np.isnan(ev.rate(0, 0)["value"])


def test_iou():
    assert ev.iou(BOX, BOX) == 1
    assert ev.iou(BOX, (150, 100, 250, 200)) == pytest.approx(1 / 3)
    assert ev.iou(BOX, (300, 300, 400, 400)) == 0


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    times = {
        "a": "10:00:00",
        "b": "10:00:30",
        "c": "10:10:00",
        "d": "10:20:00",
        "e": "10:30:00",
    }
    pd.DataFrame(
        [
            {
                "filename": f"{k}.jpg",
                "datetime": f"2024-01-19T{t}",
                "time_source": "exif",
                "light": "day",
                "camera": "CAMERA 1",
                "image_width": 1000,
                "image_height": 800,
            }
            for k, t in times.items()
        ]
    ).to_csv(run / "photos.csv", index=False)
    dets = [
        ("a.jpg", 0.9, 0.9),
        ("b.jpg", 0.9, 0.2),
        ("d.jpg", 0.3, 0.95),
        ("e.jpg", 0.9, 0.1),
    ]
    pd.DataFrame(
        [
            {
                "filename": f,
                "bbox_x1": BOX[0],
                "bbox_y1": BOX[1],
                "bbox_x2": BOX[2],
                "bbox_y2": BOX[3],
                "detection_confidence": dc,
                "classification_confidence": p,
                "p_hummingbird": p,
                "p_other_bird": 1 - p,
                "p_no_bird": None,
            }
            for f, dc, p in dets
        ]
    ).to_csv(run / "detections.csv", index=False)
    return run


def _labels_csv(tmp_path: Path) -> Path:
    p = tmp_path / "labels.csv"
    rows = ["filename,x1,y1,x2,y2,class"]
    for f in ("a", "b", "c"):
        rows.append(f"{f}.jpg,{BOX[0]},{BOX[1]},{BOX[2]},{BOX[3]},hummingbird")
    rows.append("d.jpg,,,,,")
    rows.append(f"e.jpg,{BOX[0]},{BOX[1]},{BOX[2]},{BOX[3]},other_bird")
    p.write_text("\n".join(rows) + "\n")
    return p


def _score(tmp_path, labels, det, hb, **kw):
    args = ev.parse_args(
        [
            "score",
            "--run",
            str(_run_dir(tmp_path)),
            "--labels",
            str(labels),
            "--det-thresholds",
            str(det),
            "--hb-thresholds",
            str(hb),
            *sum(([f"--{k.replace('_', '-')}", str(v)] for k, v in kw.items()), []),
        ]
    )
    return ev.score(args)[0]


def test_visit_and_photo_metrics_hand_computed(tmp_path):
    r = _score(tmp_path, _labels_csv(tmp_path), 0.25, 0.5)
    # Labelled hummingbird visits: {a, b} (30 s apart) and {c}.  Only a is hit.
    assert (r["visit_recall"]["k"], r["visit_recall"]["n"]) == (1, 2)
    # Predicted hummingbird visits: {a} correct, {d} a false positive.
    assert (r["visit_precision"]["k"], r["visit_precision"]["n"]) == (1, 2)
    assert (r["photo_recall"]["k"], r["photo_recall"]["n"]) == (1, 3)
    assert (r["photo_precision"]["k"], r["photo_precision"]["n"]) == (1, 2)
    assert r["boxes"]["hummingbird->hummingbird"] == 1
    assert r["boxes"]["hummingbird->other_bird"] == 1
    assert r["boxes"]["hummingbird->missed"] == 1
    assert r["boxes"]["none->hummingbird"] == 1
    assert r["visit_recall_by"]["camera=CAMERA 1"]["n"] == 2


def test_detection_threshold_removes_false_positive(tmp_path):
    r = _score(tmp_path, _labels_csv(tmp_path), 0.5, 0.5)
    assert (r["visit_precision"]["k"], r["visit_precision"]["n"]) == (1, 1)
    assert r["visit_precision"]["rule_of_three_error_bound"] == pytest.approx(3.0)


def test_low_hummingbird_threshold_adds_wrong_visit(tmp_path):
    r = _score(tmp_path, _labels_csv(tmp_path), 0.25, 0.1)
    # {a, b} one predicted visit (correct), {d} and {e} wrong.
    assert (r["visit_precision"]["k"], r["visit_precision"]["n"]) == (1, 3)


def test_min_photos_drops_single_photo_visits(tmp_path):
    r = _score(tmp_path, _labels_csv(tmp_path), 0.25, 0.5, min_photos=2)
    assert r["visit_precision"]["n"] == 0 and r["visit_recall"]["k"] == 0


def test_label_visits_counted_without_hummingbird_split(tmp_path):
    from humming_bird_detection.workflow.visits import VisitConfig

    photos, birds = ev.load_run(_run_dir(tmp_path))
    labels = ev.read_labels_csv(_labels_csv(tmp_path))
    vc = VisitConfig(split_by_hummingbird=False)
    r = ev.score_one(photos, birds, labels, vc, 0.25, 0.5, 0.3)
    # Same labelled hummingbird visits as with the split: {a, b} and {c}.
    assert r["labelled_hummingbird_visits"] == 2
    assert r["visit_recall"]["n"] == 2


def test_yolo_export_labels(tmp_path):
    ex = tmp_path / "export"
    (ex / "valid" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['bananaquit', 'hummingbird']\n")
    # BOX in a 1000×800 photo, YOLO-normalised
    cx, cy, w, h = 0.15, 0.1875, 0.1, 0.125
    for f in ("a", "b", "c"):
        (ex / "valid" / "labels" / f"{f}.txt").write_text(f"1 {cx} {cy} {w} {h}\n")
    (ex / "valid" / "labels" / "d.txt").write_text("")
    (ex / "valid" / "labels" / "e.txt").write_text(f"0 {cx} {cy} {w} {h}\n")
    r = _score(tmp_path, ex, 0.25, 0.5)
    assert (r["visit_recall"]["k"], r["visit_recall"]["n"]) == (1, 2)
    assert (r["visit_precision"]["k"], r["visit_precision"]["n"]) == (1, 2)


def test_roboflow_renamed_labels_match_run_photos(tmp_path):
    # Roboflow exports X.jpg as X_jpg.rf.<hash>.txt; subfolders arrive as a__b.
    assert ev._stem_key("a_JPG.rf.0f3c") == ev._stem_key("a.jpg") == "a"
    assert ev._stem_key("cam1/WSCT0001.JPG") == "cam1__WSCT0001"
    assert ev._stem_key("cam1__WSCT0001_JPG.rf.ab12") == "cam1__WSCT0001"
    ex = tmp_path / "export"
    (ex / "train" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['bananaquit', 'hummingbird']\n")
    cx, cy, w, h = 0.15, 0.1875, 0.1, 0.125
    lab = ex / "train" / "labels"
    for f in ("a", "b", "c"):
        (lab / f"{f}_jpg.rf.0a1b2c.txt").write_text(f"1 {cx} {cy} {w} {h}\n")
    (lab / "d_jpg.rf.0a1b2c.txt").write_text("")
    (lab / "e_jpg.rf.0a1b2c.txt").write_text(f"0 {cx} {cy} {w} {h}\n")
    r = _score(tmp_path, ex, 0.25, 0.5)
    assert (r["visit_recall"]["k"], r["visit_recall"]["n"]) == (1, 2)
    assert r["photos"] == 5


def test_stage_links_val_frames(tmp_path):
    ex = tmp_path / "export"
    (ex / "train" / "images").mkdir(parents=True)
    (ex / "train" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['bananaquit', 'hummingbird']\n")
    for n in range(1, 121):
        name = f"01_WSCT{n:04d}_JPG.rf.a"
        Image.new("RGB", (20, 10)).save(ex / "train" / "images" / f"{name}.jpg")
        (ex / "train" / "labels" / f"{name}.txt").write_text(
            "1 0.5 0.5 0.2 0.2\n" if n % 6 < 3 else ""
        )
    out = tmp_path / "staged"
    args = ev.parse_args(["stage", "--export", str(ex), "--out", str(out)])
    n = ev.stage(args)
    assert 10 <= n <= 40
    assert all(p.is_symlink() for p in out.iterdir())
