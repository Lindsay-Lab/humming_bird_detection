"""Tests for scripts/evaluate_detector.py (SPECS.md F9)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "evaluate_detector",
    Path(__file__).resolve().parents[1] / "scripts" / "evaluate_detector.py",
)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

LABELS = {
    "03_A.JPG": "hummingbird",
    "03_B.JPG": "other",
    "03_C.JPG": "none",
    "05_D.JPG": "hummingbird",
}


def _d(conf, p_hb):
    return {"bbox": [0, 0, 10, 10], "conf": conf, "p_hb": p_hb}


def _cache():
    return {
        "sahi_below": 0.5,
        "images": {
            "03_A.JPG": {"direct_s": 1.0, "direct": [_d(0.8, 0.9)]},
            "03_B.JPG": {
                "direct_s": 1.0,
                "direct": [_d(0.25, 0.1)],
                "sahi_3x2_s": 2.0,
                "sahi_3x2": [_d(0.6, 0.2)],
                "sahi_2x1_s": 1.0,
                "sahi_2x1": [],
            },
            "03_C.JPG": {
                "direct_s": 1.0,
                "direct": [],
                "sahi_3x2_s": 2.0,
                "sahi_3x2": [_d(0.35, 0.7)],
                "sahi_2x1_s": 1.0,
                "sahi_2x1": [],
            },
            "05_D.JPG": {
                "direct_s": 1.0,
                "direct": [_d(0.15, 0.95)],
                "sahi_3x2_s": 2.0,
                "sahi_3x2": [],
                "sahi_2x1_s": 1.0,
                "sahi_2x1": [],
            },
        },
    }


def test_decide_replays_direct_then_sahi():
    rec = _cache()["images"]
    # Direct detection above threshold: SAHI not used, its time not counted.
    assert ev.decide(rec["03_A.JPG"], 0.3, "3x2", 0.5) == (True, True, 1.0)
    # Direct below threshold -> SAHI result decides.
    assert ev.decide(rec["03_B.JPG"], 0.3, "3x2", 0.5) == (True, False, 3.0)
    assert ev.decide(rec["03_B.JPG"], 0.3, "off", 0.5) == (False, False, 1.0)
    # Direct survives at a lower threshold: SAHI skipped.
    assert ev.decide(rec["03_B.JPG"], 0.2, "3x2", 0.5) == (True, False, 1.0)


def test_metrics():
    pred = {
        "03_A.JPG": (True, True),
        "03_B.JPG": (True, False),
        "03_C.JPG": (True, True),
        "05_D.JPG": (False, False),
    }
    m = ev.metrics(LABELS, pred)
    assert m["bird_recall"] == pytest.approx(2 / 3)
    assert m["bird_fp"] == 1
    assert m["hb_precision"] == 0.5 and m["hb_recall"] == 0.5 and m["hb_f1"] == 0.5
    assert m["bird_recall_cam03"] == 1.0 and m["bird_recall_cam05"] == 0.0


def test_score_caches_sweep_and_ensemble(tmp_path):
    (tmp_path / "m1.json").write_text(json.dumps(_cache()))
    c2 = _cache()
    c2["images"]["05_D.JPG"]["direct"] = [_d(0.7, 0.9)]
    (tmp_path / "m2.json").write_text(json.dumps(c2))
    rows = ev.score_caches(
        tmp_path, LABELS, [0.1, 0.3, 0.6], ["off", "3x2"], 0.5, {"ens": ["m1", "m2"]}
    )
    by = {(r["model"], r["sahi"], r["threshold"]): r for r in rows}
    assert ("m1", "3x2", 0.6) not in by  # above sahi_below: not scorable with SAHI
    assert by[("m1", "off", 0.3)]["bird_recall"] == pytest.approx(1 / 3)
    assert by[("m1", "3x2", 0.3)]["bird_fp"] == 1  # SAHI finds a bird on the blank
    assert by[("ens", "off", 0.3)]["hb_recall"] == 1.0  # m2 finds 05_D
    assert by[("m1", "off", 0.1)]["s_per_img"] == 1.0


def test_score_predictions_counts_unlisted_photos_as_blank(tmp_path):
    p = tmp_path / "per_photo.csv"
    p.write_text(
        "filename,num_total_birds,has_hummingbird\n03_A.JPG,1,True\n03_B.JPG,1,False\n"
    )
    m = ev.score_predictions(p, LABELS)
    assert m["bird_recall"] == pytest.approx(2 / 3) and m["bird_fp"] == 0
    assert m["hb_recall"] == 0.5 and m["hb_precision"] == 1.0
