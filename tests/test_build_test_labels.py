"""Tests for scripts/build_test_labels.py (SPECS.md F3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "build_test_labels",
    Path(__file__).resolve().parents[1] / "scripts" / "build_test_labels.py",
)
btl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(btl)

FILES = [
    "03_WSCT0001.JPG",
    "03_WSCT0002.JPG",
    "04_WSCT0010.JPG",
    "05_WSCT0020.JPG",
    "05_WSCT0021.JPG",
    "05_WSCT0022.JPG",
    "05_WSCT0023.JPG",
]
REVIEW = """# Failures:

## Non-hummingbird in photo -> not recognized
- 03_WSCT0010.JPG

## Hummingbird in photo -> not recognized
- 03_WSCT0020.JPG
:
- 03_WSCT0022.JPG

## No Bird in photo -> flagged as hummingbird
- 03_WSCT0002.JPG
"""


def _pred(name, hb, total):
    return {
        "filename": name,
        "has_hummingbird": str(hb),
        "num_total_birds": str(total),
    }


def test_review_sections_ranges_and_prefix_resolution():
    out = btl.parse_review(REVIEW, FILES)
    assert out == {
        "04_WSCT0010.JPG": "other",
        "05_WSCT0020.JPG": "hummingbird",
        "05_WSCT0021.JPG": "hummingbird",
        "05_WSCT0022.JPG": "hummingbird",
        "03_WSCT0002.JPG": "none",
    }


def test_build_labels_precedence():
    preds = [_pred("03_WSCT0001.JPG", False, 1), _pred("03_WSCT0002.JPG", True, 1)]
    rows = {
        r["filename"]: r
        for r in btl.build_labels(
            FILES, preds, REVIEW, {"05_WSCT0023.JPG": "hummingbird"}
        )
    }
    assert len(rows) == len(FILES)
    assert rows["03_WSCT0001.JPG"]["label"] == "other"  # pipeline verdict kept
    assert rows["03_WSCT0002.JPG"]["label"] == "none"  # review beats pipeline
    assert rows["05_WSCT0023.JPG"]["source"] == "override"
    assert (
        rows["04_WSCT0010.JPG"]["has_bird"]
        and not rows["04_WSCT0010.JPG"]["has_hummingbird"]
    )


def test_ambiguous_number_raises():
    with pytest.raises(ValueError, match="Cannot resolve"):
        btl._resolve("09_WSCT0099.JPG", FILES)


def test_dangling_range_marker_raises():
    with pytest.raises(ValueError, match="range marker"):
        btl.parse_review("## Hummingbird in photo\n- 05_WSCT0020.JPG\n:\n", FILES)
