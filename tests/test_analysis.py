"""Tests for humming_bird_detection.workflow.analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from humming_bird_detection.utils.utils import classifier_certainty
from humming_bird_detection.workflow.analysis import (
    compute_per_camera,
    compute_summary,
)


def _mixed_df() -> pd.DataFrame:
    """Two birds: one hummingbird (p=0.92), one other (p=0.45)."""
    return pd.DataFrame(
        [
            {
                "filename": "a.jpg",
                "date": "07 APR 2025",
                "time": "06:30 AM",
                "temperature": 72.0,
                "camera": "CAMERA 1",
                "bird_index": 0,
                "detection_confidence": 0.85,
                "classification_confidence": 0.92,
                "is_hummingbird": True,
            },
            {
                "filename": "a.jpg",
                "date": "07 APR 2025",
                "time": "06:30 AM",
                "temperature": 72.0,
                "camera": "CAMERA 1",
                "bird_index": 1,
                "detection_confidence": 0.75,
                "classification_confidence": 0.45,
                "is_hummingbird": False,
            },
        ]
    )


def test_classifier_certainty_folds_other_class():
    """Certainty is p for hummingbirds and 1 - p for other birds."""
    df = _mixed_df()
    assert list(classifier_certainty(df)) == pytest.approx([0.92, 0.55])


def test_certainty_ignores_class_balance():
    """A perfectly certain classifier scores 1.0 whatever the class mix."""
    df = pd.DataFrame(
        {
            "classification_confidence": [1.0, 0.0, 0.999, 0.001],
            "is_hummingbird": [True, False, True, False],
        }
    )
    assert classifier_certainty(df).min() >= 0.999


def test_summary_reports_certainty_not_raw_p():
    """The summary carries certainty and no mixed-class mean of P(hummingbird)."""
    df = _mixed_df()
    summary = compute_summary(df, total_images=2)
    assert summary["mean_classifier_certainty"] == pytest.approx(0.735, abs=1e-3)
    assert summary["median_classifier_certainty"] == pytest.approx(0.735, abs=1e-3)
    assert "mean_classification_conf" not in summary
    assert "median_classification_conf" not in summary
    # Raw P(hummingbird) survives only split by class, where it is meaningful.
    assert summary["mean_hummingbird_conf"] == pytest.approx(0.92, abs=1e-3)
    assert summary["mean_other_conf"] == pytest.approx(0.45, abs=1e-3)


def test_per_camera_reports_certainty_not_raw_p():
    """The per-camera table carries certainty and no mean of P(hummingbird)."""
    per_camera = compute_per_camera(_mixed_df(), total_images=2)
    assert per_camera.loc["CAMERA 1", "mean_classifier_certainty"] == pytest.approx(
        0.735, abs=1e-3
    )
    assert "mean_classification_conf" not in per_camera.columns


def test_all_other_set_reports_high_certainty():
    """An all-"other" set is certain, not near zero as mean P(hummingbird) is."""
    df = _mixed_df().iloc[[1]].copy()
    summary = compute_summary(df, total_images=1)
    assert summary["mean_classifier_certainty"] == pytest.approx(0.55, abs=1e-3)
    assert "mean_hummingbird_conf" not in summary
    assert summary["mean_other_conf"] == pytest.approx(0.45, abs=1e-3)


def test_report_does_not_count_no_bird_boxes(tmp_path):
    """Boxes the three-class classifier called no_bird are not bird detections."""
    import json

    from humming_bird_detection.workflow.analysis import (
        export_summary_json,
        generate_report,
    )

    df = _mixed_df()
    df["class"] = ["hummingbird", "no_bird"]
    df.attrs["total_images"] = 1
    report = generate_report(df)
    assert "Total bird detections   :        1" in report
    assert "Other bird detections   :        0" in report
    data = json.loads(export_summary_json(df, tmp_path / "s.json").read_text())
    assert data["summary"]["total_detections"] == 1
