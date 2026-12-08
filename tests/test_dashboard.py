"""Tests for humming_bird_detection.workflow.dashboard (SPECS.md O2)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from humming_bird_detection.workflow import dashboard as dash


def _run_dir(tmp_path: Path, with_images: bool = True) -> Path:
    rng = np.random.default_rng(0)
    imgs = tmp_path / "photos"
    imgs.mkdir()
    photos, birds = [], []
    for i in range(120):
        cam = f"CAMERA {3 + i % 2}"
        day = 1 + (i // 24)
        hour = 6 + (i % 12)
        name = f"0{3 + i % 2}_WSCT{i:04d}.JPG"
        kind = rng.choice(["hb", "other", "blank", "blank"])
        status = "ok" if i % 37 else "ocr_incomplete"
        photos.append(
            {
                "filename": name,
                "datetime": f"2024-01-{day:02d}T{hour:02d}:15",
                "date": f"{day:02d} JAN 2024",
                "time": f"{hour:02d}:15 AM",
                "temperature": 70 + i % 20,
                "camera": cam,
                "status": status,
                "has_bird": kind != "blank",
                "has_hummingbird": kind == "hb",
                "num_total_birds": int(kind != "blank"),
                "num_hummingbirds": int(kind == "hb"),
                "num_other": int(kind == "other"),
                "detector_pass": "direct" if kind != "blank" else "none",
                "is_duplicate": bool(kind == "hb" and i % 3 == 0),
                "seconds": 1.2,
            }
        )
        if kind != "blank":
            if with_images:
                cv2.imwrite(
                    str(imgs / name),
                    rng.integers(0, 255, (120, 200, 3), dtype=np.uint8),
                )
            p = float(rng.uniform(0.85, 1.0) if kind == "hb" else rng.uniform(0, 0.15))
            if i % 10 == 1:
                p = 0.55  # uncertain
            birds.append(
                {
                    "filename": name,
                    "date": f"{day:02d} JAN 2024",
                    "time": f"{hour:02d}:15 AM",
                    "camera": cam,
                    "bird_index": 0,
                    "bbox_x1": 20,
                    "bbox_y1": 20,
                    "bbox_x2": 120,
                    "bbox_y2": 100,
                    "detection_confidence": float(rng.uniform(0.3, 1)),
                    "classification_confidence": p,
                    "is_hummingbird": p >= 0.5,
                }
            )
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(photos).to_csv(run / "photos.csv", index=False)
    pd.DataFrame(birds).to_csv(run / "detections.csv", index=False)
    (run / "run.json").write_text(
        json.dumps(
            {
                "input_dir": str(imgs),
                "started": "2026-12-07T10:00:00",
                "finished": "2026-12-07T10:30:00",
                "duration_seconds": 1800,
                "config": {
                    "detector": {
                        "confidence_threshold": 0.25,
                        "imgsz": 640,
                        "slice_grid": [3, 2],
                    },
                    "classifier": {"confidence_threshold": 0.5},
                    "deduplication": {"window_seconds": 18},
                },
                "software": {
                    "humming_bird_detection": "0.1.0",
                    "git_commit": "abc123def4567890",
                    "python": "3.12",
                    "torch": "2",
                    "ultralytics": "8",
                },
                "models": {
                    "detector": {"file": "bird_detector.pt", "sha256": "f" * 64}
                },
                "results": {
                    "detector_pass": {"direct": 60, "none": 60},
                    "seconds_per_photo_mean": 1.2,
                },
                "warnings": {
                    "count": 2,
                    "first": ["WARNING x: <script>alert(1)</script>"],
                },
            }
        )
    )
    return run


def _photos(rows):
    """rows: (camera, 'YYYY-MM-DD HH:MM', has_bird, has_hb, is_duplicate)."""
    df = pd.DataFrame(
        rows, columns=["camera", "dt", "has_bird", "has_hummingbird", "is_duplicate"]
    )
    df["dt"] = pd.to_datetime(df["dt"])
    df["status"] = "ok"
    df["filename"] = [f"{i}.jpg" for i in range(len(df))]
    return df


def test_visits_ignore_photo_counts():
    """Ten blank photos (a windy hour) change no rate; visits are first photos of bursts."""
    calm = _photos(
        [
            ("CAMERA 3", "2024-01-01 06:00", False, False, False),
            ("CAMERA 3", "2024-01-01 08:10", True, True, False),
            ("CAMERA 3", "2024-01-01 08:10", True, True, True),
            ("CAMERA 3", "2024-01-02 05:59", False, False, False),
        ]
    )
    windy = pd.concat(
        [calm, _photos([("CAMERA 3", "2024-01-01 12:00", False, False, False)] * 10)],
        ignore_index=True,
    )
    for df in (calm, windy):
        kf = dash.key_figures(df, pd.DataFrame())
        assert kf["hummingbird_visits"] == 1
        # 06:00 day 1 to 05:00 day 2, hours counted in full: 24 camera-hours.
        assert kf["camera_days"] == pytest.approx(1.0)
        assert kf["visits_per_camera_day"] == pytest.approx(1.0)


def test_deployment_grid_and_days_without_photos():
    df = _photos(
        [
            ("CAMERA 3", "2024-01-01 10:00", True, True, False),
            ("CAMERA 3", "2024-01-04 09:30", True, False, False),
        ]
    )
    daily = dash.daily_table(dash.deployment(df))
    assert list(daily["hours"]) == [14, 24, 24, 10]
    assert list(daily["photos"]) == [1, 0, 0, 1]
    cams = dash.per_camera_table(df)
    assert cams.loc[0, "days_without_photos"] == 2
    assert cams.loc[0, "camera_days"] == pytest.approx(72 / 24)
    assert cams.loc[0, "other_bird_visits"] == 1
    assert np.isnan(cams.loc[0, "ci_low"])  # 4 days < MIN_DAYS_FOR_CI


def test_hourly_rate_divides_by_deployed_days():
    df = _photos(
        [
            ("CAMERA 3", "2024-01-01 00:00", False, False, False),
            ("CAMERA 3", "2024-01-01 07:15", True, True, False),
            ("CAMERA 3", "2024-01-02 07:40", True, True, False),
            ("CAMERA 3", "2024-01-03 03:00", False, False, False),
        ]
    )
    h = dash.hourly_rates(dash.deployment(df)).set_index("hour")
    assert h.loc[7, "camera_days"] == 2 and h.loc[7, "hb_rate"] == pytest.approx(1.0)
    assert h.loc[2, "camera_days"] == 3 and h.loc[2, "hb_rate"] == 0
    assert h.loc[5, "camera_days"] == 2


def test_bootstrap_rate_contains_point_estimate_and_is_seeded():
    visits = np.array([3, 5, 0, 8, 4, 6], float)
    hours = np.full(6, 24.0)
    lo, hi = dash.bootstrap_rate(visits, hours)
    assert lo <= visits.mean() <= hi
    assert dash.bootstrap_rate(visits, hours) == (lo, hi)
    assert dash.bootstrap_rate(np.full(6, 4.0), hours) == pytest.approx((4.0, 4.0))


def test_key_figures_and_camera_table(tmp_path):
    photos, birds, _ = dash.load_run(_run_dir(tmp_path, with_images=False))
    kf = dash.key_figures(photos, birds)
    assert kf["photos"] == 120
    assert kf["hummingbird_visits"] == int(
        (photos.has_hummingbird & ~photos.is_duplicate).sum()
    )
    assert kf["data_issues"] == 4  # i % 37 == 0 for i = 0, 37, 74, 111
    cams = dash.per_camera_table(photos)
    assert (
        list(cams["camera"]) == ["CAMERA 3", "CAMERA 4"]
        and cams["photos"].sum() == 120
    )
    assert cams["hummingbird_visits"].sum() == kf["hummingbird_visits"]
    assert "hummingbird_share" not in cams  # no photo-denominated statistic


def test_dashboard_renders_all_sections_offline(tmp_path):
    run = _run_dir(tmp_path)
    path = dash.build_dashboard(run)
    html = path.read_text()
    for anchor in ("overview", "activity", "cameras", "quality", "review", "run"):
        assert f'id="{anchor}"' in html
    assert (
        html.count("data:image/png;base64,") == 5
    )  # daily, hourly, cameras, temperature, confidence
    assert "data:image/jpeg;base64," in html  # review thumbnails
    # No external resources: everything is inline.
    assert not re.search(r'(src|href)="https?://', html)
    assert "<script>alert(1)</script>" not in html  # log text is escaped
    assert "Camera 3" in html and "bird_detector.pt" in html
    assert "% of photos" not in html and "per photo taken" not in html
    assert "Lowest detection confidence (12 shown)" in html


def test_dashboard_without_photos_or_detections(tmp_path):
    run = _run_dir(tmp_path, with_images=False)
    html = dash.build_dashboard(run).read_text()
    assert "the crops are\n    missing" in html or "crops are missing" in " ".join(
        html.split()
    )
    pd.DataFrame(columns=["filename"]).to_csv(run / "detections.csv", index=False)
    photos = pd.read_csv(run / "photos.csv").assign(
        has_bird=False, has_hummingbird=False
    )
    photos.to_csv(run / "photos.csv", index=False)
    html = dash.build_dashboard(run).read_text()
    assert "No birds were detected in this run" in html


def test_cli_dashboard_command(tmp_path):
    from humming_bird_detection.cli import cli

    run = _run_dir(tmp_path)
    res = CliRunner().invoke(
        cli, ["dashboard", str(run), "--out", str(tmp_path / "d.html")]
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "d.html").exists()
