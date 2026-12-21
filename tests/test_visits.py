"""Tests for humming_bird_detection.workflow.visits (SPECS.md V2)."""

from __future__ import annotations

import pandas as pd
import pytest

from humming_bird_detection.workflow.visits import (
    VisitConfig,
    assign_visits,
    visit_config,
)


def _photos(rows):
    """rows: (filename, 'HH:MM:SS' or None, has_hb, time_source[, camera])."""
    out = []
    for r in rows:
        name, t, hb, src = r[:4]
        cam = r[4] if len(r) > 4 else "CAMERA 1"
        out.append(
            {
                "filename": name,
                "datetime": f"2024-01-19T{t}" if t else None,
                "time_source": src if t else None,
                "light": "day",
                "camera": cam,
                "has_bird": True,
                "has_hummingbird": hb,
            }
        )
    return pd.DataFrame(out)


def _ids(photos):
    return dict(zip(photos["filename"], photos["visit_id"]))


def test_gap_rule_chains_photos_within_gap():
    ph = _photos(
        [
            ("a", "10:00:00", True, "exif"),
            ("b", "10:00:50", True, "exif"),
            ("c", "10:01:40", True, "exif"),  # 50 s after b: same visit
            ("d", "10:03:00", True, "exif"),  # 80 s after c: new visit
        ]
    )
    out, visits = assign_visits(ph, None, VisitConfig(rule="gap", max_gap_seconds=60))
    ids = _ids(out)
    assert ids["a"] == ids["b"] == ids["c"] != ids["d"]
    assert len(visits) == 2
    assert list(out["is_duplicate"]) == [False, True, True, False]
    v = visits.iloc[0]
    assert v["n_photos"] == 3 and v["duration_seconds"] == 100 and v["rule"] == "gap"


def test_window_rule_measures_from_first_photo():
    ph = _photos(
        [
            ("a", "10:00:00", True, "exif"),
            ("b", "10:00:15", True, "exif"),
            ("c", "10:00:30", True, "exif"),  # 30 s after a: new visit
        ]
    )
    out, visits = assign_visits(
        ph, None, VisitConfig(rule="window", window_seconds=18)
    )
    ids = _ids(out)
    assert ids["a"] == ids["b"] != ids["c"]
    assert len(visits) == 2


def test_duration_cap_splits_long_gap_chain():
    rows = [(f"p{i}", f"10:{i:02d}:00", True, "exif") for i in range(6)]
    vc = VisitConfig(rule="gap", max_gap_seconds=60, max_duration_seconds=120)
    out, visits = assign_visits(_photos(rows), None, vc)
    assert list(visits["n_photos"]) == [3, 3]


def test_split_by_hummingbird():
    ph = _photos(
        [
            ("a", "10:00:00", False, "exif"),
            ("b", "10:00:05", True, "exif"),
            ("c", "10:00:10", False, "exif"),
        ]
    )
    out, visits = assign_visits(ph, None, VisitConfig(split_by_hummingbird=True))
    ids = _ids(out)
    assert ids["a"] == ids["c"] != ids["b"]
    assert sorted(visits["stream"]) == ["hummingbird", "other"]
    assert not out.set_index("filename").loc["b", "is_duplicate"]

    out, visits = assign_visits(ph, None, VisitConfig(split_by_hummingbird=False))
    assert len(visits) == 1 and visits.iloc[0]["stream"] == "bird"


def test_cameras_never_share_a_visit():
    ph = _photos(
        [
            ("a", "10:00:00", True, "exif", "CAMERA 1"),
            ("b", "10:00:05", True, "exif", "CAMERA 2"),
        ]
    )
    _, visits = assign_visits(ph, None, VisitConfig())
    assert len(visits) == 2


@pytest.mark.parametrize(
    "rule,min_photos,expected",
    [
        ("any", 1, True),
        ("any", 2, False),
        ("majority", 1, False),  # 1 of 3 photos
        ("mean_p", 1, False),  # mean of 0.9, 0.1, 0.1 = 0.37
    ],
)
def test_hummingbird_call_rules(rule, min_photos, expected):
    ph = _photos(
        [
            ("a", "10:00:00", True, "exif"),
            ("b", "10:00:05", False, "exif"),
            ("c", "10:00:10", False, "exif"),
        ]
    )
    birds = pd.DataFrame(
        {
            "filename": ["a", "b", "c"],
            "classification_confidence": [0.9, 0.1, 0.1],
        }
    )
    vc = VisitConfig(
        split_by_hummingbird=False, hummingbird_rule=rule, min_photos=min_photos
    )
    _, visits = assign_visits(ph, birds, vc)
    assert len(visits) == 1
    assert bool(visits.iloc[0]["is_hummingbird_visit"]) is expected
    assert visits.iloc[0]["max_p_hummingbird"] == pytest.approx(0.9)


def test_mean_p_and_majority_accept():
    ph = _photos(
        [("a", "10:00:00", True, "exif"), ("b", "10:00:05", True, "exif")]
        + [("c", "10:00:10", False, "exif")]
    )
    birds = pd.DataFrame(
        {"filename": ["a", "b", "c"], "classification_confidence": [0.9, 0.8, 0.3]}
    )
    for rule in ("majority", "mean_p"):
        vc = VisitConfig(split_by_hummingbird=False, hummingbird_rule=rule)
        _, visits = assign_visits(ph, birds, vc)
        assert bool(visits.iloc[0]["is_hummingbird_visit"])


def test_mixed_exif_and_ocr_times_use_fallback():
    # b and c have only OCR minutes.  a-b: 40 s apart by the clock, but b is
    # minute-precision, so the fallback (window 59 s within the minute) decides.
    ph = _photos(
        [
            ("a", "10:00:20", True, "exif"),
            ("b", "10:01:00", True, "ocr"),
            ("c", "10:01:00", True, "ocr"),
            ("d", "10:02:00", True, "ocr"),
        ]
    )
    vc = VisitConfig(
        rule="gap", max_gap_seconds=60, fallback_rule="window", fallback_seconds=59
    )
    out, visits = assign_visits(ph, None, vc)
    ids = _ids(out)
    # a-b: fallback window from a's start: 40 s <= 59 -> joined
    assert ids["a"] == ids["b"] == ids["c"]
    # d: 100 s after the visit's first photo -> new visit
    assert ids["d"] != ids["a"]
    v = visits.set_index("first_photo").loc["a"]
    assert v["rule"] == "fallback" and v["time_source"] == "ocr"


def test_same_minute_ordered_by_filename():
    ph = _photos(
        [
            ("WSCT0003", "10:01:00", True, "ocr"),
            ("WSCT0001", "10:01:00", True, "ocr"),
            ("WSCT0002", "10:01:00", True, "ocr"),
        ]
    )
    out, visits = assign_visits(ph, None, VisitConfig())
    assert visits.iloc[0]["first_photo"] == "WSCT0001"
    assert not out.set_index("filename").loc["WSCT0001", "is_duplicate"]


def test_blank_and_untimed_photos():
    ph = _photos([("a", "10:00:00", True, "exif"), ("b", None, True, None)])
    ph = pd.concat(
        [ph, pd.DataFrame([{"filename": "z", "has_bird": False}])], ignore_index=True
    )
    out, visits = assign_visits(ph, None, VisitConfig())
    assert len(visits) == 2  # an untimed bird photo is a visit of its own
    z = out.set_index("filename").loc["z"]
    assert pd.isna(z["visit_id"]) and not z["is_duplicate"]


def test_visit_config_from_new_and_legacy_keys():
    assert visit_config({}) is None
    vc = visit_config({"deduplication": {"window_seconds": 30}})
    assert vc.rule == "window" and vc.window_seconds == 30
    vc = visit_config(
        {
            "visits": {"rule": "gap", "max_gap_seconds": 45},
            "deduplication": {"window_seconds": 30},
            "classifier": {"confidence_threshold": 0.7},
        }
    )
    assert vc.rule == "gap" and vc.max_gap_seconds == 45 and vc.p_threshold == 0.7
    with pytest.raises(KeyError):
        visit_config({"visits": {"rul": "gap"}})
    with pytest.raises(ValueError):
        visit_config({"visits": {"rule": "cluster"}})


def test_shipped_config_has_valid_visits():
    from humming_bird_detection.config import load_config

    vc = visit_config(load_config())
    assert vc is not None and vc.rule == "gap" and vc.max_gap_seconds == 60
