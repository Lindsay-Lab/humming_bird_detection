"""Tests for humming_bird_detection.data.metadata."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from humming_bird_detection.data.metadata import (
    PhotoMetadata,
    _normalize_time,
    extract_margin,
    parse_metadata,
)


@pytest.fixture
def margin_image() -> np.ndarray:
    """500×272 BGR image with rendered camera metadata text."""
    img = Image.new("RGB", (500, 272), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((10, 100), "72 F  CAMERA 3  07 APR 2025  06:32 AM", fill=(255, 255, 255))
    # PIL is RGB, OpenCV expects BGR
    arr = np.array(img)[:, :, ::-1].copy()
    return arr


# ---------------------------------------------------------------------------
# extract_margin
# ---------------------------------------------------------------------------


def test_extract_margin_shape():
    image = np.zeros((500, 800, 3), dtype=np.uint8)
    margin = extract_margin(image, margin_px=272)
    assert margin.shape == (272, 800, 3)


# ---------------------------------------------------------------------------
# parse_metadata — happy path (mocked EasyOCR)
# ---------------------------------------------------------------------------


def test_parse_metadata_fields(margin_image):
    ocr_text = "72 F  CAMERA 3  07 APR 2025  06:32 AM"
    mock_reader = MagicMock()
    mock_reader.readtext.return_value = ocr_text.split("  ")

    with patch("humming_bird_detection.data.metadata._reader", mock_reader):
        result = parse_metadata("test.jpg", margin_image)

    assert isinstance(result, PhotoMetadata)
    assert result.temperature == 72.0
    assert result.camera_id is not None and "CAMERA" in result.camera_id
    assert result.date is not None
    assert result.time is not None


# ---------------------------------------------------------------------------
# parse_metadata — all fields missing
# ---------------------------------------------------------------------------


def test_parse_metadata_missing_field():
    blank = np.zeros((272, 500, 3), dtype=np.uint8)
    mock_reader = MagicMock()
    mock_reader.readtext.return_value = []

    with patch("humming_bird_detection.data.metadata._reader", mock_reader):
        result = parse_metadata("blank.jpg", blank)

    assert result.temperature is None
    assert result.camera_id is None
    assert result.date is None
    assert result.time is None


# ---------------------------------------------------------------------------
# parse_metadata — real-world OCR variants
# ---------------------------------------------------------------------------
#
# EasyOCR misreads the Wingscapes "°F" glyph as %, P, o, etc., and emits
# inconsistent spacing around the time colon and meridiem.  These strings are
# verbatim captures from data/raw/test_data; the parser must recover the
# temperature, camera, date, and a strptime-compatible time from each.


@pytest.mark.parametrize(
    "ocr_text, exp_temp, exp_cam, exp_date, exp_time",
    [
        (
            'WINGSCAPES" 107 % CAMERA 3 23 JAN 2024 02 : 28PM',
            107.0,
            "CAMERA 3",
            "23 JAN 2024",
            "02:28 PM",
        ),
        (
            'WINGSCAPES" 89 % CAMERA 3 25 JAN 2024 10 :55AM',
            89.0,
            "CAMERA 3",
            "25 JAN 2024",
            "10:55 AM",
        ),
        (
            'WINGSCAPES" 100 P CAMERA 3 26 JAN 2024 12 :21PM',
            100.0,
            "CAMERA 3",
            "26 JAN 2024",
            "12:21 PM",
        ),
        (
            # Leading battery/degree glyph "0" must not be taken as the temp.
            'WINGSCAPES" 0 82 % CAMERA 4 17 JAN 2024 06 : 02PM',
            82.0,
            "CAMERA 4",
            "17 JAN 2024",
            "06:02 PM",
        ),
        (
            "72 F  CAMERA 3  07 APR 2025  06:32 AM",
            72.0,
            "CAMERA 3",
            "07 APR 2025",
            "06:32 AM",
        ),
    ],
)
def test_parse_metadata_real_world_ocr(
    ocr_text, exp_temp, exp_cam, exp_date, exp_time
):
    mock_reader = MagicMock()
    mock_reader.readtext.return_value = [ocr_text]

    with patch("humming_bird_detection.data.metadata._reader", mock_reader):
        result = parse_metadata("real.jpg", np.zeros((272, 500, 3), dtype=np.uint8))

    assert result.temperature == exp_temp
    assert result.camera_id == exp_cam
    assert result.date == exp_date
    assert result.time == exp_time


def test_parse_metadata_time_is_strptime_compatible():
    """The normalised time must parse with the downstream date/time format."""
    from datetime import datetime

    mock_reader = MagicMock()
    mock_reader.readtext.return_value = [
        'WINGSCAPES" 107 % CAMERA 3 23 JAN 2024 02 : 28PM'
    ]
    with patch("humming_bird_detection.data.metadata._reader", mock_reader):
        result = parse_metadata("real.jpg", np.zeros((272, 500, 3), dtype=np.uint8))

    parsed = datetime.strptime(f"{result.date} {result.time}", "%d %b %Y %I:%M %p")
    assert parsed == datetime(2024, 1, 23, 14, 28)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("02 : 28PM", "02:28 PM"),
        ("10 :55AM", "10:55 AM"),
        ("6:32 AM", "06:32 AM"),
        ("06:32 AM", "06:32 AM"),
        (None, None),
        ("garbage", None),
    ],
)
def test_normalize_time(raw, expected):
    assert _normalize_time(raw) == expected


# ---------------------------------------------------------------------------
# parse_metadata — OCR repair (homoglyph substitution + restricted re-read)
# ---------------------------------------------------------------------------


def _tokens(*items):
    """Build detail=1 OCR items; each item is (text, confidence) or (text, conf, box)."""
    out = []
    for item in items:
        text, conf = item[0], item[1]
        box = item[2] if len(item) > 2 else [[0, 0], [1, 0], [1, 1], [0, 1]]
        out.append((box, text, conf))
    return out


_YEAR_BOX = [[6630, 40], [7234, 40], [7234, 150], [6630, 150]]
_TIME_BOX = [[7316, 40], [8330, 40], [8330, 150], [7316, 150]]


def test_confusable_time_repaired():
    """A homoglyph-garbled time is recovered and flagged as repaired."""
    reader = MagicMock()
    reader.readtext.return_value = _tokens(
        ("WINGSCAPES", 0.96),
        ("69 %", 0.76),
        ("CAMERA", 0.91),
        ("5", 1.0),
        ("08", 1.0),
        ("FEB", 1.0),
        ("2024", 1.0, _YEAR_BOX),
        ("07 : 1IAM", 0.51, _TIME_BOX),
    )
    result = parse_metadata("x.jpg", np.zeros((272, 9000, 3), dtype=np.uint8), reader)

    assert result.time == "07:11 AM"
    assert result.ocr_repairs == "time"
    # Only one OCR pass: substitution alone is enough here.
    assert reader.readtext.call_count == 1


def test_restricted_reread_used_when_substitution_fails():
    """A token the homoglyph map cannot fix is re-read with a digit alphabet."""
    reader = MagicMock()
    reader.readtext.side_effect = [
        _tokens(
            ("CAMERA", 0.9),
            ("08", 1.0),
            ("FEB", 1.0),
            ("2024", 1.0, _YEAR_BOX),
            ("## : &&AM", 0.4, _TIME_BOX),
        ),
        _tokens(("07:11AM", 0.93)),
    ]
    result = parse_metadata("x.jpg", np.zeros((272, 9000, 3), dtype=np.uint8), reader)

    assert result.time == "07:11 AM"
    assert result.ocr_repairs == "time"
    assert reader.readtext.call_count == 2
    assert reader.readtext.call_args.kwargs["allowlist"] == "0123456789:APM"


def test_low_confidence_time_replaced_by_better_reread():
    """A valid but weakly-read time is replaced by a more confident re-read."""
    reader = MagicMock()
    reader.readtext.side_effect = [
        _tokens(
            ("CAMERA", 0.9),
            ("08", 1.0),
            ("FEB", 1.0),
            ("2024", 1.0, _YEAR_BOX),
            ("07 : 15AM", 0.35, _TIME_BOX),
        ),
        _tokens(("07:11AM", 0.90)),
    ]
    result = parse_metadata("x.jpg", np.zeros((272, 9000, 3), dtype=np.uint8), reader)

    assert result.time == "07:11 AM"
    assert result.ocr_repairs == "time"


def test_confident_time_not_reread():
    """A confident, well-formed time is taken as-is — no second OCR pass."""
    reader = MagicMock()
    reader.readtext.return_value = _tokens(
        ("CAMERA", 0.9),
        ("08", 1.0),
        ("FEB", 1.0),
        ("2024", 1.0, _YEAR_BOX),
        ("07 : 11AM", 0.95, _TIME_BOX),
    )
    result = parse_metadata("x.jpg", np.zeros((272, 9000, 3), dtype=np.uint8), reader)

    assert result.time == "07:11 AM"
    assert result.ocr_repairs is None
    assert reader.readtext.call_count == 1


def test_unrecoverable_time_left_none():
    """When no layer recovers a time, the field stays None and nothing is flagged."""
    reader = MagicMock()
    reader.readtext.side_effect = [
        _tokens(
            ("CAMERA", 0.9),
            ("08", 1.0),
            ("FEB", 1.0),
            ("2024", 1.0, _YEAR_BOX),
            ("## : &&AM", 0.4, _TIME_BOX),
        ),
        _tokens(("##:&&", 0.3)),
    ]
    result = parse_metadata("x.jpg", np.zeros((272, 9000, 3), dtype=np.uint8), reader)

    assert result.time is None
    assert result.ocr_repairs is None


@pytest.mark.parametrize("raw", ["13:05 PM", "00:30 AM", "07:60 AM"])
def test_normalize_time_rejects_impossible_clock(raw):
    """Out-of-range hours and minutes are not accepted as repairs."""
    assert _normalize_time(raw) is None


def test_temperature_not_affected_by_time_repair():
    """Homoglyph substitution stays inside the timestamp region."""
    reader = MagicMock()
    reader.readtext.return_value = _tokens(
        ("69 %", 0.76),
        ("CAMERA", 0.91),
        ("5", 1.0),
        ("08", 1.0),
        ("FEB", 1.0),
        ("2024", 1.0, _YEAR_BOX),
        ("07 : 1IAM", 0.51, _TIME_BOX),
    )
    result = parse_metadata("x.jpg", np.zeros((272, 9000, 3), dtype=np.uint8), reader)
    assert result.temperature == 69.0
    assert result.camera_id == "CAMERA 5"
    assert result.date == "08 FEB 2024"


# ---------------------------------------------------------------------------
# EXIF capture time and light regime (SPECS.md V1)
# ---------------------------------------------------------------------------

import datetime as _dt  # noqa: E402

from humming_bird_detection.data.metadata import (  # noqa: E402
    capture_time,
    light_regime,
    read_exif,
)


def _jpeg(
    path, color=(40, 120, 60), when: str | None = None, flash: int | None = None
):
    img = Image.new("RGB", (64, 48), color=color)
    exif = Image.Exif()
    sub = {}
    if when is not None:
        sub[36867] = when
    if flash is not None:
        sub[37385] = flash
    if sub:
        exif[0x8769] = sub
    img.save(path, exif=exif)
    return path


def test_read_exif_time_and_flash(tmp_path):
    p = _jpeg(tmp_path / "a.jpg", when="2024:01:19 06:40:23", flash=1)
    info = read_exif(p)
    assert info.datetime == _dt.datetime(2024, 1, 19, 6, 40, 23)
    assert info.flash_fired is True


def test_read_exif_flash_bit0_only(tmp_path):
    # 0x10 = "flash did not fire, compulsory mode": bit 0 clear.
    assert read_exif(_jpeg(tmp_path / "a.jpg", flash=0x10)).flash_fired is False


def test_read_exif_missing(tmp_path):
    info = read_exif(_jpeg(tmp_path / "a.jpg"))
    assert info.datetime is None and info.flash_fired is None
    assert read_exif(tmp_path / "nope.jpg").datetime is None


def test_read_exif_unset_clock_is_missing(tmp_path):
    assert (
        read_exif(_jpeg(tmp_path / "a.jpg", when="1970:01:01 00:00:00")).datetime
        is None
    )


def test_capture_time_prefers_exif_then_falls_back_to_ocr():
    exif = _dt.datetime(2024, 1, 19, 6, 40, 23)
    assert capture_time(exif, "19 JAN 2024", "06:40 AM") == (exif, "exif")
    assert capture_time(None, "19 JAN 2024", "06:40 AM") == (
        _dt.datetime(2024, 1, 19, 6, 40),
        "ocr",
    )
    assert capture_time(exif, "19 JAN 2024", "06:41 AM", prefer="ocr")[1] == "ocr"
    assert capture_time(None, None, None) == (None, None)
    with pytest.raises(ValueError):
        capture_time(exif, None, None, prefer="gps")


def test_light_flash_means_night():
    day = np.full((40, 60, 3), (60, 140, 80), dtype=np.uint8)
    assert light_regime(day, flash_fired=True) == "night"
    assert light_regime(day, flash_fired=False) == "day"


def test_light_grey_frame_is_night():
    grey = np.full((40, 60, 3), 120, dtype=np.uint8)
    assert light_regime(grey, flash_fired=None) == "night"


def test_light_dark_frame_is_night():
    dark = np.full((40, 60, 3), (10, 25, 15), dtype=np.uint8)
    assert light_regime(dark, flash_fired=False) == "night"


def test_light_unknown_without_image_or_flash():
    assert light_regime(None, flash_fired=None) is None
    assert light_regime(None, flash_fired=False) == "day"
