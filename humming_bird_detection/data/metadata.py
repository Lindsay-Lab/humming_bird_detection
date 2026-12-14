"""OCR-based extraction of camera metadata from photo margin strips."""

from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PhotoMetadata:
    filename: str
    temperature: float | None  # degrees F
    camera_id: str | None  # e.g. "CAMERA 3"
    date: str | None  # "DD MON YYYY"  e.g. "07 APR 2025"
    time: str | None  # "HH:MM AM/PM"  e.g. "06:32 AM"
    ocr_repairs: str | None = None  # comma-joined names of repaired fields


@dataclass
class _OcrToken:
    """One OCR output item: recognised text, its score, and its box."""

    text: str
    confidence: float
    box: list[tuple[float, float]] | None = None


# A time token read below this confidence is re-read with a restricted alphabet
# (see _reocr_time).  Anything at or above it is trusted as isolated by the
# recogniser itself.
_LOW_CONFIDENCE = 0.6
# Minimum confidence gain required to replace an already-valid time with a
# restricted-alphabet re-read.  Without a margin, near-ties would churn values.
_HAPPY_REPLACEMENT_MARGIN = 0.1
# Digits on the camera strip are frequently recognised as their homoglyphs:
# "07 : 1IAM" is the real capture for 07:11 AM.  Applied only inside the
# timestamp region, never to the temperature or camera label.
_CONFUSABLES = str.maketrans(
    {
        "I": "1",
        "l": "1",
        "|": "1",
        "!": "1",
        "O": "0",
        "Q": "0",
        "S": "5",
        "B": "8",
        "Z": "2",
        "G": "6",
        ".": ":",
        ";": ":",
        ",": ":",
    }
)
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")
_TIME_RE = r"(\d{1,2}\s*:\s*\d{2}\s*[AP]M)"
_DATE_RE = r"(\d{1,2}\s+[A-Z]{3}\s+\d{4})"
# Alphabet for the restricted re-read: the timestamp contains digits, a colon,
# and the letters of AM/PM — nothing else.
_TIME_ALLOWLIST = "0123456789:APM"


def extract_margin(image: np.ndarray, margin_px: int) -> np.ndarray:
    """Return the bottom margin_px rows of a BGR image array."""
    return image[-margin_px:, :, :].copy()


# Lazy-initialise EasyOCR reader to avoid paying startup cost at import time.
_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr  # noqa: PLC0415

        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def _read_tokens(reader, image: np.ndarray, **kwargs) -> list[_OcrToken]:
    """Read *image* and return its recognised tokens with confidences.

    Plain-string items are accepted and treated as fully confident: test
    doubles and older EasyOCR call styles return bare text.
    """
    tokens: list[_OcrToken] = []
    for item in reader.readtext(image, detail=1, **kwargs):
        if isinstance(item, str):
            tokens.append(_OcrToken(item, 1.0))
            continue
        box, text, conf = item[0], item[1], item[2]
        tokens.append(_OcrToken(str(text), float(conf), list(box)))
    return tokens


def parse_metadata(filename: str, margin: np.ndarray, reader=None) -> PhotoMetadata:
    """Run OCR on a margin strip and extract structured camera metadata.

    Parameters
    ----------
    filename:
        Image filename used only for warning messages.
    margin:
        BGR image array of the bottom metadata strip (output of extract_margin).
    reader:
        Optional pre-constructed easyocr.Reader instance.  When None the
        module-level lazy singleton is used.  Passing an explicit reader is
        useful for testing (avoid loading GPU/CPU OCR) and for controlling
        which language models are loaded.

    Note: EasyOCR inference is non-deterministic on GPU.  For reproducible
    metadata extraction run with gpu=False (the default singleton does this).
    """
    if reader is None:
        reader = _get_reader()
    tokens = _read_tokens(reader, margin)
    text = " ".join(t.text for t in tokens)

    def _match(pattern: str, field: str, search_text: str | None = None) -> str | None:
        m = re.search(
            pattern, search_text if search_text is not None else text, re.IGNORECASE
        )
        if m is None:
            logger.warning(
                "Could not parse field '%s' from '%s'. OCR text: %r",
                field,
                filename,
                text,
            )
            return None
        return m.group(1)

    # --- Temperature ---
    # The cameras this project targets print the ambient temperature in °F
    # immediately before the "CAMERA <n>" label, e.g. "72°F  CAMERA 3".
    # EasyOCR frequently misreads the "°F" glyph cluster as one of %, P, F,
    # o, or a stray quote — real captures include "107 %", "100 P", "0 82 %".
    # We therefore accept any of those trailing markers.  The search is
    # restricted to the text *before* the CAMERA token so that the two-digit
    # minute portion of the timestamp (which is also followed by "PM"/"P")
    # cannot be mistaken for a temperature reading.
    temp_head = re.split(r"CAMERA", text, maxsplit=1, flags=re.IGNORECASE)[0]
    temp_marker = r"(\d{1,3})\s*[FfPp%'`\"°o]"
    temp_raw = _match(temp_marker, "temperature", search_text=temp_head or text)
    temperature = float(temp_raw) if temp_raw is not None else None

    # Camera ID: literal word CAMERA followed by one or more digits.
    camera_id = _match(r"(CAMERA\s+\d+)", "camera_id")
    # Date: 1–2 digit day, 3-letter uppercase month abbreviation, 4-digit year.
    date = _match(_DATE_RE, "date")

    # Time: 12-hour clock with AM/PM.  OCR spacing around the colon and before
    # the meridiem is unreliable (e.g. "02 : 28PM", "10 :55AM"), so we capture
    # loosely and then normalise to a canonical "HH:MM AM/PM" string that
    # downstream ``strptime`` parsing (deduplication, hourly/daily activity)
    # can consume.  When the recogniser garbles the glyphs themselves there is
    # no loose match to make, so the value is then repaired in two steps:
    #   A. homoglyph substitution inside the timestamp region (free)
    #   B. re-reading that region with a restricted alphabet (one extra OCR)
    # Any field recovered this way is named in ``ocr_repairs`` so that a
    # repaired value is never mistaken for a clean read.
    repairs: list[str] = []
    time = _extract_time(
        reader=reader,
        image=margin,
        tokens=tokens,
        text=text,
        filename=filename,
        repairs=repairs,
    )

    return PhotoMetadata(
        filename=filename,
        temperature=temperature,
        camera_id=camera_id,
        date=date,
        time=time,
        ocr_repairs=",".join(repairs) if repairs else None,
    )


def _extract_time(
    *,
    reader,
    image: np.ndarray,
    tokens: list[_OcrToken],
    text: str,
    filename: str,
    repairs: list[str],
) -> str | None:
    """Return a canonical time, repairing garbled tokens when necessary.

    Appends "time" to *repairs* whenever the returned value did not come
    straight out of the loose match on the raw OCR text.
    """
    raw_match = re.search(_TIME_RE, text, re.IGNORECASE)
    time = _normalize_time(raw_match.group(1) if raw_match else None)
    confidence = _time_region_confidence(tokens) if raw_match else None

    if time is None:
        repaired = _repair_confusables(tokens, text)
        if repaired is not None:
            logger.info(
                "Repaired OCR time for '%s': %r -> %r (homoglyph substitution)",
                filename,
                text,
                repaired,
            )
            repairs.append("time")
            return repaired

    if time is not None and (confidence is None or confidence >= _LOW_CONFIDENCE):
        return time

    # Layer B: the token is missing or was read with little confidence.  Read
    # the timestamp region again with an alphabet that cannot produce the
    # letters which caused the confusion in the first place.
    alt, alt_confidence = _reocr_time(reader, image, tokens)
    if alt is not None and (
        time is None
        or (
            alt_confidence is not None
            and alt != time
            and alt_confidence >= (confidence or 0.0) + _HAPPY_REPLACEMENT_MARGIN
        )
    ):
        logger.info(
            "Repaired OCR time for '%s': %r -> %r (restricted-alphabet re-read)",
            filename,
            time,
            alt,
        )
        repairs.append("time")
        return alt

    if time is None:
        logger.warning(
            "Could not parse field 'time' from '%s'. OCR text: %r",
            filename,
            text,
        )
    return time


def _time_region_tokens(tokens: list[_OcrToken]) -> list[_OcrToken]:
    """Return the tokens that can hold the timestamp.

    The stamp follows the year (or, failing that, the CAMERA label) on every
    camera strip seen so far, which keeps the search off the temperature and
    logo glyphs without hard-coding pixel geometry.
    """
    anchor = None
    for i, token in enumerate(tokens):
        if _YEAR_RE.match(token.text.strip()):
            anchor = i
    if anchor is None:
        for i, token in enumerate(tokens):
            if re.match(r"^CAMERA$", token.text.strip(), re.IGNORECASE):
                anchor = i
    return tokens[anchor + 1 :] if anchor is not None else []


def _time_region_confidence(tokens: list[_OcrToken]) -> float | None:
    """Lowest confidence among the tokens that can hold the timestamp."""
    region = _time_region_tokens(tokens)
    return min((t.confidence for t in region), default=None)


def _repair_confusables(tokens: list[_OcrToken], text: str) -> str | None:
    """Recover a time by mapping homoglyphs, or return None."""
    region = " ".join(t.text for t in _time_region_tokens(tokens))
    if not region:
        # No year/CAMERA anchor: fall back to the text after the date, so the
        # temperature digits at the head of the strip stay out of reach.
        date_match = re.search(_DATE_RE, text, re.IGNORECASE)
        region = text[date_match.end() :] if date_match else ""
    if not region:
        return None
    repaired = region.translate(_CONFUSABLES)
    match = re.search(_TIME_RE, repaired, re.IGNORECASE)
    return _normalize_time(match.group(1) if match else None)


def _reocr_time(
    reader, image: np.ndarray, tokens: list[_OcrToken]
) -> tuple[str | None, float | None]:
    """Re-read the timestamp region with a digits-and-colon alphabet.

    Returns the best canonical time and its OCR confidence, or (None, None)
    when the region cannot be located (no token box available).
    """
    anchor = None
    for token in tokens:
        if _YEAR_RE.match(token.text.strip()) and token.box:
            anchor = token
    if anchor is None or anchor.box is None:
        return None, None

    region = [t for t in _time_region_tokens(tokens) if t.box]
    box_pts = list(anchor.box) + [p for t in region for p in t.box]
    x0 = int(max(p[0] for p in anchor.box))
    x1 = int(max(p[0] for p in box_pts)) if region else image.shape[1]
    y0 = int(min(p[1] for p in box_pts))
    y1 = int(max(p[1] for p in box_pts))
    pad_y = int((y1 - y0) * 0.4)
    x0, x1 = max(0, x0), min(image.shape[1], x1 + 10)
    y0, y1 = max(0, y0 - pad_y), min(image.shape[0], y1 + pad_y)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, None

    crop = image[y0:y1, x0:x1]
    try:
        candidates = _read_tokens(reader, crop, allowlist=_TIME_ALLOWLIST)
    except Exception:  # pragma: no cover - reader-specific failure modes
        logger.exception("Restricted re-read of the timestamp region failed")
        return None, None

    best: tuple[str | None, float | None] = (None, None)
    for token in candidates:
        value = _normalize_time(token.text)
        if value is not None and (best[1] is None or token.confidence > best[1]):
            best = (value, token.confidence)
    if best[0] is None:
        joined = " ".join(t.text for t in candidates)
        match = re.search(_TIME_RE, joined, re.IGNORECASE)
        value = _normalize_time(match.group(1) if match else None)
        if value is not None:
            best = (value, min((t.confidence for t in candidates), default=None))
    return best


def _normalize_time(raw: str | None) -> str | None:
    """Normalise an OCR time string to canonical ``HH:MM AM/PM`` form.

    EasyOCR emits inconsistent spacing around the colon and before the
    meridiem (``02 : 28PM``, ``10 :55AM``, ``6:5 AM``).  We strip all internal
    whitespace, then re-emit a zero-padded 12-hour time with a single space
    before AM/PM so that ``datetime.strptime(..., "%d %b %Y %I:%M %p")``
    succeeds.  Returns None when *raw* is None or cannot be interpreted.
    """
    if raw is None:
        return None
    compact = re.sub(r"\s+", "", raw).upper()
    m = re.match(r"(\d{1,2}):(\d{2})([AP]M)", compact)
    if m is None:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2))
    # Reject readings that are not a legal 12-hour clock time.  Homoglyph
    # repair can produce digit strings; validating the ranges keeps a repaired
    # value from being invented rather than recovered.
    if not 1 <= hour <= 12 or not 0 <= minute <= 59:
        return None
    return f"{hour:02d}:{m.group(2)} {m.group(3)}"


# ---------------------------------------------------------------------------
# EXIF capture time and light regime (SPECS.md V1)
# ---------------------------------------------------------------------------

_EXIF_IFD = 0x8769
_TAG_DATETIME_ORIGINAL = 36867
_TAG_DATETIME = 306
_TAG_FLASH = 37385
_TAG_MAKERNOTE = 37500
_EXIF_CAMERA_RE = re.compile(rb"CAMERA\s*(\d+)", re.IGNORECASE)

LIGHT_DAY = "day"
LIGHT_NIGHT = "night"


@dataclass
class ExifInfo:
    datetime: _dt.datetime | None  # capture time with seconds
    flash_fired: bool | None  # None when the photo carries no Flash tag
    camera: str | None = None  # "CAMERA 1" from the Wingscapes maker note


def read_exif(path: str | Path) -> ExifInfo:
    """Return the EXIF capture time and flash state of a photo; None for missing tags.

    Reads only the file header, not the pixels.  ``DateTimeOriginal`` is
    preferred over the IFD0 ``DateTime`` (which editing software rewrites).
    Bit 0 of the ``Flash`` tag says whether the flash fired.
    """
    from PIL import Image  # noqa: PLC0415

    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(_EXIF_IFD)
    except Exception:
        logger.debug("No readable EXIF in %s", path, exc_info=True)
        return ExifInfo(None, None)
    raw = sub.get(_TAG_DATETIME_ORIGINAL) or exif.get(_TAG_DATETIME)
    when = _parse_exif_datetime(raw)
    flash = sub.get(_TAG_FLASH)
    flash_fired = bool(int(flash) & 1) if isinstance(flash, int) else None
    note = sub.get(_TAG_MAKERNOTE)
    if isinstance(note, str):
        note = note.encode("latin-1", "ignore")
    m = _EXIF_CAMERA_RE.search(note) if isinstance(note, bytes) else None
    camera = f"CAMERA {int(m.group(1))}" if m else None
    return ExifInfo(when, flash_fired, camera)


def _parse_exif_datetime(raw) -> _dt.datetime | None:
    if raw is None:
        return None
    text = str(raw).strip("\x00 ").strip()
    try:
        when = _dt.datetime.strptime(text, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    # Unset camera clocks write their epoch; treat pre-2000 dates as missing.
    return when if when.year >= 2000 else None


def ocr_datetime(date: str | None, time: str | None) -> _dt.datetime | None:
    """Combine OCR date ('07 APR 2025') and time ('06:32 AM'); None if unparseable."""
    if not date or not time:
        return None
    try:
        return _dt.datetime.strptime(f"{date} {time}", "%d %b %Y %I:%M %p")
    except ValueError:
        return None


def capture_time(
    exif_time: _dt.datetime | None,
    date: str | None,
    time: str | None,
    prefer: str = "exif",
) -> tuple[_dt.datetime | None, str | None]:
    """Return (capture time, source) with source 'exif' or 'ocr'.

    ``prefer='exif'`` uses the EXIF time (seconds) and falls back to the OCR
    strip (minutes); ``prefer='ocr'`` uses the strip only, e.g. for a batch
    whose EXIF clock is known to be wrong.
    """
    if prefer not in ("exif", "ocr"):
        raise ValueError(
            f"metadata.time_source must be 'exif' or 'ocr', got {prefer!r}"
        )
    if prefer == "exif" and exif_time is not None:
        return exif_time, "exif"
    ocr = ocr_datetime(date, time)
    if ocr is not None:
        return ocr, "ocr"
    return None, None


def light_regime(
    image: np.ndarray | None,
    flash_fired: bool | None,
    night_saturation: float = 0.05,
    night_brightness: float = 0.15,
) -> str | None:
    """Return 'night' or 'day' for a BGR photo (metadata strip removed).

    Night when the flash fired; otherwise when the mean HSV saturation is
    below *night_saturation* (grey infrared frames) or the mean brightness
    is below *night_brightness* (both on a 0–1 scale).  None when neither
    the flash state nor the image is available.
    """
    if flash_fired:
        return LIGHT_NIGHT
    if image is None or image.size == 0:
        return None if flash_fired is None else LIGHT_DAY
    import cv2  # noqa: PLC0415

    h, w = image.shape[:2]
    scale = min(1.0, 512 / max(h, w))
    small = (
        cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1
        else image
    )
    if small.ndim == 2 or small.shape[2] == 1:
        return LIGHT_NIGHT if small.mean() / 255 < night_brightness else LIGHT_DAY
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].mean() / 255
    val = hsv[..., 2].mean() / 255
    return (
        LIGHT_NIGHT if sat < night_saturation or val < night_brightness else LIGHT_DAY
    )
