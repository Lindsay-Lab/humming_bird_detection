"""Pipeline orchestration: process images and write observation CSV."""

from __future__ import annotations

import csv
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

from humming_bird_detection.data.metadata import (
    capture_time,
    extract_margin,
    light_regime,
    parse_metadata,
    read_exif,
)
from humming_bird_detection.data.preprocessing import crop_and_resize
from humming_bird_detection.models.classifier import HummingbirdClassifier
from humming_bird_detection.models.detector import BirdDetector
from humming_bird_detection.workflow.postprocessing import (
    apply_postprocessors,
    build_postprocessors,
)
from humming_bird_detection.workflow.background import (
    STATUS_OFF,
    BackgroundConfig,
    BackgroundFilter,
)
from humming_bird_detection.workflow.visits import assign_visits, visit_config

logger = logging.getLogger(__name__)

# Column order for the incremental bird-level record CSV.  Kept explicit so
# that a partially written file (from an interrupted run) can be re-read and
# resumed deterministically.
_RECORD_FIELDS = [
    "filename",
    "datetime",
    "date",
    "time",
    "temperature",
    "camera",
    "bird_index",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "detection_confidence",
    "classification_confidence",
    "class",
    "p_hummingbird",
    "p_other_bird",
    "p_no_bird",
    "is_hummingbird",
    "bg_changed_fraction",
    "bg_status",
    "ocr_repairs",
]


def _iter_progress(iterable, total: int, desc: str):
    """Yield items from *iterable* with a tqdm progress bar when available.

    Falls back to periodic INFO logging (every 10 items) if tqdm is not
    installed or stderr is not a TTY, so long runs are never silent.
    """
    try:
        from tqdm import tqdm  # noqa: PLC0415

        yield from tqdm(iterable, total=total, desc=desc, unit="img")
        return
    except Exception:  # pragma: no cover - tqdm always present via deps
        pass

    start = time.monotonic()
    for i, item in enumerate(iterable, start=1):
        yield item
        if i % 10 == 0 or i == total:
            elapsed = time.monotonic() - start
            rate = i / elapsed if elapsed else 0.0
            remaining = (total - i) / rate if rate else float("nan")
            logger.info(
                "%s: %d/%d images (%.1f%%, %.2fs/img, ~%.0fs remaining)",
                desc,
                i,
                total,
                100.0 * i / total if total else 0.0,
                1.0 / rate if rate else float("nan"),
                remaining,
            )


# Column order of the photo-level table (one row per processed photo, blanks
# included).  Counts and flags are joined in after post-processing.
_PHOTO_FIELDS = [
    "filename",
    "datetime",
    "time_source",
    "light",
    "date",
    "time",
    "temperature",
    "camera",
    "status",
    "detector_pass",
    "num_detections",
    "num_no_bird",
    "num_background_dropped",
    "image_width",
    "image_height",
    "seconds",
    "ocr_repairs",
]

# Values of the photo-level ``status`` column.
STATUS_OK = "ok"  # image read and OCR found date, time and camera
STATUS_OCR_INCOMPLETE = "ocr_incomplete"  # some metadata field could not be read
STATUS_NO_OCR = "ocr_skipped"  # blank photo and metadata.ocr_all_photos is false
STATUS_UNREADABLE = "unreadable"  # the file could not be decoded as an image
STATUS_ERROR = "error"  # processing raised an exception (see the log)


def _photo_record(name: str, **fields) -> dict:
    rec = {k: None for k in _PHOTO_FIELDS}
    rec.update({"filename": name, "num_detections": 0, **fields})
    return rec


def process_photo(
    image_path: str | Path,
    detector: BirdDetector,
    classifier: HummingbirdClassifier,
    cfg: dict,
    name: str | None = None,
    bg_filter: BackgroundFilter | None = None,
) -> tuple[dict, list[dict]]:
    """Process one photo; return (photo record, bird records).

    The photo record exists for every photo, blanks and unreadable files
    included, and carries the OCR metadata and a ``status``.  OCR runs on
    blank photos only when ``metadata.ocr_all_photos`` is true (the shipped
    config sets it; an absent key keeps the older bird-photos-only behaviour).
    *name* is the identifier written to the ``filename`` column; it defaults
    to the file name and is the path relative to the input directory in
    recursive runs.
    """
    t0 = time.perf_counter()
    image_path = Path(image_path)
    name = name or image_path.name
    margin_px: int = cfg["image"]["margin_px"]
    ocr_all = bool(cfg.get("metadata", {}).get("ocr_all_photos", False))

    image = cv2.imread(str(image_path))
    if image is None:
        logger.warning("Could not read image: %s", image_path)
        return (
            _photo_record(
                name, status=STATUS_UNREADABLE, seconds=time.perf_counter() - t0
            ),
            [],
        )

    h, w = image.shape[:2]
    margin = extract_margin(image, margin_px)
    inference_image = image[:-margin_px, :, :]

    detections = detector.detect(inference_image)
    detector_pass = getattr(detector, "last_pass", None)
    if not isinstance(detector_pass, str):  # mocks and older detectors
        detector_pass = None
    bg_info = [{"bg_changed_fraction": None, "bg_status": STATUS_OFF}] * len(
        detections
    )
    n_bg_dropped = 0
    if bg_filter is not None and detections:
        detections, bg_info, n_bg_dropped = bg_filter.decide(image_path, detections)

    metadata = None
    if detections or ocr_all:
        metadata = parse_metadata(image_path.name, margin)

    meta_cfg = cfg.get("metadata", {})
    exif = read_exif(image_path)
    when, time_source = capture_time(
        exif.datetime,
        getattr(metadata, "date", None),
        getattr(metadata, "time", None),
        prefer=meta_cfg.get("time_source", "exif"),
    )
    iso_when = when.strftime("%Y-%m-%dT%H:%M:%S") if when is not None else None
    light = light_regime(
        inference_image,
        exif.flash_fired,
        night_saturation=float(meta_cfg.get("night_saturation", 0.05)),
        night_brightness=float(meta_cfg.get("night_brightness", 0.15)),
    )

    records = []
    if detections:
        crops = [
            crop_and_resize(
                inference_image,
                d.bbox,
                pad_fraction=cfg["preprocessing"]["pad_fraction"],
                output_size=cfg["classifier"]["image_size"],
            )
            for d in detections
        ]
        predictions = _classify(classifier, crops)
        for i, (det, pred, bg) in enumerate(zip(detections, predictions, bg_info)):
            x1, y1, x2, y2 = det.bbox
            records.append(
                {
                    "filename": name,
                    "datetime": iso_when,
                    "date": metadata.date,
                    "time": metadata.time,
                    "temperature": metadata.temperature,
                    "camera": metadata.camera_id,
                    "bird_index": i,
                    "bbox_x1": x1,
                    "bbox_y1": y1,
                    "bbox_x2": x2,
                    "bbox_y2": y2,
                    "detection_confidence": det.confidence,
                    "classification_confidence": pred["p_hummingbird"],
                    "class": pred["class"],
                    "p_hummingbird": pred["p_hummingbird"],
                    "p_other_bird": pred["p_other_bird"],
                    "p_no_bird": pred["p_no_bird"],
                    "is_hummingbird": pred["class"] == "hummingbird",
                    "bg_changed_fraction": bg["bg_changed_fraction"],
                    "bg_status": bg["bg_status"],
                    "ocr_repairs": metadata.ocr_repairs,
                }
            )

    if metadata is None:
        status = STATUS_NO_OCR
    elif None in (metadata.date, metadata.time, metadata.camera_id):
        status = STATUS_OCR_INCOMPLETE
    else:
        status = STATUS_OK
    photo = _photo_record(
        name,
        datetime=iso_when,
        time_source=time_source,
        light=light,
        date=getattr(metadata, "date", None),
        time=getattr(metadata, "time", None),
        temperature=getattr(metadata, "temperature", None),
        camera=getattr(metadata, "camera_id", None),
        ocr_repairs=getattr(metadata, "ocr_repairs", None),
        status=status,
        detector_pass=detector_pass,
        num_detections=len(detections),
        num_background_dropped=n_bg_dropped,
        image_width=w,
        image_height=h,
        seconds=round(time.perf_counter() - t0, 3),
    )
    return photo, records


def _classify(classifier, crops: list) -> list[dict]:
    """Class and probabilities per crop.

    A :class:`HummingbirdClassifier` gives all three probabilities; any other
    object with the v1 ``predict`` interface (label, P(hummingbird)) is mapped
    to the same fields, with ``p_no_bird`` empty.
    """
    if isinstance(classifier, HummingbirdClassifier):
        return classifier.classify(crops)
    return [
        {
            "class": "hummingbird" if label else "other_bird",
            "p_hummingbird": float(p),
            "p_other_bird": 1.0 - float(p),
            "p_no_bird": None,
        }
        for label, p in classifier.predict(crops)
    ]


def process_image(
    image_path: str | Path,
    detector: BirdDetector,
    classifier: HummingbirdClassifier,
    cfg: dict,
) -> list[dict]:
    """Process one image: detect birds, classify, extract metadata.

    Returns one record per detected bird (empty list if no birds detected).
    Each record shares the same metadata (filename, date, time, temperature, camera) and
    carries per-bird fields: bird_index, bbox_x1/y1/x2/y2 (pixel coordinates of
    the detection in the original image), detection_confidence,
    classification_confidence, and is_hummingbird label.  See
    :func:`process_photo` for the photo-level record as well.
    """
    return process_photo(image_path, detector, classifier, cfg)[1]


def _list_input_images(input_dir: Path, recursive: bool = False) -> list[Path]:
    """Return the sorted, de-duplicated list of JPEGs in *input_dir*.

    Case-insensitive filesystems can surface the same file twice via both the
    ``*.jpg`` and ``*.JPG`` globs; we de-duplicate by resolved path so each
    image is processed exactly once.  With *recursive*, sub-directories are
    searched too (e.g. one folder per camera or memory card).
    """
    seen: dict[str, Path] = {}
    glob = input_dir.rglob if recursive else input_dir.glob
    for pattern in ("*.jpg", "*.JPG", "*.jpeg", "*.JPEG"):
        for p in glob(pattern):
            if p.is_file():
                seen.setdefault(str(p.resolve()), p)
    return sorted(seen.values(), key=lambda p: p.relative_to(input_dir).as_posix())


def _photo_id(path: Path, input_dir: Path) -> str:
    """Identifier of a photo: its path relative to the input directory.

    For a flat directory this is the file name.  In recursive runs it keeps
    photos with the same name in different folders apart (camera counters
    restart, so names like ``03_WSCT0001.JPG`` recur across memory cards).
    """
    return path.relative_to(input_dir).as_posix()


def process_directory(
    input_dir: str | Path,
    output_csv: str | Path | None,
    detector: BirdDetector,
    classifier: HummingbirdClassifier,
    cfg: dict,
    resume: bool = False,
    progress: bool = True,
    photos_csv: str | Path | None = None,
    recursive: bool = False,
) -> pd.DataFrame:
    """Process all JPEGs in input_dir and write a CSV of observations.

    If output_csv is None, the file is written to
    ``reports/<input_dir_name>_<YYYYMMDD_HHMMSS>.csv``.

    A companion photo-level CSV (one row per processed photo, blank photos
    included) is written to *photos_csv*; by default its path is derived by
    inserting ``_per_photo`` before the ``.csv`` extension.  With *recursive*,
    photos in sub-directories are processed and the ``filename`` column holds
    the path relative to *input_dir*.

    Robustness features
    -------------------
    Detection on CPU is expensive (SAHI tiled inference on a blank image can
    take tens of seconds), so a full directory may take many minutes.  To make
    long runs safe and observable:

    - **Incremental writes.** Every bird-level record is appended to a raw
      ``<output>.partial.csv`` sidecar immediately after each image is
      processed.  If the run is interrupted, completed work is preserved.
    - **Resume.** When *resume* is True and a ``.partial.csv`` sidecar exists,
      images whose filenames already appear in it are skipped and their
      records reloaded, so a killed run can be restarted from where it stopped.
    - **Progress.** When *progress* is True a tqdm progress bar (with ETA) is
      shown; otherwise, or without a TTY, progress is logged periodically.

    Parameters
    ----------
    resume:
        Skip images already recorded in the ``.partial.csv`` sidecar.
    progress:
        Display a progress bar / periodic progress logs.

    Returns
    -------
    pd.DataFrame
        Bird-level DataFrame (one row per bird detection).  The attributes
        ``df.attrs[\"total_images\"]`` and ``df.attrs[\"blank_images\"]`` carry
        the total number of JPEG files processed and the number with no birds.
    """
    input_dir = Path(input_dir)
    if output_csv is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_csv = Path("reports") / f"{input_dir.name}_{timestamp}.csv"
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if photos_csv is None:
        photos_csv = output_csv.parent / output_csv.name.replace(
            ".csv", "_per_photo.csv"
        )
    photos_csv = Path(photos_csv)

    partial_csv = output_csv.parent / (output_csv.stem + ".partial.csv")
    photos_partial = photos_csv.parent / (photos_csv.stem + ".partial.csv")

    jpg_files = _list_input_images(input_dir, recursive=recursive)
    total_images = len(jpg_files)

    bc = BackgroundConfig.from_cfg(cfg)
    bg_filter = None
    if bc.enabled:
        meta_cfg = cfg.get("metadata", {})
        bg_filter = BackgroundFilter(
            jpg_files,
            bc,
            margin_px=cfg["image"]["margin_px"],
            night_saturation=float(meta_cfg.get("night_saturation", 0.05)),
            night_brightness=float(meta_cfg.get("night_brightness", 0.15)),
        )

    # --- Resume: reload records from a prior partial run ---
    prior_records: list[dict] = []
    prior_photos: list[dict] = []
    processed_filenames: set[str] = set()
    if resume and partial_csv.exists():
        prior_df = pd.read_csv(partial_csv)
        prior_records = prior_df.to_dict("records")
        processed_filenames = set(prior_df["filename"].astype(str).unique())
        # Blank images are recorded as a sentinel row with bird_index == -1.
        prior_records = [r for r in prior_records if r.get("bird_index", 0) != -1]
        if photos_partial.exists():
            prior_photos = pd.read_csv(photos_partial).to_dict("records")
            # A photo counts as done only when both sidecars hold it.
            done_photos = {str(r["filename"]) for r in prior_photos}
            processed_filenames &= done_photos
            prior_photos = [
                r for r in prior_photos if str(r["filename"]) in processed_filenames
            ]
            prior_records = [
                r for r in prior_records if str(r["filename"]) in processed_filenames
            ]
        logger.info(
            "Resuming: %d images already processed (from %s)",
            len(processed_filenames),
            partial_csv,
        )

    pending = [
        p for p in jpg_files if _photo_id(p, input_dir) not in processed_filenames
    ]
    logger.info(
        "Processing %d images in %s (%d already done, %d pending)",
        total_images,
        input_dir,
        len(processed_filenames),
        len(pending),
    )

    # --- Open the partial sidecars for incremental appends ---
    resuming = resume and partial_csv.exists()
    if resuming:
        # Rewrite both sidecars with the consistent prior state, so a photo
        # interrupted between the two appends is processed again cleanly.
        pd.DataFrame(
            prior_records
            + [
                {"filename": f, "bird_index": -1}
                for f in sorted(
                    processed_filenames - {str(r["filename"]) for r in prior_records}
                )
            ],
            columns=_RECORD_FIELDS,
        ).to_csv(partial_csv, index=False)
        pd.DataFrame(prior_photos, columns=_PHOTO_FIELDS).to_csv(
            photos_partial, index=False
        )
    fh = partial_csv.open("a" if resuming else "w", newline="")
    pfh = photos_partial.open("a" if resuming else "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=_RECORD_FIELDS)
    pwriter = csv.DictWriter(pfh, fieldnames=_PHOTO_FIELDS)
    if not resuming:
        writer.writeheader()
        pwriter.writeheader()

    records: list[dict] = list(prior_records)
    photos: list[dict] = list(prior_photos)
    iterator = pending
    if progress:
        iterator = _iter_progress(pending, total=len(pending), desc="Detecting")

    try:
        for img_path in iterator:
            name = _photo_id(img_path, input_dir)
            try:
                photo, img_records = process_photo(
                    img_path, detector, classifier, cfg, name=name, bg_filter=bg_filter
                )
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    raise
                logger.exception("Processing failed for %s", img_path)
                photo, img_records = _photo_record(name, status=STATUS_ERROR), []
            except Exception:
                # One corrupt file must not end a run over tens of thousands.
                logger.exception("Processing failed for %s", img_path)
                photo, img_records = _photo_record(name, status=STATUS_ERROR), []
            if img_records:
                for rec in img_records:
                    writer.writerow({k: rec.get(k) for k in _RECORD_FIELDS})
                records.extend(img_records)
            else:
                # Sentinel row so blanks are counted correctly on resume.
                writer.writerow({"filename": name, "bird_index": -1})
            fh.flush()
            pwriter.writerow(photo)
            pfh.flush()
            photos.append(photo)
    finally:
        fh.close()
        pfh.close()

    # Reconstruct blank count from the full image set vs. images with records.
    filenames_with_birds = {str(r["filename"]) for r in records}
    blank_count = total_images - len(filenames_with_birds)

    df = pd.DataFrame(records, columns=_RECORD_FIELDS if not records else None)
    df = apply_postprocessors(df, build_postprocessors(cfg))
    # --- Photo-level table and visits (V2), before the bird table is written,
    # so visit ids and duplicate flags reach both tables ---
    photos_df = build_photo_table(photos, df)
    vc = visit_config(cfg)
    visits_path = None
    if vc is not None:
        photos_df, visits_df = assign_visits(photos_df, df, vc)
        flags = photos_df.set_index(photos_df["filename"].astype(str))
        if not df.empty:
            key = df["filename"].astype(str)
            df["visit_id"] = key.map(flags["visit_id"])
            df["is_duplicate"] = key.map(flags["is_duplicate"]).astype(bool)
        else:
            df["visit_id"] = pd.Series(dtype=object)
            df["is_duplicate"] = pd.Series(dtype=bool)
        visits_path = _visits_path(photos_csv)
        visits_df.to_csv(visits_path, index=False)
        df.attrs["visits_csv"] = str(visits_path)
    df.attrs["total_images"] = total_images
    df.attrs["blank_images"] = blank_count

    df.to_csv(output_csv, index=False)
    logger.info(
        "Processed %d images; wrote %d bird records to %s (%d blank images)",
        total_images,
        len(records),
        output_csv,
        blank_count,
    )

    # --- Photo-level CSV: every photo, with bird counts and flags joined in ---
    photos_df.to_csv(photos_csv, index=False)
    df.attrs["photos_csv"] = str(photos_csv)
    logger.info("Photo table written to %s (%d photos)", photos_csv, len(photos_df))

    # Success — remove the partial sidecars now that final outputs are written.
    for path in (partial_csv, photos_partial):
        try:
            path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - best-effort cleanup
            logger.debug("Could not remove partial file %s", path)

    return df


def _visits_path(photos_csv: Path) -> Path:
    """visits.csv next to photos.csv (``x_per_photo.csv`` -> ``x_visits.csv``)."""
    name = photos_csv.name
    if name == "photos.csv":
        return photos_csv.with_name("visits.csv")
    if "_per_photo" in name:
        return photos_csv.with_name(name.replace("_per_photo", "_visits"))
    return photos_csv.with_name(photos_csv.stem + "_visits.csv")


def build_photo_table(photos: list[dict], birds: pd.DataFrame) -> pd.DataFrame:
    """Join photo records with per-photo bird counts; blank photos get zeros."""
    from humming_bird_detection.workflow.postprocessing import (
        aggregate_to_photos,
    )  # noqa: PLC0415

    base = pd.DataFrame(photos, columns=_PHOTO_FIELDS)
    base["filename"] = base["filename"].astype(str)
    agg = aggregate_to_photos(birds)
    meta_cols = ["datetime", "date", "time", "temperature", "camera", "ocr_repairs"]
    agg = agg.drop(columns=[c for c in meta_cols if c in agg.columns])
    if not agg.empty:
        agg["filename"] = agg["filename"].astype(str)
    out = base.merge(agg, on="filename", how="left")
    for col in ("num_total_birds", "num_hummingbirds", "num_other"):
        if col not in out.columns:
            out[col] = 0
        out[col] = out[col].fillna(0).astype(int)
    if "class" in birds.columns and not birds.empty:
        nb = (
            birds.assign(_nb=birds["class"].eq("no_bird"))
            .groupby(birds["filename"].astype(str))["_nb"]
            .sum()
        )
        out["num_no_bird"] = out["filename"].map(nb).fillna(0).astype(int)
    else:
        out["num_no_bird"] = 0
    out["has_bird"] = out["num_total_birds"] > 0
    out["has_hummingbird"] = out["num_hummingbirds"] > 0
    for col in ("is_duplicate", "is_suspected_duplicate"):
        if col in out.columns:
            out[col] = out[col].astype("boolean").fillna(False).astype(bool)
    # Photos written before V1 (resumed runs) carry no datetime: derive it
    # from the OCR strip, which has minute precision.
    missing = out["datetime"].isna()
    if missing.any():
        out.loc[missing, "datetime"] = _iso_datetime(
            out.loc[missing, "date"], out.loc[missing, "time"]
        )
        has = missing & out["datetime"].notna()
        out.loc[has & out["time_source"].isna(), "time_source"] = "ocr"
    order = [
        "filename",
        "datetime",
        "time_source",
        "light",
        "date",
        "time",
        "temperature",
        "camera",
        "status",
        "has_bird",
        "has_hummingbird",
        "num_total_birds",
        "num_hummingbirds",
        "num_other",
    ]
    rest = [c for c in out.columns if c not in order]
    return (
        out[order + rest].sort_values("filename", kind="stable").reset_index(drop=True)
    )


def _iso_datetime(date: pd.Series, time_: pd.Series) -> pd.Series:
    """'07 APR 2025' + '06:32 AM' -> '2025-04-07T06:32:00'; missing parts -> empty."""
    joined = date.astype("string") + " " + time_.astype("string")
    parsed = pd.to_datetime(joined, format="%d %b %Y %I:%M %p", errors="coerce")
    return parsed.dt.strftime("%Y-%m-%dT%H:%M:%S")
