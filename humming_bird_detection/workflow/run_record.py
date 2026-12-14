"""Provenance record of one pipeline run (``run.json``).

The record answers, for anyone reading the outputs later: which software and
which model files produced them, with which configuration, on which photos,
how long it took, and what went wrong along the way.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import pandas as pd

RUN_RECORD_VERSION = 1


class WarningCollector(logging.Handler):
    """Logging handler that counts WARNING+ records and keeps the first few."""

    def __init__(self, keep: int = 50) -> None:
        super().__init__(level=logging.WARNING)
        self.keep = keep
        self.count = 0
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1
        if len(self.messages) < self.keep:
            self.messages.append(
                f"{record.levelname} {record.name}: {record.getMessage()}"
            )


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def model_file_info(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"file": p.name, "path": str(p), "exists": False}
    return {
        "file": p.name,
        "path": str(p),
        "bytes": p.stat().st_size,
        "sha256": file_sha256(p),
    }


def _version(dist: str) -> str | None:
    try:
        return importlib_metadata.version(dist)
    except importlib_metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    repo = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


def _jsonable(obj: Any) -> Any:
    """Convert ruamel/numpy/pandas values into plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def summarize_tables(photos: pd.DataFrame, birds: pd.DataFrame) -> dict[str, Any]:
    """Counts that describe the run's results and data quality."""
    out: dict[str, Any] = {"photos": int(len(photos))}
    if photos.empty:
        return out
    out["photos_by_status"] = {
        str(k): int(v) for k, v in photos["status"].value_counts().items()
    }
    out["photos_with_bird"] = int(photos["has_bird"].sum())
    out["photos_with_hummingbird"] = int(photos["has_hummingbird"].sum())
    out["photos_blank"] = int((~photos["has_bird"]).sum())
    if "detector_pass" in photos:
        out["detector_pass"] = {
            str(k): int(v)
            for k, v in photos["detector_pass"]
            .fillna("unknown")
            .value_counts()
            .items()
        }
    if not birds.empty and "class" in birds:
        out["no_bird_detections"] = int(birds["class"].eq("no_bird").sum())
        birds = birds[birds["class"] != "no_bird"]
    out["bird_detections"] = int(len(birds))
    if not birds.empty and "is_hummingbird" in birds:
        out["hummingbird_detections"] = int(birds["is_hummingbird"].astype(bool).sum())
    if "is_duplicate" in photos:
        out["photos_flagged_duplicate"] = int(photos["is_duplicate"].sum())
    if "is_suspected_duplicate" in photos:
        out["photos_flagged_suspected_duplicate"] = int(
            photos["is_suspected_duplicate"].sum()
        )
    secs = pd.to_numeric(photos.get("seconds"), errors="coerce")
    if secs is not None and secs.notna().any():
        out["seconds_per_photo_mean"] = round(float(secs.mean()), 3)
    dt = pd.to_datetime(photos.get("datetime"), errors="coerce")
    if dt is not None and dt.notna().any():
        out["first_photo"] = dt.min().strftime("%Y-%m-%dT%H:%M")
        out["last_photo"] = dt.max().strftime("%Y-%m-%dT%H:%M")
    out["cameras"] = sorted(str(c) for c in photos["camera"].dropna().unique())
    return out


def build_run_record(
    *,
    cfg: dict,
    input_dir: str | Path,
    output_dir: str | Path,
    started: datetime,
    finished: datetime,
    photos: pd.DataFrame,
    birds: pd.DataFrame,
    model_paths: dict[str, Path],
    options: dict[str, Any],
    warnings: WarningCollector | None = None,
    outputs: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "run_record_version": RUN_RECORD_VERSION,
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "duration_seconds": round((finished - started).total_seconds(), 1),
        "input_dir": str(Path(input_dir).resolve()),
        "output_dir": str(Path(output_dir).resolve()),
        "outputs": outputs or {},
        "options": _jsonable(options),
        "software": {
            "humming_bird_detection": _version("humming_bird_detection"),
            "git_commit": _git_commit(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": _version("torch"),
            "ultralytics": _version("ultralytics"),
            "sahi": _version("sahi"),
            "easyocr": _version("easyocr"),
        },
        "models": {role: model_file_info(p) for role, p in model_paths.items()},
        "config": _jsonable(cfg),
        "results": summarize_tables(photos, birds),
        "warnings": {
            "count": warnings.count if warnings else None,
            "first": warnings.messages if warnings else [],
        },
    }


def write_run_record(record: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(record, indent=2))
    return path
