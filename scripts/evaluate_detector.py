"""Evaluate bird detectors end to end on a labelled test set (SPECS.md F9).

Two stages, so the expensive inference runs once per model:

``run``   Runs one detector on every test image and caches raw results as
          JSON: direct-pass detections at a low confidence floor, SAHI
          detections for each tile grid (only on images whose direct pass
          stays below ``--sahi-below``; above it the pipeline never tiles in the
          scored threshold range), the classifier's P(hummingbird) per box, and
          CPU seconds.
``score`` Replays the pipeline's decision rule on the caches for a sweep of
          detection thresholds and SAHI settings, and scores it against the
          photo labels (``data/interim/test_data_labels.csv``):

          - bird presence per photo: recall, false positives on blank photos
          - hummingbird per photo (detector + classifier): precision, recall, F1
          - per-camera recall, and seconds per image

          A pipeline output (``observations_per_photo.csv``) can be scored the
          same way with ``--predictions``.

Decision rule replayed (``BirdDetector.detect``): keep direct detections
>= t; only if none survive, use SAHI detections >= t.  A photo has a
hummingbird if a kept detection has P(hummingbird) >= the classifier threshold.

Usage::

    python scripts/evaluate_detector.py run --weights models/YOLO/yolo11x.pt \\
        --images data/raw/test_data --out reports/eval_cache
    python scripts/evaluate_detector.py score --cache reports/eval_cache \\
        --labels data/interim/test_data_labels.csv --out reports/detector_eval.csv
    python scripts/evaluate_detector.py score --labels data/interim/test_data_labels.csv \\
        --predictions output/test_data_run_ft/observations_per_photo.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

LABELS = ("none", "other", "hummingbird")
GRIDS = {"off": None, "2x1": (2, 1), "3x2": (3, 2)}
_CAM = re.compile(r"^(\d+)_")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _bird_class_id(model_path: Path) -> int:
    from ultralytics import YOLO  # noqa: PLC0415

    names = YOLO(str(model_path)).names
    if len(names) == 1:  # 1-class fine-tuned model (Ultralytics may name it 'item')
        return next(iter(names))
    ids = [i for i, n in names.items() if str(n).lower() == "bird"]
    if not ids:
        raise SystemExit(f"{model_path} has no 'bird' class: {names}")
    return ids[0]


def run(args: argparse.Namespace) -> Path:
    import cv2  # noqa: PLC0415

    from humming_bird_detection.config import load_config  # noqa: PLC0415
    from humming_bird_detection.data.preprocessing import (
        crop_and_resize,
    )  # noqa: PLC0415
    from humming_bird_detection.models.classifier import (
        build_classifier,
    )  # noqa: PLC0415
    from humming_bird_detection.models.detector import BirdDetector  # noqa: PLC0415

    cfg = load_config(args.config)
    margin = cfg["image"]["margin_px"]
    cls_id = _bird_class_id(args.weights)
    detectors = {
        g: BirdDetector(
            args.weights,
            bird_class_id=cls_id,
            confidence_threshold=args.floor,
            slice_grid=grid,
            imgsz=args.imgsz,
            device=args.device,
        )
        for g, grid in GRIDS.items()
    }
    classifier = build_classifier(cfg)
    images = sorted(
        p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}
    )
    if args.limit:
        images = images[: args.limit]

    def _classify(img, dets):
        keep = [d for d in dets if d.confidence >= args.classify_floor]
        probs = {}
        if keep:
            crops = [
                crop_and_resize(
                    img,
                    d.bbox,
                    pad_fraction=cfg["preprocessing"]["pad_fraction"],
                    output_size=cfg["classifier"]["image_size"],
                )
                for d in keep
            ]
            probs = {id(d): p for d, (_, p) in zip(keep, classifier.predict(crops))}
        return [
            {"bbox": list(d.bbox), "conf": d.confidence, "p_hb": probs.get(id(d))}
            for d in dets
        ]

    out: dict = {
        "weights": args.weights.name,
        "bird_class_id": cls_id,
        "imgsz": args.imgsz,
        "floor": args.floor,
        "sahi_below": args.sahi_below,
        "images": {},
    }
    for i, path in enumerate(images, 1):
        img = cv2.imread(str(path))[:-margin]
        t = time.perf_counter()
        direct = detectors["off"]._detect_direct(img)
        rec = {"direct_s": time.perf_counter() - t, "direct": _classify(img, direct)}
        if max((d.confidence for d in direct), default=0.0) < args.sahi_below:
            for g in ("2x1", "3x2"):
                t = time.perf_counter()
                dets = detectors[g]._detect_tiled(img)
                rec[f"sahi_{g}_s"] = time.perf_counter() - t
                rec[f"sahi_{g}"] = _classify(img, dets)
        out["images"][path.name] = rec
        if i % 20 == 0:
            print(f"  {args.weights.name}: {i}/{len(images)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.weights.stem}.json"
    dest.write_text(json.dumps(out))
    return dest


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def read_labels(path: Path) -> dict[str, str]:
    with path.open() as fh:
        return {r["filename"]: r["label"] for r in csv.DictReader(fh)}


def decide(rec: dict, t: float, grid: str, cls_t: float) -> tuple[bool, bool, float]:
    """Replay BirdDetector.detect + classifier: (has_bird, has_hb, seconds)."""
    kept = [d for d in rec["direct"] if d["conf"] >= t]
    secs = rec["direct_s"]
    if not kept and grid != "off":
        if f"sahi_{grid}" not in rec:
            raise ValueError(
                f"Cache lacks SAHI {grid} for an image with direct max >= threshold"
            )
        kept = [d for d in rec[f"sahi_{grid}"] if d["conf"] >= t]
        secs += rec[f"sahi_{grid}_s"]
    has_hb = any((d["p_hb"] or 0.0) >= cls_t for d in kept)
    return bool(kept), has_hb, secs


def metrics(labels: dict[str, str], pred: dict[str, tuple[bool, bool]]) -> dict:
    files = sorted(labels)
    bird = [f for f in files if labels[f] != "none"]
    blank = [f for f in files if labels[f] == "none"]
    hb = {f for f in files if labels[f] == "hummingbird"}
    p_bird = {f for f in files if pred.get(f, (False, False))[0]}
    p_hb = {f for f in files if pred.get(f, (False, False))[1]}
    tp = len(p_hb & hb)
    prec = tp / len(p_hb) if p_hb else float("nan")
    rec = tp / len(hb) if hb else float("nan")
    m = {
        "bird_recall": sum(f in p_bird for f in bird) / len(bird),
        "bird_fp": sum(f in p_bird for f in blank),
        "hb_precision": prec,
        "hb_recall": rec,
        "hb_f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
        "hb_fp": len(p_hb - hb),
        "hb_fn": len(hb - p_hb),
    }
    for cam in sorted({_CAM.match(f)[1] for f in files}):
        cb = [f for f in bird if f.startswith(cam + "_")]
        if cb:
            m[f"bird_recall_cam{cam}"] = sum(f in p_bird for f in cb) / len(cb)
    return m


def score_caches(
    cache_dir: Path,
    labels: dict[str, str],
    thresholds,
    grids,
    cls_t,
    ensembles: dict[str, list[str]],
) -> list[dict]:
    caches = {
        p.stem: json.loads(p.read_text()) for p in sorted(cache_dir.glob("*.json"))
    }
    for name, members in ensembles.items():
        imgs = {}
        for f in labels:
            recs = [caches[m]["images"][f] for m in members]
            merged = {
                "direct_s": sum(r["direct_s"] for r in recs),
                "direct": [d for r in recs for d in r["direct"]],
            }
            for g in ("2x1", "3x2"):
                if all(f"sahi_{g}" in r for r in recs):
                    merged[f"sahi_{g}"] = [d for r in recs for d in r[f"sahi_{g}"]]
                    merged[f"sahi_{g}_s"] = sum(r[f"sahi_{g}_s"] for r in recs)
            imgs[f] = merged
        caches[name] = {
            "images": imgs,
            "sahi_below": min(caches[m]["sahi_below"] for m in members),
        }
    rows = []
    for name, cache in caches.items():
        missing = set(labels) - set(cache["images"])
        if missing:
            print(
                f"skip {name}: {len(missing)} labelled images not in cache",
                file=sys.stderr,
            )
            continue
        for grid in grids:
            for t in thresholds:
                if grid != "off" and t > cache["sahi_below"]:
                    continue
                pred, secs = {}, []
                for f in labels:
                    b, h, s = decide(cache["images"][f], t, grid, cls_t)
                    pred[f] = (b, h)
                    secs.append(s)
                rows.append(
                    {
                        "model": name,
                        "sahi": grid,
                        "threshold": t,
                        **metrics(labels, pred),
                        "s_per_img": sum(secs) / len(secs),
                    }
                )
    return rows


def score_predictions(path: Path, labels: dict[str, str]) -> dict:
    """Score a pipeline observations_per_photo.csv; unlisted photos have no bird."""
    with path.open() as fh:
        pred = {
            r["filename"]: (
                int(r["num_total_birds"]) > 0,
                r["has_hummingbird"].strip().lower() == "true",
            )
            for r in csv.DictReader(fh)
        }
    return metrics(labels, pred)


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else v


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--weights", type=Path, required=True)
    r.add_argument("--images", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--config", type=Path, default=None)
    r.add_argument("--imgsz", type=int, default=640)
    r.add_argument(
        "--floor", type=float, default=0.05, help="lowest detection conf cached"
    )
    r.add_argument("--classify-floor", type=float, default=0.05)
    r.add_argument("--sahi-below", type=float, default=0.5)
    r.add_argument("--device", default="cpu")
    r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--labels", type=Path, required=True)
    s.add_argument("--cache", type=Path)
    s.add_argument("--predictions", type=Path)
    s.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5]
    )
    s.add_argument("--grids", nargs="+", default=list(GRIDS))
    s.add_argument("--classifier-threshold", type=float, default=0.5)
    s.add_argument(
        "--ensemble",
        action="append",
        default=[],
        metavar="NAME=A,B",
        help="union of cached models, e.g. coco_11x+26x=yolo11x,yolo26x",
    )
    s.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "run":
        print(f"Wrote {run(args)}")
        return
    labels = read_labels(args.labels)
    if args.predictions:
        m = score_predictions(args.predictions, labels)
        print(json.dumps({k: _fmt(v) for k, v in m.items()}, indent=2))
        return
    if not args.cache:
        ap.error("score needs --cache or --predictions")
    ens = {}
    for e in args.ensemble:
        name, _, members = e.partition("=")
        ens[name] = members.split(",")
    rows = score_caches(
        args.cache, labels, args.thresholds, args.grids, args.classifier_threshold, ens
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    cols = [
        "model",
        "sahi",
        "threshold",
        "bird_recall",
        "bird_fp",
        "hb_precision",
        "hb_recall",
        "hb_f1",
        "s_per_img",
    ]
    print("\t".join(cols))
    for row in rows:
        print("\t".join(str(_fmt(row[c])) for c in cols))


if __name__ == "__main__":
    main()
