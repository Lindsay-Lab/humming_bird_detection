"""Visit-level evaluation of a pipeline run against box labels (SPECS.md V10).

Two sub-commands:

``stage``  Symlinks every frame of the validation split of a Roboflow YOLO
           export into one directory (all frames of the validation motion
           events, blanks included; the split is recomputed exactly as in
           ``prepare_detection_data.py``).  Run ``hbd detect`` on it with a low
           detection threshold, then ``score``.
``score``  Scores a run directory (``photos.csv``, ``detections.csv``) against
           box labels, over a sweep of detection and hummingbird thresholds.

Label sources (``--labels``):

* a Roboflow YOLO export directory (``data.yaml``, ``*/labels/*.txt``); the
  label file of photo ``X.jpg`` is ``X.txt`` or Roboflow's ``X_jpg.rf.<hash>.txt``
  (photo ``sub/X.jpg``: ``sub__X``, as ``export_prelabels.py`` names it);
  class ``hummingbird`` is a hummingbird, every other class an other bird;
* a CSV with columns ``filename, x1, y1, x2, y2, class`` (pixels in the full
  photo, class ``hummingbird`` / ``other_bird``; a photo listed with empty
  coordinates is a labelled blank).  Photos absent from the CSV are skipped.

Decision rule replayed per threshold pair (t_det, t_hb): a box counts if its
detection confidence >= t_det; it is a hummingbird if P(hummingbird) >= t_hb,
else ``no_bird`` if the run's classifier gave P(no_bird) > P(other_bird), else
another bird.  Visits are formed by ``workflow.visits.assign_visits`` with the
``visits`` section of the config, for the labels and for the predictions.

Measures (each with a Wilson 95 % interval; with zero errors the rule-of-three
bound 3/n on the error rate is reported too):

* **visit recall**: labelled hummingbird visits with at least one photo in
  which a predicted hummingbird box matches a labelled hummingbird box
  (IoU >= ``--match-iou``) and that photo belongs to a predicted hummingbird
  visit;
* **visit precision**: predicted hummingbird visits with at least one such
  matched box;
* photo recall / precision (has a hummingbird, box-matched), and box counts.

Usage::

    python scripts/evaluate_visits.py stage --export data/raw/roboflow_v4 \\
        --test-labels data/interim/test_data_labels.csv --out data/processed/eval_v12/images
    hbd detect --input-dir data/processed/eval_v12/images --output-dir data/processed/eval_v12/run
    python scripts/evaluate_visits.py score --run data/processed/eval_v12/run \\
        --labels data/raw/roboflow_v4 --out reports/visit_eval_v12
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; (nan, nan) for n = 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(k: int, n: int) -> dict:
    """k of n with point estimate, Wilson interval and rule-of-three bound."""
    lo, hi = wilson(k, n)
    return {
        "k": k,
        "n": n,
        "value": k / n if n else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
        # Upper bound on the error rate when no error was seen (95 %).
        "rule_of_three_error_bound": (3 / n) if n and k == n else None,
    }


def iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


_IMG_EXTS = {".jpg", ".jpeg", ".png"}
# Roboflow renames X.JPG to X_JPG.rf.<hash>.jpg (and X_JPG.rf.<hash>.txt).
_RF_SUFFIX = re.compile(r"_(jpe?g|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)


def _stem_key(filename: str) -> str:
    """Photo key shared by run tables and label files.

    Drops the image extension and Roboflow's ``_JPG.rf.<hash>`` suffix, and
    joins subfolders with ``__`` as ``export_prelabels.py`` does, so a run on
    the original photos matches the Roboflow export of its draft labels.
    """
    p = Path(str(filename))
    if p.suffix.lower() in _IMG_EXTS:
        p = p.with_suffix("")
    return _RF_SUFFIX.sub("", p.as_posix().replace("/", "__"))


def read_labels_yolo(
    export: Path, sizes: dict[str, tuple[int, int]]
) -> dict[str, list[tuple[str, tuple[float, float, float, float]]]]:
    """Labels per photo stem from a YOLO export; boxes in full-photo pixels."""
    pdd = _load("prepare_detection_data")
    names = pdd.read_names(export)
    out: dict[str, list] = {}
    for lbl in export.glob("*/labels/*.txt"):
        key = _stem_key(lbl.stem)
        if key not in sizes:
            continue
        w, h = sizes[key]
        boxes = []
        for name, cx, cy, bw, bh in pdd.read_boxes(lbl, names):
            cls = "hummingbird" if name == pdd.HB_CLASS_NAME else "other_bird"
            boxes.append(
                (
                    cls,
                    (
                        (cx - bw / 2) * w,
                        (cy - bh / 2) * h,
                        (cx + bw / 2) * w,
                        (cy + bh / 2) * h,
                    ),
                )
            )
        out[key] = boxes
    return out


def read_labels_csv(path: Path) -> dict[str, list]:
    out: dict[str, list] = defaultdict(list)
    with path.open() as fh:
        for row in csv.DictReader(fh):
            key = _stem_key(row["filename"])
            out.setdefault(key, [])
            if row.get("x1") in (None, ""):
                continue
            cls = row["class"].strip()
            if cls not in ("hummingbird", "other_bird"):
                raise ValueError(f"{path}: unknown class {cls!r}")
            out[key].append(
                (cls, tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2")))
            )
    return dict(out)


def read_labels(labels: Path, photos: pd.DataFrame) -> dict[str, list]:
    if labels.is_dir():
        sizes = {
            _stem_key(f): (int(w), int(h))
            for f, w, h in zip(
                photos["filename"], photos["image_width"], photos["image_height"]
            )
            if pd.notna(w) and pd.notna(h)
        }
        return read_labels_yolo(labels, sizes)
    return read_labels_csv(labels)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def decide(birds: pd.DataFrame, t_det: float, t_hb: float) -> pd.DataFrame:
    """Boxes kept at t_det with the class replayed at t_hb."""
    b = birds[birds["detection_confidence"] >= t_det].copy()
    p_hb = (
        b["p_hummingbird"] if "p_hummingbird" in b else b["classification_confidence"]
    )
    p_other = b["p_other_bird"] if "p_other_bird" in b else 1 - p_hb
    p_none = (
        pd.to_numeric(b["p_no_bird"], errors="coerce")
        if "p_no_bird" in b
        else pd.Series(float("nan"), index=b.index)
    )
    cls = pd.Series("other_bird", index=b.index)
    cls[p_none.notna() & (p_none > p_other)] = "no_bird"
    cls[p_hb >= t_hb] = "hummingbird"
    b["class"] = cls
    b["p_hummingbird"] = p_hb
    b["is_hummingbird"] = cls.eq("hummingbird")
    return b


def _photo_table(photos: pd.DataFrame, has_bird, has_hb) -> pd.DataFrame:
    t = photos[["filename", "datetime", "time_source", "light", "camera"]].copy()
    t["has_bird"] = has_bird.values
    t["has_hummingbird"] = has_hb.values
    return t


def score_one(
    photos: pd.DataFrame,
    birds: pd.DataFrame,
    labels: dict[str, list],
    vc,
    t_det: float,
    t_hb: float,
    match_iou: float,
) -> dict:
    """All measures for one threshold pair."""
    from humming_bird_detection.workflow.visits import assign_visits  # noqa: PLC0415

    photos = photos[photos["_key"].isin(labels)].reset_index(drop=True)
    b = decide(birds, t_det, t_hb)
    b = b[b["_key"].isin(set(photos["_key"]))]

    # Box matching per photo: predicted hummingbird boxes vs labelled boxes.
    matched_photo: dict[str, bool] = {}
    box_conf = defaultdict(int)  # (true class, predicted class) -> count
    by_photo = {k: g for k, g in b.groupby("_key")}
    for key in photos["_key"]:
        gt = labels.get(key, [])
        preds = by_photo.get(key)
        used = set()
        hit = False
        for cls, gbox in gt:
            best, best_j = 0.0, None
            if preds is not None:
                for j, r in preds.iterrows():
                    if j in used:
                        continue
                    o = iou(
                        gbox, (r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"])
                    )
                    if o > best:
                        best, best_j = o, j
            if best_j is not None and best >= match_iou:
                used.add(best_j)
                pc = preds.loc[best_j, "class"]
                box_conf[(cls, pc)] += 1
                if cls == "hummingbird" and pc == "hummingbird":
                    hit = True
            else:
                box_conf[(cls, "missed")] += 1
        if preds is not None:
            for j, r in preds.iterrows():
                if j not in used:
                    box_conf[("none", r["class"])] += 1
        matched_photo[key] = hit

    gt_hb = photos["_key"].map(lambda k: any(c == "hummingbird" for c, _ in labels[k]))
    pred_bird_photo = b[b["class"] != "no_bird"].groupby("_key").size()
    pred_hb_photo = b[b["class"] == "hummingbird"].groupby("_key").size()
    has_pred_bird = photos["_key"].map(pred_bird_photo).fillna(0) > 0
    has_pred_hb = photos["_key"].map(pred_hb_photo).fillna(0) > 0
    hit = photos["_key"].map(matched_photo).fillna(False).astype(bool)

    # Visits: labels and predictions, same rule.
    gt_photos, gt_visits = assign_visits(_photo_table(photos, gt_hb, gt_hb), None, vc)
    pr_photos, pr_visits = assign_visits(
        _photo_table(photos, has_pred_bird, has_pred_hb),
        b[b["class"] != "no_bird"].assign(filename=lambda d: d["filename"]),
        vc,
    )
    pr_hb_ids = set(pr_visits.loc[pr_visits["is_hummingbird_visit"], "visit_id"])
    photo_in_pred_hb_visit = pr_photos["visit_id"].isin(pr_hb_ids)
    good = hit & photo_in_pred_hb_visit

    # Only labelled hummingbird photos are birds in the label table, so every
    # label visit is a hummingbird visit, whatever split_by_hummingbird says.
    gt_hb_visits = gt_visits["visit_id"]
    gt_vid = gt_photos["visit_id"]
    rec_k = sum(bool(good[gt_vid == v].any()) for v in gt_hb_visits)
    prec_k = sum(bool(good[pr_photos["visit_id"] == v].any()) for v in pr_hb_ids)

    def _visit_rows(mask_photos: pd.Series) -> dict:
        """Visit recall restricted to visits whose first photo matches a mask."""
        ids = [v for v in gt_hb_visits if bool(mask_photos[gt_vid == v].iloc[0])]
        k = sum(bool(good[gt_vid == v].any()) for v in ids)
        return rate(k, len(ids))

    breakdown = {}
    for col in ("camera", "light"):
        for val in sorted(photos[col].dropna().astype(str).unique()):
            breakdown[f"{col}={val}"] = _visit_rows(photos[col].astype(str) == val)

    return {
        "t_det": t_det,
        "t_hb": t_hb,
        "visit_recall": rate(rec_k, len(gt_hb_visits)),
        "visit_precision": rate(prec_k, len(pr_hb_ids)),
        "photo_recall": rate(int((hit & gt_hb).sum()), int(gt_hb.sum())),
        "photo_precision": rate(
            int((hit & has_pred_hb).sum()), int(has_pred_hb.sum())
        ),
        "boxes": {f"{t}->{p}": n for (t, p), n in sorted(box_conf.items())},
        "visit_recall_by": breakdown,
        "photos": int(len(photos)),
        "labelled_hummingbird_visits": int(len(gt_hb_visits)),
        "predicted_hummingbird_visits": int(len(pr_hb_ids)),
    }


def load_run(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    photos = pd.read_csv(run / "photos.csv")
    det = run / "detections.csv"
    birds = (
        pd.read_csv(det)
        if det.exists() and det.stat().st_size
        else pd.DataFrame(
            columns=[
                "filename",
                "bbox_x1",
                "bbox_y1",
                "bbox_x2",
                "bbox_y2",
                "detection_confidence",
                "classification_confidence",
            ]
        )
    )
    for col in ("time_source", "light", "camera", "datetime"):
        if col not in photos:
            photos[col] = None
    photos["_key"] = photos["filename"].map(_stem_key)
    birds["_key"] = birds["filename"].map(_stem_key)
    return photos, birds


def score(args: argparse.Namespace) -> list[dict]:
    from humming_bird_detection.config import load_config  # noqa: PLC0415
    from humming_bird_detection.workflow.visits import (  # noqa: PLC0415
        VisitConfig,
        visit_config,
    )

    photos, birds = load_run(args.run)
    labels = read_labels(args.labels, photos)
    cfg = load_config(args.config) if args.config else load_config()
    vc = visit_config(cfg) or VisitConfig()
    if args.min_photos is not None:
        vc = VisitConfig(**{**vc.__dict__, "min_photos": args.min_photos})
    results = [
        score_one(photos, birds, labels, vc, td, th, args.match_iou)
        for td in args.det_thresholds
        for th in args.hb_thresholds
    ]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "visit_eval.json").write_text(json.dumps(results, indent=2))
        rows = []
        for r in results:
            rows.append(
                {
                    "t_det": r["t_det"],
                    "t_hb": r["t_hb"],
                    **{
                        f"{m}_{f}": r[m][f]
                        for m in (
                            "visit_recall",
                            "visit_precision",
                            "photo_recall",
                            "photo_precision",
                        )
                        for f in ("k", "n", "value", "ci_low", "ci_high")
                    },
                }
            )
        pd.DataFrame(rows).to_csv(args.out / "visit_eval.csv", index=False)
    return results


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------


def stage(args: argparse.Namespace) -> int:
    pdd = _load("prepare_detection_data")
    frames = pdd.collect_frames(args.export, use_images=True)
    excluded = pdd.test_keys(args.test_labels)
    frames = [f for f in frames if (f.cam, f.num) not in excluded]
    pdd.assign_groups(frames, args.max_blank_gap, args.blank_block)
    pdd.assign_kinds(frames)
    pdd.split_groups(frames, args.val_fraction, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in frames:
        if f.split != args.split:
            continue
        dest = args.out / f.image.name
        if not dest.exists():
            dest.symlink_to(f.image.resolve())
        n += 1
    print(f"{n} {args.split} frames linked into {args.out}")
    return n


def _fmt(r: dict) -> str:
    def f(m):
        x = r[m]
        return f"{x['value']:.4f} ({x['k']}/{x['n']}, {x['ci_low']:.3f}–{x['ci_high']:.3f})"

    return (
        f"t_det={r['t_det']:.2f} t_hb={r['t_hb']:.2f}  "
        f"visit R {f('visit_recall')}  P {f('visit_precision')}  |  "
        f"photo R {f('photo_recall')}  P {f('photo_precision')}"
    )


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stage")
    st.add_argument("--export", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    st.add_argument("--test-labels", type=Path, default=None)
    st.add_argument("--split", default="val", choices=("train", "val"))
    st.add_argument("--val-fraction", type=float, default=0.2)
    st.add_argument("--max-blank-gap", type=int, default=2)
    st.add_argument("--blank-block", type=int, default=20)
    st.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score")
    sc.add_argument("--run", type=Path, required=True)
    sc.add_argument("--labels", type=Path, required=True)
    sc.add_argument("--config", type=Path, default=None)
    sc.add_argument("--out", type=Path, default=None)
    sc.add_argument(
        "--det-thresholds", type=float, nargs="+", default=[0.1, 0.25, 0.4, 0.5]
    )
    sc.add_argument(
        "--hb-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9]
    )
    sc.add_argument("--min-photos", type=int, default=None)
    sc.add_argument("--match-iou", type=float, default=0.3)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.cmd == "stage":
        stage(args)
        return
    for r in score(args):
        print(_fmt(r))


if __name__ == "__main__":
    main()
