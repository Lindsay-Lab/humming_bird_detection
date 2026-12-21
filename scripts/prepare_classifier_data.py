"""Build the three-class classifier dataset from a Roboflow YOLO export (SPECS.md V4).

Classes (ImageFolder sub-directories)::

    hummingbird   labelled hummingbird boxes
    other_bird    labelled boxes of every other class (bananaquit), plus
                  optional extra species folders (--extra other_bird=DIR)
    no_bird       negatives: (a) boxes a bird detector finds at a low
                  threshold that overlap no labelled box ("mined"), and
                  (b) random patches with the size of labelled boxes that
                  overlap no labelled box ("random")

Every crop is made exactly as at inference: the metadata strip is cut off,
then ``humming_bird_detection.data.preprocessing.crop_and_resize`` pads the
box by ``pad_fraction``, letterboxes it to a square and resizes it to 224 px.

Frames are split by motion event with the grouping of
``prepare_detection_data.py`` (same parameters and seed give the same split
as the detector data), so no event spans two splits.  Frames named in the
held-out test labels are excluded.

A negative may overlap a labelled box by at most ``--max-overlap``, measured
as intersection over the smaller of the two areas, so neither a patch that
contains a whole small bird nor a sliver inside a big bird passes.  Mined
boxes with confidence >= ``--mine-review-conf`` on frames without a matching
label are probably unlabelled birds: they are not used, and are listed in
``review_candidates.csv`` for a person to check.

Output (``--out``)::

    {train,val}/{hummingbird,other_bird,no_bird}/*.jpg
    manifest.csv            one row per crop: split, class, source, frame, box
    review_candidates.csv   confident detections without a label
    summary.json            counts per split, class and source; parameters

Usage::

    python scripts/prepare_classifier_data.py \\
        --export data/raw/roboflow_v4 \\
        --test-labels data/interim/test_data_labels.csv \\
        --detector models/YOLO/hbd_bird_detector_v1_yolo11m_s0.pt \\
        --out data/processed/classifier_v2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLASSES = ("hummingbird", "other_bird", "no_bird")
_HERE = Path(__file__).resolve().parent


def _load_pdd():
    """Import prepare_detection_data.py from this directory (scripts/ is no package)."""
    name = "prepare_detection_data"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pdd = _load_pdd()


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def overlap_min(a, b) -> float:
    """Intersection over the smaller area of boxes a, b = (x1, y1, x2, y2)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area if area > 0 else 0.0


def label_boxes_px(
    boxes, img_w: int, img_h: int, strip_px: int, min_box_px: int
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Labelled YOLO boxes as pixel boxes in the strip-cropped frame.

    Boxes are clipped to the frame above the strip; a box with a side below
    *min_box_px* or with less than half its height left is dropped.
    """
    crop_h = img_h - strip_px
    out = []
    for name, cx, cy, w, h in boxes:
        x1, x2 = (cx - w / 2) * img_w, (cx + w / 2) * img_w
        y1, y2 = (cy - h / 2) * img_h, (cy + h / 2) * img_h
        x1, x2 = max(0.0, x1), min(float(img_w), x2)
        cy1, cy2 = max(0.0, y1), min(float(crop_h), y2)
        if min(x2 - x1, y2 - y1) < min_box_px:
            continue
        if cy2 - cy1 < 0.5 * (y2 - y1):
            continue
        out.append((name, (int(x1), int(cy1), int(round(x2)), int(round(cy2)))))
    return out


def is_negative(box, labelled, max_overlap: float) -> bool:
    """True if *box* overlaps every labelled box by at most *max_overlap*."""
    return all(overlap_min(box, b) <= max_overlap for b in labelled)


def random_negatives(
    rng: random.Random,
    labelled: list[tuple[int, int, int, int]],
    sizes: list[tuple[int, int]],
    img_w: int,
    img_h: int,
    n: int,
    max_overlap: float,
    tries: int = 50,
) -> list[tuple[int, int, int, int]]:
    """Up to *n* random boxes, sizes drawn from *sizes*, that are negatives."""
    out: list[tuple[int, int, int, int]] = []
    for _ in range(n * tries):
        if len(out) == n:
            break
        w, h = rng.choice(sizes)
        w, h = min(w, img_w - 1), min(h, img_h - 1)
        if w < 2 or h < 2:
            continue
        x, y = rng.randrange(0, img_w - w), rng.randrange(0, img_h - h)
        box = (x, y, x + w, y + h)
        if is_negative(box, labelled, max_overlap) and is_negative(box, out, 0.5):
            out.append(box)
    return out


def partial_boxes(
    rng: random.Random,
    box: tuple[int, int, int, int],
    n: int,
    area: tuple[float, float] = (0.3, 0.7),
) -> list[tuple[int, int, int, int]]:
    """*n* random sub-boxes of *box*, each covering a fraction *area* of it.

    Meant for partial views (a wing at the frame edge, a bird half behind
    the feeder), which must stay hummingbird or other_bird, not no_bird: the
    CPU pilot gave two wing-only hummingbird crops P(no_bird) = 0.99.  A
    second pilot with one partial view per crop did not change that (both
    stayed at P(hummingbird) < 0.01), so the option is off by default.
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    out = []
    for _ in range(n):
        a = rng.uniform(*area)
        r = rng.uniform(0.5, 2.0)  # aspect change relative to the box
        sw = min(w, max(2, int(w * (a * r) ** 0.5)))
        sh = min(h, max(2, int(h * (a / r) ** 0.5)))
        sx = x1 + rng.randint(0, w - sw)
        sy = y1 + rng.randint(0, h - sh)
        out.append((sx, sy, sx + sw, sy + sh))
    return out


def class_of(label_name: str) -> str:
    return "hummingbird" if label_name == pdd.HB_CLASS_NAME else "other_bird"


# ---------------------------------------------------------------------------
# Detector mining
# ---------------------------------------------------------------------------


def tile_windows(
    w: int, h: int, cols: int, rows: int, overlap: float = 0.2
) -> list[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) of a cols × rows grid of tiles with *overlap* that covers w × h."""
    tw = min(w, math.ceil(w / (cols - (cols - 1) * overlap)))
    th = min(h, math.ceil(h / (rows - (rows - 1) * overlap)))
    xs = [round(i * (w - tw) / (cols - 1)) if cols > 1 else 0 for i in range(cols)]
    ys = [round(j * (h - th) / (rows - 1)) if rows > 1 else 0 for j in range(rows)]
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


class Miner:
    """Runs one or more YOLO weight files and returns the union of their boxes.

    With *tiles* = (cols, rows) every model also runs on each tile of that
    grid.  Detectors find few false positives on their own training frames
    at full-frame scale; on tiles (objects look larger) they find many more,
    as the F10 evaluation showed (14–60 per blank photo set), and these are
    the structured false positives (feeder parts, shadows, edges) the
    classifier must learn to reject.
    """

    def __init__(
        self,
        weights: list[Path],
        conf: float,
        imgsz: int,
        device: str,
        tiles: tuple[int, int] | None = None,
    ):
        from ultralytics import YOLO  # noqa: PLC0415

        self.models = [YOLO(str(w)) for w in weights]
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.tiles = tuple(tiles) if tiles else None

    def _run(self, m, image, dx: int = 0, dy: int = 0):
        r = m(
            image, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        if r.boxes is None:
            return []
        return [
            ((int(x1) + dx, int(y1) + dy, int(x2) + dx, int(y2) + dy), float(c))
            for x1, y1, x2, y2, c, _ in r.boxes.data.tolist()
        ]

    def __call__(self, image) -> list[tuple[tuple[int, int, int, int], float]]:
        out = []
        h, w = image.shape[:2]
        windows = tile_windows(w, h, *self.tiles) if self.tiles else []
        for m in self.models:
            out += self._run(m, image)
            for x1, y1, x2, y2 in windows:
                out += self._run(m, image[y1:y2, x1:x2], x1, y1)
        return out


def dedupe(boxes, iou_max: float = 0.5):
    """Keep the most confident of mutually overlapping mined boxes."""
    kept = []
    for b, c in sorted(boxes, key=lambda x: -x[1]):
        if all(overlap_min(b, k) <= iou_max for k, _ in kept):
            kept.append((b, c))
    return kept


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _split_of_name(name: str, val_fraction: float, seed: int) -> str:
    h = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return "val" if h[0] / 256 < val_fraction else "train"


def build(args: argparse.Namespace, miner=None) -> dict:
    import cv2  # noqa: PLC0415

    from humming_bird_detection.data.preprocessing import (  # noqa: PLC0415
        crop_and_resize,
    )

    frames = pdd.collect_frames(args.export, use_images=True)
    excluded = pdd.test_keys(args.test_labels)
    n_all = len(frames)
    frames = [f for f in frames if (f.cam, f.num) not in excluded]
    pdd.assign_groups(frames, args.max_blank_gap, args.blank_block)
    pdd.assign_kinds(frames)
    pdd.split_groups(frames, args.val_fraction, args.seed)
    frames.sort(key=lambda f: f.name)

    out: Path = args.out
    for s in ("train", "val"):
        for c in CLASSES:
            (out / s / c).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    manifest: list[dict] = []
    review: list[dict] = []
    size_pool: list[tuple[int, int]] = []

    def _save(crop, split, cls, stem, source, frame, box, conf=None):
        path = out / split / cls / f"{stem}.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        manifest.append(
            {
                "file": str(path.relative_to(out)),
                "split": split,
                "class": cls,
                "source": source,
                "frame": frame.name if frame else "",
                "group": frame.group if frame else "",
                "camera": frame.cam if frame else "",
                "wsct": frame.num if frame else "",
                "x1": box[0] if box else "",
                "y1": box[1] if box else "",
                "x2": box[2] if box else "",
                "y2": box[3] if box else "",
                "det_conf": "" if conf is None else round(conf, 4),
            }
        )

    def _read(f):
        return f, cv2.imread(str(f.image))

    def _prefetch(pool, items, depth):
        """pool.map with at most *depth* decoded frames in memory (~130 MB each)."""
        from collections import deque  # noqa: PLC0415

        queue: deque = deque()
        it = iter(items)
        for f in it:
            queue.append(pool.submit(_read, f))
            if len(queue) >= depth:
                break
        while queue:
            yield queue.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                queue.append(pool.submit(_read, nxt))

    with ThreadPoolExecutor(args.workers) as pool:
        for i, (f, img) in enumerate(_prefetch(pool, frames, args.workers * 2), 1):
            if img is None:
                print(f"  WARNING: cannot read {f.image}", flush=True)
                continue
            h, w = img.shape[:2]
            strip = round(pdd.STRIP_PX * h / pdd.FULL_HEIGHT)
            inf = img[: h - strip]
            ih, iw = inf.shape[:2]
            labelled = label_boxes_px(
                f.boxes, w, h, strip, round(args.min_box_px * h / pdd.FULL_HEIGHT)
            )
            lab_boxes = [b for _, b in labelled]
            for j, (name, box) in enumerate(labelled):
                size_pool.append((box[2] - box[0], box[3] - box[1]))
                crop = crop_and_resize(inf, box, args.pad_fraction, args.size)
                _save(
                    crop, f.split, class_of(name), f"{f.name}_lab{j}", "label", f, box
                )
                for q, sub in enumerate(partial_boxes(rng, box, args.partial_per_box)):
                    crop = crop_and_resize(inf, sub, args.pad_fraction, args.size)
                    _save(
                        crop,
                        f.split,
                        class_of(name),
                        f"{f.name}_lab{j}_part{q}",
                        "partial",
                        f,
                        sub,
                    )

            n_neg = 0
            if miner is not None:
                for k, (box, conf) in enumerate(dedupe(miner(inf))):
                    if not is_negative(box, lab_boxes, args.max_overlap):
                        continue
                    if conf >= args.mine_review_conf:
                        review.append(
                            {
                                "frame": f.name,
                                "image": str(f.image),
                                "x1": box[0],
                                "y1": box[1],
                                "x2": box[2],
                                "y2": box[3],
                                "det_conf": round(conf, 4),
                            }
                        )
                        continue
                    if n_neg >= args.mined_per_frame:
                        break
                    crop = crop_and_resize(inf, box, args.pad_fraction, args.size)
                    _save(
                        crop,
                        f.split,
                        "no_bird",
                        f"{f.name}_mine{k}",
                        "mined",
                        f,
                        box,
                        conf,
                    )
                    n_neg += 1

            n_rand = args.random_per_blank if not f.boxes else args.random_per_bird
            pool_sizes = size_pool or [(iw // 8, ih // 8)]
            for k, box in enumerate(
                random_negatives(
                    rng, lab_boxes, pool_sizes, iw, ih, n_rand, args.max_overlap
                )
            ):
                crop = crop_and_resize(inf, box, args.pad_fraction, args.size)
                _save(crop, f.split, "no_bird", f"{f.name}_rand{k}", "random", f, box)
            if i % 250 == 0:
                print(f"  {i}/{len(frames)} frames", flush=True)

    # Extra labelled images (e.g. other species): whole image is the box.
    for e, spec in enumerate(args.extra or []):
        cls, _, folder = spec.partition("=")
        if cls not in CLASSES:
            raise SystemExit(f"--extra class must be one of {CLASSES}, got {cls!r}")
        for p in sorted(Path(folder).rglob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            box = (0, 0, img.shape[1], img.shape[0])
            crop = crop_and_resize(img, box, 0.0, args.size)
            split = _split_of_name(p.name, args.val_fraction, args.seed)
            # Folder index and sub-path keep same-named images apart.
            rel = p.relative_to(folder).with_suffix("").as_posix().replace("/", "__")
            _save(crop, split, cls, f"extra{e}_{rel}", "extra", None, None)

    # Cap no_bird per split relative to the bird crops; mined before random.
    for split in ("train", "val"):
        birds = sum(m["split"] == split and m["class"] != "no_bird" for m in manifest)
        cap = int(args.max_no_bird_ratio * birds)
        neg = [m for m in manifest if m["split"] == split and m["class"] == "no_bird"]
        if len(neg) <= cap:
            continue
        mined = [m for m in neg if m["source"] == "mined"]
        rand = [m for m in neg if m["source"] != "mined"]
        r = random.Random(args.seed + 7)
        keep = r.sample(mined, min(len(mined), cap))
        keep += r.sample(rand, min(len(rand), cap - len(keep)))
        keep_files = {m["file"] for m in keep}
        for m in neg:
            if m["file"] not in keep_files:
                (out / m["file"]).unlink(missing_ok=True)
        manifest = [
            m
            for m in manifest
            if m["class"] != "no_bird"
            or m["split"] != split
            or m["file"] in keep_files
        ]

    fields = list(manifest[0]) if manifest else ["file"]
    with (out / "manifest.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(manifest)
    with (out / "review_candidates.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(
            fh, fieldnames=["frame", "image", "x1", "y1", "x2", "y2", "det_conf"]
        )
        wr.writeheader()
        wr.writerows(review)

    counts = Counter((m["split"], m["class"], m["source"]) for m in manifest)
    summary = {
        "export": str(args.export),
        "frames_in_export": n_all,
        "excluded_test_name_matches": n_all - len(frames),
        "frames_used": len(frames),
        "groups": len({f.group for f in frames}),
        "counts": {
            s: {
                c: {
                    src: counts[(s, c, src)]
                    for src in ("label", "partial", "mined", "random", "extra")
                    if counts[(s, c, src)]
                }
                for c in CLASSES
            }
            for s in ("train", "val")
        },
        "review_candidates": len(review),
        "groups_in_both_splits": len(
            {m["group"] for m in manifest if m["split"] == "train" and m["group"]}
            & {m["group"] for m in manifest if m["split"] == "val" and m["group"]}
        ),
        "manifest_sha256": hashlib.sha256(
            (out / "manifest.csv").read_bytes()
        ).hexdigest(),
        "params": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-labels", type=Path, default=None)
    ap.add_argument(
        "--detector",
        type=Path,
        nargs="*",
        default=[],
        help="YOLO weights for mining no_bird boxes (none: random patches only)",
    )
    ap.add_argument("--mine-conf", type=float, default=0.05)
    ap.add_argument(
        "--mine-tiles",
        type=int,
        nargs=2,
        default=[3, 2],
        metavar=("COLS", "ROWS"),
        help="also mine on this tile grid (0 0: full frame only)",
    )
    ap.add_argument("--mine-review-conf", type=float, default=0.5)
    ap.add_argument("--mined-per-frame", type=int, default=5)
    ap.add_argument(
        "--partial-per-box",
        type=int,
        default=0,
        help="partial views (30-70 %% of the box) per labelled box, same class "
        "(off by default: no effect in the CPU pilot)",
    )
    ap.add_argument("--random-per-blank", type=int, default=2)
    ap.add_argument("--random-per-bird", type=int, default=1)
    ap.add_argument("--max-overlap", type=float, default=0.1)
    ap.add_argument("--max-no-bird-ratio", type=float, default=1.5)
    ap.add_argument(
        "--extra",
        action="append",
        help="CLASS=DIR of extra images, e.g. other_bird=data/raw/grackles",
    )
    ap.add_argument("--pad-fraction", type=float, default=0.10)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--min-box-px", type=int, default=16)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--max-blank-gap", type=int, default=2)
    ap.add_argument("--blank-block", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    miner = (
        Miner(
            args.detector,
            args.mine_conf,
            args.imgsz,
            args.device,
            tiles=tuple(args.mine_tiles) if min(args.mine_tiles) > 0 else None,
        )
        if args.detector
        else None
    )
    summary = build(args, miner)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "frames_used",
                    "counts",
                    "review_candidates",
                    "groups_in_both_splits",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
