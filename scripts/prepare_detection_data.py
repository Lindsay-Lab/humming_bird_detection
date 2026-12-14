"""Build the 1-class bird-detection dataset from a Roboflow YOLO export (SPECS.md F6).

Input: a Roboflow YOLOv11 export (``train/ valid/ test/`` with ``images/`` and
``labels/``), e.g. ``label-birdfeeder-camera-observations`` version 4.

Steps:

1. Pool all Roboflow splits; their assignment is ignored.
2. Exclude every frame whose camera + WSCT name appears in the held-out test
   labels (``data/interim/test_data_labels.csv``).
3. Group frames into motion events.  WSCT numbers are dense (every frame is
   kept), so a number gap marks nothing.  A group is a run of bird frames with
   at most ``--max-blank-gap`` blank frames between them; the blank stretches
   between runs are cut into blocks of ``--blank-block`` frames.  The group key
   is (camera, number), so photos sharing a number (camera 09 holds two card
   rounds) always share a group.
4. Split groups into train/val with a fixed seed, separately for groups with a
   hummingbird, groups with other birds only, and blank groups, so each split
   keeps the class mix.  No group spans two splits.
5. Subsample blank frames per split to ``--blank-fraction`` of the split.
6. Map every class to ``bird`` (id 0), crop the bottom metadata strip, clip
   boxes to the cropped frame, drop boxes with a side under ``--min-box-px``
   (full-resolution pixels) or with less than half their height left after the
   crop, downscale to ``--long-side`` px, and write images and labels.

Output (``--out``)::

    images/{train,val}/*.jpg     labels/{train,val}/*.txt
    dataset.yaml                 names: {0: bird}
    manifest.csv                 image → split, group, kind, boxes kept
    dropped_boxes.csv            every removed box and why
    summary.json                 counts per split and the parameters used

``--no-images`` computes groups, split and labels without reading pixels (for a
labels-only copy made by ``fetch_roboflow_labels.py``); image size is then
taken from ``--assume-size``.

Usage::

    python scripts/prepare_detection_data.py \\
        --export data/raw/roboflow_v4 \\
        --test-labels data/interim/test_data_labels.csv \\
        --out data/processed/detection_v4
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SPLITS_IN = ("train", "valid", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
FULL_HEIGHT = 4896  # camera frame height at full resolution
STRIP_PX = 272  # metadata strip height at full resolution
HB_CLASS_NAME = "hummingbird"
_KEY = re.compile(r"^(?P<cam>\d+)_WSCT(?P<num>\d+)", re.IGNORECASE)
_LOOSE_KEY = re.compile(r"WSCT(?P<num>\d+)", re.IGNORECASE)


@dataclass
class Frame:
    image: Path | None  # None in --no-images mode
    label: Path
    name: str  # full Roboflow stem; the identity of the image
    cam: str
    num: int
    boxes: list[tuple[str, float, float, float, float]] = field(default_factory=list)
    group: str = ""
    kind: str = ""  # hummingbird | bird | blank
    split: str = ""
    extra: bool = False  # from an --extra-export (new cameras, hard negatives)

    @property
    def has_bird(self) -> bool:
        return bool(self.boxes)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_names(export: Path) -> list[str]:
    import yaml  # noqa: PLC0415

    names = yaml.safe_load((export / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return list(names)


def read_boxes(
    path: Path, names: list[str]
) -> list[tuple[str, float, float, float, float]]:
    """YOLO rows as (class name, cx, cy, w, h); polygons become their bounding box."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, coords = int(parts[0]), list(map(float, parts[1:]))
        if len(coords) == 4:
            cx, cy, w, h = coords
        else:
            xs, ys = coords[0::2], coords[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        out.append((names[cls] if cls < len(names) else f"class_{cls}", cx, cy, w, h))
    return out


def collect_frames(
    export: Path, use_images: bool, default_cam: str | None = None
) -> list[Frame]:
    """Frames of a YOLO export.

    Names must start with ``<camera>_WSCT<number>``.  With *default_cam*
    (extra exports), a name with only ``WSCT<number>`` is accepted and gets
    that camera key, so its frames still group into motion events.
    """
    names = read_names(export)
    frames = []
    for split in SPLITS_IN:
        lbl_dir = export / split / "labels"
        img_dir = export / split / "images"
        if use_images:
            if not img_dir.is_dir():
                continue
            items = [
                (p, lbl_dir / f"{p.stem}.txt")
                for p in sorted(img_dir.iterdir())
                if p.suffix.lower() in IMG_EXTS
            ]
        else:
            if not lbl_dir.is_dir():
                continue
            items = [(None, p) for p in sorted(lbl_dir.glob("*.txt"))]
        for img, lbl in items:
            m = _KEY.match(lbl.stem)
            if m is not None:
                cam, num = m["cam"], int(m["num"])
            else:
                loose = _LOOSE_KEY.search(lbl.stem) if default_cam else None
                if loose is None:
                    raise ValueError(f"No camera/WSCT number in '{lbl.stem}'")
                # Folder prefixes (export_prelabels joins them with "__") keep
                # different cards apart.
                prefix = lbl.stem[: loose.start()].rstrip("_")
                cam = f"{default_cam}:{prefix}" if prefix else default_cam
                num = int(loose["num"])
            frames.append(Frame(img, lbl, lbl.stem, cam, num, read_boxes(lbl, names)))
    return frames


def exclude_stems(path: Path | None) -> set[str]:
    """Photo stems listed in a CSV (column 'photo' or 'filename'), e.g. a V8 test manifest."""
    if path is None:
        return set()
    out = set()
    with path.open() as fh:
        for row in csv.DictReader(fh):
            name = row.get("photo") or row.get("filename") or ""
            stem = Path(name).as_posix().replace("/", "__").rsplit(".", 1)[0]
            out.add(stem)
            out.add(Path(name).stem)
    return out


def test_keys(test_labels: Path | None) -> set[tuple[str, int]]:
    if test_labels is None:
        return set()
    with test_labels.open() as fh:
        keys = set()
        for row in csv.DictReader(fh):
            m = _KEY.match(row["filename"])
            if m:
                keys.add((m["cam"], int(m["num"])))
    return keys


# ---------------------------------------------------------------------------
# Grouping and splitting
# ---------------------------------------------------------------------------


def assign_groups(frames: list[Frame], max_blank_gap: int, blank_block: int) -> None:
    """Set Frame.group: bird runs tolerate max_blank_gap blanks; blanks go in blocks."""
    by_cam: defaultdict[str, defaultdict[int, list[Frame]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for f in frames:
        by_cam[f.cam][f.num].append(f)
    for cam, by_num in by_cam.items():
        nums = sorted(by_num)
        bird = {n for n in nums if any(f.has_bird for f in by_num[n])}
        # Bird runs: consecutive bird numbers at most max_blank_gap + 1 apart.
        run_of: dict[int, int] = {}
        run, last = -1, None
        for n in sorted(bird):
            if last is None or n - last > max_blank_gap + 1:
                run += 1
            run_of[n] = run
            last = n
        # Numbers lying between two numbers of one run belong to that run; every
        # other blank stretch gets its own index and is cut into blocks.
        bird_sorted = sorted(bird)
        stretch, blank_pos, prev_bird, in_blank = -1, 0, None, False
        for n in nums:
            if n in run_of:
                g = f"{cam}_r{run_of[n]:04d}"
                prev_bird, in_blank = n, False
            else:
                i = bisect.bisect_right(bird_sorted, n)
                nxt = bird_sorted[i] if i < len(bird_sorted) else None
                if (
                    prev_bird is not None
                    and nxt is not None
                    and run_of[prev_bird] == run_of[nxt]
                ):
                    g = f"{cam}_r{run_of[nxt]:04d}"
                else:
                    if not in_blank:
                        stretch, blank_pos, in_blank = stretch + 1, 0, True
                    g = f"{cam}_b{stretch:04d}_{blank_pos // blank_block:03d}"
                    blank_pos += 1
            for f in by_num[n]:
                f.group = g


def assign_kinds(frames: list[Frame]) -> None:
    """Group kind = hummingbird if any frame holds one, else bird if any box, else blank."""
    kinds: dict[str, str] = {}
    for f in frames:
        k = (
            "hummingbird"
            if any(b[0] == HB_CLASS_NAME for b in f.boxes)
            else "bird" if f.boxes else "blank"
        )
        cur = kinds.get(f.group, "blank")
        order = {"blank": 0, "bird": 1, "hummingbird": 2}
        kinds[f.group] = k if order[k] > order[cur] else cur
    for f in frames:
        f.kind = kinds[f.group]


def split_groups(frames: list[Frame], val_fraction: float, seed: int) -> None:
    """Assign whole groups to val until each kind reaches val_fraction of its frames."""
    rng = random.Random(seed)
    groups: defaultdict[str, defaultdict[str, list[Frame]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for f in frames:
        groups[f.kind][f.group].append(f)
    for kind in sorted(groups):
        ids = sorted(groups[kind])
        rng.shuffle(ids)
        total = sum(len(groups[kind][g]) for g in ids)
        target, n_val = val_fraction * total, 0
        for g in ids:
            size = len(groups[kind][g])
            # A group goes to val only if it does not overshoot the target, so
            # one long event cannot inflate val; the first group always may.
            split = "val" if n_val + size <= target or n_val == 0 else "train"
            if split == "val":
                n_val += size
            for f in groups[kind][g]:
                f.split = split


def subsample_blanks(
    frames: list[Frame], blank_fraction: float, seed: int, keep_extra: bool = False
) -> list[Frame]:
    """Keep blank frames so they make up blank_fraction of each split.

    With *keep_extra*, blank frames of extra exports (hard negatives: frames
    where the released detectors fired on no bird) are all kept, on top.
    """
    rng = random.Random(seed + 1)
    kept = []
    for split in ("train", "val"):
        birds = [f for f in frames if f.split == split and f.has_bird]
        if keep_extra:
            kept += [
                f for f in frames if f.split == split and not f.has_bird and f.extra
            ]
        blanks = sorted(
            (
                f
                for f in frames
                if f.split == split and not f.has_bird and not (keep_extra and f.extra)
            ),
            key=lambda f: f.name,
        )
        n_keep = min(
            len(blanks), round(blank_fraction / (1 - blank_fraction) * len(birds))
        )
        kept += birds + rng.sample(blanks, n_keep)
    return kept


# ---------------------------------------------------------------------------
# Box geometry and image writing
# ---------------------------------------------------------------------------


def convert_boxes(boxes, img_w: int, img_h: int, min_box_px: int):
    """Return (kept YOLO rows for the strip-cropped frame, dropped [(box, reason)])."""
    scale = img_h / FULL_HEIGHT  # 1.0 for full-resolution frames
    strip = round(STRIP_PX * scale)
    crop_h = img_h - strip
    kept, dropped = [], []
    for b in boxes:
        _, cx, cy, w, h = b
        x1, x2 = (cx - w / 2) * img_w, (cx + w / 2) * img_w
        y1, y2 = (cy - h / 2) * img_h, (cy + h / 2) * img_h
        x1, x2 = max(0.0, x1), min(float(img_w), x2)
        cy1, cy2 = max(0.0, y1), min(float(crop_h), y2)
        if min(x2 - x1, y2 - y1) < min_box_px * scale:
            dropped.append((b, f"side < {min_box_px} px"))
            continue
        if cy2 - cy1 < 0.5 * (y2 - y1):
            dropped.append((b, "mostly inside metadata strip"))
            continue
        kept.append(
            (
                0,
                (x1 + x2) / 2 / img_w,
                (cy1 + cy2) / 2 / crop_h,
                (x2 - x1) / img_w,
                (cy2 - cy1) / crop_h,
            )
        )
    return kept, dropped


def _format(rows) -> str:
    return "".join(
        f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows
    )


def _write_image(args: tuple[str, str, int, int]) -> tuple[int, int]:
    """Crop the strip and downscale; return the source (width, height)."""
    import cv2  # noqa: PLC0415

    src, dest, long_side, quality = args
    im = cv2.imread(src)
    if im is None:
        raise ValueError(f"Cannot read image {src}")
    h, w = im.shape[:2]
    im = im[: h - round(STRIP_PX * h / FULL_HEIGHT)]
    ch, cw = im.shape[:2]
    s = min(1.0, long_side / max(ch, cw))
    if s < 1.0:
        im = cv2.resize(
            im, (round(cw * s), round(ch * s)), interpolation=cv2.INTER_AREA
        )
    cv2.imwrite(dest, im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return w, h


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as im:
        return im.size


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build(args: argparse.Namespace) -> dict:
    use_images = not args.no_images
    frames = collect_frames(args.export, use_images)
    excluded_keys = test_keys(args.test_labels)
    for i, extra in enumerate(args.extra_export or []):
        for f in collect_frames(extra, use_images, default_cam=f"x{i}"):
            f.extra = True
            frames.append(f)
    stems = exclude_stems(args.exclude_stems)
    n_all = len(frames)
    frames = [
        f
        for f in frames
        if (f.extra or (f.cam, f.num) not in excluded_keys)
        and f.name.split("_JPG.rf.")[0] not in stems
        and f.name not in stems
    ]
    n_excluded = n_all - len(frames)

    assign_groups(frames, args.max_blank_gap, args.blank_block)
    assign_kinds(frames)
    split_groups(frames, args.val_fraction, args.seed)
    kept = subsample_blanks(
        frames, args.blank_fraction, args.seed, keep_extra=args.keep_extra_blanks
    )

    out: Path = args.out
    for split in ("train", "val"):
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        if use_images:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)

    if use_images:
        jobs = [
            (
                str(f.image),
                str(out / "images" / f.split / f"{f.name}.jpg"),
                args.long_side,
                args.jpeg_quality,
            )
            for f in kept
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            sizes = []
            for i, size in enumerate(pool.map(_write_image, jobs, chunksize=4), 1):
                sizes.append(size)
                if i % 500 == 0:
                    print(f"  {i}/{len(jobs)} images written", flush=True)
    else:
        sizes = [tuple(args.assume_size)] * len(kept)

    manifest, dropped_rows = [], []
    for f, (w, h) in zip(kept, sizes):
        rows, dropped = convert_boxes(f.boxes, w, h, args.min_box_px)
        (out / "labels" / f.split / f"{f.name}.txt").write_text(_format(rows))
        manifest.append(
            {
                "name": f.name,
                "split": f.split,
                "group": f.group,
                "kind": f.kind,
                "camera": f.cam,
                "wsct": f.num,
                "boxes_in": len(f.boxes),
                "boxes_kept": len(rows),
                "extra": f.extra,
            }
        )
        for b, reason in dropped:
            dropped_rows.append(
                {
                    "name": f.name,
                    "class": b[0],
                    "cx": b[1],
                    "cy": b[2],
                    "w": b[3],
                    "h": b[4],
                    "reason": reason,
                }
            )

    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    with (out / "dropped_boxes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["name", "class", "cx", "cy", "w", "h", "reason"]
        )
        w.writeheader()
        w.writerows(dropped_rows)
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: bird\n"
    )

    manifest_sha = hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest()
    per_split = {
        s: {
            "images": sum(m["split"] == s for m in manifest),
            "with_bird": sum(
                m["split"] == s and m["boxes_kept"] > 0 for m in manifest
            ),
            "with_hummingbird_group": sum(
                m["split"] == s and m["kind"] == "hummingbird" for m in manifest
            ),
            "blank": sum(m["split"] == s and m["boxes_in"] == 0 for m in manifest),
            "boxes": sum(m["boxes_kept"] for m in manifest if m["split"] == s),
            "groups": len({m["group"] for m in manifest if m["split"] == s}),
        }
        for s in ("train", "val")
    }
    summary = {
        "export": str(args.export),
        "frames_in_export": n_all,
        "excluded_test_name_matches": n_excluded,
        "groups": len({f.group for f in frames}),
        "group_kinds": dict(
            Counter(f.kind for f in {f.group: f for f in frames}.values())
        ),
        "kept_frames": len(kept),
        "per_split": per_split,
        "dropped_boxes": dict(Counter(r["reason"] for r in dropped_rows)),
        "manifest_sha256": manifest_sha,
        "params": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--export", type=Path, required=True, help="Roboflow YOLO export root"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--test-labels",
        type=Path,
        default=None,
        help="CSV with a 'filename' column of held-out test frames to exclude",
    )
    ap.add_argument(
        "--extra-export",
        type=Path,
        action="append",
        help="additional labelled YOLO export (new cameras, hard negatives); repeatable",
    )
    ap.add_argument(
        "--exclude-stems",
        type=Path,
        default=None,
        help="CSV of photos to keep out of every split (e.g. the V8 test manifest)",
    )
    ap.add_argument(
        "--keep-extra-blanks",
        action="store_true",
        help="keep every blank frame of the extra exports (hard negatives)",
    )
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--blank-fraction", type=float, default=0.275)
    ap.add_argument("--max-blank-gap", type=int, default=2)
    ap.add_argument("--blank-block", type=int, default=20)
    ap.add_argument("--min-box-px", type=int, default=16)
    ap.add_argument("--long-side", type=int, default=1920)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--no-images",
        action="store_true",
        help="labels-only copy: compute split and labels without pixels",
    )
    ap.add_argument(
        "--assume-size",
        type=int,
        nargs=2,
        default=[8704, 4896],
        metavar=("W", "H"),
        help="source frame size in --no-images mode",
    )
    args = ap.parse_args(argv)
    if not 0 <= args.blank_fraction < 1:
        ap.error("--blank-fraction must be in [0, 1)")
    return args


def main(argv: list[str] | None = None) -> None:
    summary = build(parse_args(argv))
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "frames_in_export",
                    "excluded_test_name_matches",
                    "groups",
                    "kept_frames",
                    "per_split",
                    "dropped_boxes",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
