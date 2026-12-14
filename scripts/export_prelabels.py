"""Export pipeline detections as draft labels for Roboflow (SPECS.md V8).

Reads a run directory (``photos.csv``, ``detections.csv``) and the photos it
was run on, and writes a YOLO dataset that Roboflow imports with its boxes:

    <out>/images/*.jpg      the photos (symlinks; --copy for real files)
    <out>/labels/*.txt      one row per box: class cx cy w h (normalised)
    <out>/data.yaml         names: [hummingbird, other_bird]
    <out>/manifest.csv      photo -> selection reason, boxes, leakage check

Boxes the classifier called ``no_bird`` are left out: the person labelling
adds every bird the pipeline missed and deletes boxes that are not birds.

Selection (``--select``): ``all`` photos, ``birds`` (at least one bird box),
or ``hummingbird`` (at least one hummingbird box); plus ``--blank-sample N``
random photos without a bird box, so that missed birds can be found too.

Leakage check (``--exclude-like DIR``, repeatable): a photo whose perceptual
hash (64-bit difference hash of the frame without its metadata strip) lies
within ``--max-hash-distance`` bits of any image under DIR is excluded and
listed, so that no training frame enters a test set.  Point it at the
Roboflow export the models were trained on.

Usage::

    python scripts/export_prelabels.py --run output/amarylis_run \\
        --images data/raw/01_Amarylis_15Feb2024 --out data/interim/prelabels_15feb \\
        --select birds --blank-sample 100 --exclude-like data/raw/roboflow_v4
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("hummingbird", "other_bird")
STRIP_FRACTION = 272 / 4896  # metadata strip height / frame height
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def dhash(path: Path, size: int = 8) -> int:
    """64-bit difference hash of the image without its bottom metadata strip."""
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as im:
        im.draft("L", (size * 64, size * 64))
        g = im.convert("L")
        w, h = g.size
        g = g.crop((0, 0, w, h - round(h * STRIP_FRACTION)))
        g = g.resize((size + 1, size), Image.Resampling.BILINEAR)
        px = np.asarray(g, dtype=np.int16).ravel().tolist()
    bits = 0
    for r in range(size):
        row = px[r * (size + 1) : (r + 1) * (size + 1)]
        for c in range(size):
            bits = (bits << 1) | (row[c] > row[c + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def hashes_under(root: Path) -> dict[int, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMG_EXTS and p.is_file():
            try:
                out[dhash(p)] = str(p)
            except Exception:  # unreadable file: not a match candidate
                continue
    return out


def nearest(h: int, ref: dict[int, str]) -> tuple[int, str | None]:
    best, src = 65, None
    for k, v in ref.items():
        d = hamming(h, k)
        if d < best:
            best, src = d, v
            if d == 0:
                break
    return best, src


def yolo_rows(boxes: pd.DataFrame, w: int, h: int) -> list[str]:
    rows = []
    for _, b in boxes.iterrows():
        cls = (
            b["class"]
            if "class" in b and pd.notna(b.get("class"))
            else ("hummingbird" if bool(b["is_hummingbird"]) else "other_bird")
        )
        if cls not in CLASSES:
            continue
        x1, y1, x2, y2 = (
            float(b[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")
        )
        rows.append(
            f"{CLASSES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
        )
    return rows


def export(args: argparse.Namespace) -> dict:
    photos = pd.read_csv(args.run / "photos.csv")
    det = args.run / "detections.csv"
    birds = pd.read_csv(det) if det.exists() and det.stat().st_size else pd.DataFrame()
    if not birds.empty:
        birds = birds[birds["detection_confidence"] >= args.min_det]
        if "class" in birds:
            birds = birds[birds["class"] != "no_bird"]
    by_photo = {k: g for k, g in birds.groupby("filename")} if not birds.empty else {}

    def _has_hb(f):
        g = by_photo.get(f)
        return g is not None and g["is_hummingbird"].astype(bool).any()

    names = list(photos["filename"].astype(str))
    if args.select == "all":
        chosen = {f: "all" for f in names}
    elif args.select == "birds":
        chosen = {f: "bird" for f in names if f in by_photo}
    else:
        chosen = {f: "hummingbird" for f in names if _has_hb(f)}
    blanks = [f for f in names if f not in by_photo and f not in chosen]
    rng = random.Random(args.seed)
    for f in rng.sample(blanks, min(args.blank_sample, len(blanks))):
        chosen[f] = "blank_sample"

    ref: dict[int, str] = {}
    for d in args.exclude_like or []:
        ref.update(hashes_under(d))

    out: Path = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    size = photos.set_index(photos["filename"].astype(str))[
        ["image_width", "image_height"]
    ]
    manifest = []
    n_boxes = n_excluded = 0
    for f in sorted(chosen):
        src = args.images / f
        stem = Path(f).as_posix().replace("/", "__")
        stem = stem.rsplit(".", 1)[0]
        dist, match = (65, None)
        if ref:
            dist, match = nearest(dhash(src), ref)
        leaked = match is not None and dist <= args.max_hash_distance
        row = {
            "photo": f,
            "reason": chosen[f],
            "boxes": 0,
            "nearest_training_image": match or "",
            "hash_distance": dist if ref else "",
            "excluded": leaked,
        }
        if leaked:
            n_excluded += 1
            manifest.append(row)
            continue
        dest = out / "images" / f"{stem}{src.suffix}"
        if not dest.exists():
            if args.copy:
                shutil.copy2(src, dest)
            else:
                dest.symlink_to(src.resolve())
        w, h = (int(x) for x in size.loc[f])
        rows = yolo_rows(by_photo[f], w, h) if f in by_photo else []
        (out / "labels" / f"{stem}.txt").write_text("".join(r + "\n" for r in rows))
        row["boxes"] = len(rows)
        n_boxes += len(rows)
        manifest.append(row)

    (out / "data.yaml").write_text(
        "train: images\nval: images\nnc: 2\nnames: ['hummingbird', 'other_bird']\n"
    )
    with (out / "manifest.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(
            fh, fieldnames=list(manifest[0]) if manifest else ["photo"]
        )
        wr.writeheader()
        wr.writerows(manifest)
    summary = {
        "photos": len(manifest) - n_excluded,
        "boxes": n_boxes,
        "excluded_as_training_duplicates": n_excluded,
    }
    print(summary)
    return summary


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True, help="the run's --input-dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--select", choices=("all", "birds", "hummingbird"), default="birds"
    )
    ap.add_argument("--blank-sample", type=int, default=0)
    ap.add_argument("--min-det", type=float, default=0.0)
    ap.add_argument("--exclude-like", type=Path, action="append")
    ap.add_argument("--max-hash-distance", type=int, default=4)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    export(parse_args(argv))


if __name__ == "__main__":
    main()
