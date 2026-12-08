"""Inspect a Roboflow YOLO export before building the detector dataset.

Answers the questions SPECS.md F6 depends on, without modifying anything:

- image resolution: did Roboflow downscale the full 8704×4896 frames?
- class names, box counts and image counts per class
- how ``nobird`` is encoded (box size, co-occurrence with bird boxes)
- boxes reaching into the bottom metadata strip
- recoverable original filenames (camera prefix, WSCT number)
- Roboflow augmentation copies (one source frame exported several times)
- overlap with a held-out test directory
- motion-event groups per camera (consecutive WSCT numbers)

Expected layout (``version.download("yolov11")``)::

    <export>/data.yaml            names: [...]
    <export>/{train,valid,test}/images/*.jpg
    <export>/{train,valid,test}/labels/*.txt   "cls cx cy w h" normalised

A labels-only copy from ``scripts/fetch_roboflow_labels.py`` has no images;
then image names come from ``image_list.txt`` and resolutions from the sampled
``image_sizes.json``.

Usage::

    python scripts/inspect_detection_dataset.py \\
        --export data/raw/label-birdfeeder-camera-observations-3 \\
        --test-dir data/raw/test_data \\
        --out reports/detection_dataset_inspection.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image

SPLITS = ("train", "valid", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png"}
NO_BIRD_KEYWORDS = ("nobird", "no_bird", "no-bird", "no bird")
# Camera frame geometry (Wingscapes): metadata strip height at full resolution.
FULL_HEIGHT = 4896
STRIP_PX = 272
# Roboflow renames "03_WSCT1119.JPG" to "03_WSCT1119_JPG.rf.<hash>.jpg".
_ORIG = re.compile(r"^(?P<cam>\d+)_WSCT(?P<num>\d+)", re.IGNORECASE)


def original_key(filename: str) -> tuple[str, int] | None:
    """Return (camera prefix, WSCT number) from a Roboflow or camera filename."""
    m = _ORIG.match(filename)
    return (m["cam"], int(m["num"])) if m else None


def is_nobird(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in NO_BIRD_KEYWORDS)


def event_groups(numbers: list[int], max_gap: int) -> list[list[int]]:
    """Split sorted WSCT numbers into runs whose consecutive gaps are <= max_gap."""
    groups: list[list[int]] = []
    for n in sorted(set(numbers)):
        if groups and n - groups[-1][-1] <= max_gap:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def _read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        # Polygon rows (len > 5) are reduced to their bounding box.
        cls = int(parts[0])
        coords = list(map(float, parts[1:]))
        if len(coords) == 4:
            rows.append((cls, *coords))
        else:
            xs, ys = coords[0::2], coords[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            rows.append((cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return rows


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    v = sorted(values)
    return {
        "n": len(v),
        "min": round(v[0], 4),
        "median": round(v[len(v) // 2], 4),
        "max": round(v[-1], 4),
    }


def _listed_images(export: Path) -> dict[str, list[str]]:
    """Image paths per split from image_list.txt (labels-only copies)."""
    out: defaultdict[str, list[str]] = defaultdict(list)
    lst = export / "image_list.txt"
    if lst.exists():
        for name in lst.read_text().split():
            parts = PurePosixPath(name).parts
            if len(parts) >= 3 and parts[-2] == "images" and parts[-3] in SPLITS:
                out[parts[-3]].append("/".join(parts[-3:]))  # drop any zip root dir
    return out


def inspect(export: Path, test_dir: Path | None = None, max_gap: int = 5) -> dict:
    data_yaml = export / "data.yaml"
    names = (
        yaml.safe_load(data_yaml.read_text())["names"] if data_yaml.exists() else []
    )
    if isinstance(names, dict):  # Ultralytics also allows {id: name}
        names = [names[k] for k in sorted(names)]
    name_of = lambda c: names[c] if c < len(names) else f"class_{c}"  # noqa: E731

    resolutions: Counter = Counter()
    images_per_split: Counter = Counter()
    boxes_per_class: Counter = Counter()
    images_per_class: Counter = Counter()
    nobird_area: list[float] = []
    nobird_with_bird = 0
    images_without_boxes = 0
    images_bird = 0
    strip_touching = 0
    strip_mostly_inside = 0
    bird_area: list[float] = []
    copies: defaultdict[tuple[str, int], list[str]] = defaultdict(list)
    unparsed: list[str] = []

    listed = _listed_images(export)
    sizes_file = export / "image_sizes.json"
    sampled = {}
    if sizes_file.exists():
        for name, v in json.loads(sizes_file.read_text()).items():
            sampled["/".join(PurePosixPath(name).parts[-3:])] = v

    for split in SPLITS:
        img_dir = export / split / "images"
        if img_dir.is_dir():
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        else:
            imgs = [export / n for n in listed.get(split, [])]
        for img in imgs:
            images_per_split[split] += 1
            rel = img.relative_to(export).as_posix()
            if img.exists():
                with Image.open(img) as im:  # header only, no pixel decode
                    w, h = im.size
                resolutions[f"{w}x{h}"] += 1
            elif isinstance(sampled.get(rel), list):
                w, h = sampled[rel]
                resolutions[f"{w}x{h}"] += 1
            key = original_key(img.name)
            if key is None:
                unparsed.append(img.name)
            else:
                copies[key].append(split)

            labels = _read_labels(export / split / "labels" / f"{img.stem}.txt")
            if not labels:
                images_without_boxes += 1
            classes = {c for c, *_ in labels}
            for c in classes:
                images_per_class[name_of(c)] += 1
            has_bird = any(not is_nobird(name_of(c)) for c in classes)
            images_bird += has_bird
            # Strip height as a fraction of the (possibly resized) frame.
            strip_top = 1 - STRIP_PX / FULL_HEIGHT
            for c, cx, cy, bw, bh in labels:
                boxes_per_class[name_of(c)] += 1
                if is_nobird(name_of(c)):
                    nobird_area.append(bw * bh)
                    continue
                bird_area.append(bw * bh)
                y1, y2 = cy - bh / 2, cy + bh / 2
                if y2 > strip_top:
                    strip_touching += 1
                    if (y2 - max(y1, strip_top)) > 0.5 * bh:
                        strip_mostly_inside += 1
            if has_bird and any(is_nobird(name_of(c)) for c in classes):
                nobird_with_bird += 1

    n_images = sum(images_per_split.values())
    copy_counts = Counter(len(v) for v in copies.values())
    cross_split = sum(1 for v in copies.values() if len(set(v)) > 1)

    per_camera: dict[str, dict] = {}
    by_cam: defaultdict[str, list[int]] = defaultdict(list)
    for cam, num in copies:
        by_cam[cam].append(num)
    for cam, nums in sorted(by_cam.items()):
        groups = event_groups(nums, max_gap)
        per_camera[cam] = {
            "frames": len(set(nums)),
            "wsct_range": [min(nums), max(nums)],
            "event_groups": len(groups),
            "largest_group": max(len(g) for g in groups),
        }

    overlap: list[str] = []
    if test_dir is not None and test_dir.is_dir():
        test_keys = {
            original_key(p.name): p.name
            for p in test_dir.iterdir()
            if p.suffix.lower() in IMG_EXTS and original_key(p.name)
        }
        overlap = sorted(test_keys[k] for k in test_keys if k in copies)

    return {
        "export": str(export),
        "class_names": names,
        "nobird_classes": [n for n in names if is_nobird(n)],
        "images": {"total": n_images, **images_per_split},
        "resolutions": dict(resolutions.most_common()),
        "resolution_from_sample": not any(
            (export / s / "images").is_dir() for s in SPLITS
        ),
        "downscaled": any(int(r.split("x")[1]) < FULL_HEIGHT for r in resolutions),
        "boxes_per_class": dict(boxes_per_class),
        "images_per_class": dict(images_per_class),
        "images_with_bird_box": images_bird,
        "images_without_any_box": images_without_boxes,
        "nobird": {
            "box_area_fraction": _stats(nobird_area),
            "images_also_holding_a_bird_box": nobird_with_bird,
        },
        "bird_box_area_fraction": _stats(bird_area),
        "metadata_strip": {
            "strip_fraction_of_height": round(STRIP_PX / FULL_HEIGHT, 4),
            "bird_boxes_touching_strip": strip_touching,
            "bird_boxes_mostly_inside_strip": strip_mostly_inside,
        },
        "original_filenames": {
            "recovered": n_images - len(unparsed),
            "unparsed_examples": unparsed[:10],
            "unique_source_frames": len(copies),
            "copies_per_source_frame": {
                str(k): v for k, v in sorted(copy_counts.items())
            },
            "source_frames_in_several_splits": cross_split,
        },
        "event_grouping": {"max_wsct_gap": max_gap, "per_camera": per_camera},
        "test_overlap": {
            "test_dir": str(test_dir) if test_dir else None,
            "n": len(overlap),
            "files": overlap,
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--export", type=Path, required=True, help="Roboflow YOLO export root"
    )
    ap.add_argument("--test-dir", type=Path, default=None, help="held-out test images")
    ap.add_argument(
        "--max-gap", type=int, default=5, help="max WSCT gap within one event"
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    report = inspect(args.export, args.test_dir, args.max_gap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: report[k] for k in ("images", "resolutions", "boxes_per_class")},
            indent=2,
        )
    )
    print(f"Full report: {args.out}")


if __name__ == "__main__":
    main()
