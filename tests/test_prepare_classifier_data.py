"""Tests for scripts/prepare_classifier_data.py (SPECS.md V4)."""

from __future__ import annotations

import csv
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "prepare_classifier_data", _ROOT / "scripts" / "prepare_classifier_data.py"
)
pcd = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pcd
_spec.loader.exec_module(pcd)

# Frames at 1/10 resolution: 870×490, metadata strip round(272 * 490/4896) = 27 px.
W, H = 870, 490


def test_overlap_min():
    assert pcd.overlap_min((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    # small box fully inside a big one: 1.0 although IoU is tiny
    assert pcd.overlap_min((0, 0, 100, 100), (10, 10, 20, 20)) == 1.0
    assert pcd.overlap_min((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(0.5)


def test_random_negatives_avoid_labelled_boxes():
    rng = random.Random(0)
    lab = [(100, 100, 200, 200), (400, 50, 450, 120)]
    negs = pcd.random_negatives(rng, lab, [(60, 60), (150, 100)], 600, 300, 30, 0.1)
    assert len(negs) == 30
    for b in negs:
        assert all(pcd.overlap_min(b, l) <= 0.1 for l in lab)
        assert 0 <= b[0] < b[2] <= 600 and 0 <= b[1] < b[3] <= 300


def test_label_boxes_clip_to_strip_and_drop():
    strip = 27
    boxes = [
        ("hummingbird", 0.5, 0.5, 0.2, 0.2),
        ("bananaquit", 0.5, 0.92, 0.2, 0.08),  # clipped at the strip
        ("bananaquit", 0.5, 0.99, 0.2, 0.04),  # mostly inside the strip: dropped
        ("hummingbird", 0.5, 0.5, 0.0005, 0.2),  # sliver: dropped
    ]
    out = pcd.label_boxes_px(boxes, W, H, strip, min_box_px=2)
    assert [n for n, _ in out] == ["hummingbird", "bananaquit"]
    assert out[1][1][3] == H - strip


def _make_export(root: Path) -> Path:
    ex = root / "export"
    (ex / "train" / "images").mkdir(parents=True)
    (ex / "train" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['bananaquit', 'hummingbird']\n")
    rng = np.random.default_rng(0)
    for cam in ("01", "02"):
        for n in range(1, 61):
            name = f"{cam}_WSCT{n:04d}_JPG.rf.a"
            arr = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
            Image.fromarray(arr).save(ex / "train" / "images" / f"{name}.jpg")
            bird = n % 6 < 3
            cls = 1 if n % 12 < 3 else 0
            # a tall box: letterboxing must keep its aspect ratio
            (ex / "train" / "labels" / f"{name}.txt").write_text(
                f"{cls} 0.5 0.4 0.1 0.4\n" if bird else ""
            )
    return ex


class _FakeMiner:
    """Returns one box over the labelled bird, one free box, one confident free box."""

    def __call__(self, image):
        h, w = image.shape[:2]
        bird = (int(0.45 * w), int(0.2 * 490), int(0.55 * w), int(0.6 * 490))
        return [(bird, 0.9), ((10, 10, 60, 60), 0.1), ((700, 300, 760, 360), 0.8)]


def _args(ex, out, extra=()):
    return pcd.parse_args(
        [
            "--export",
            str(ex),
            "--out",
            str(out),
            "--size",
            "64",
            "--workers",
            "2",
            "--val-fraction",
            "0.25",
            "--min-box-px",
            "16",
            *extra,
        ]
    )


def test_build_end_to_end(tmp_path):
    ex = _make_export(tmp_path)
    test_csv = tmp_path / "test_labels.csv"
    test_csv.write_text("filename,label\n01_WSCT0007.JPG,none\n")
    extra = tmp_path / "grackles"
    extra.mkdir()
    for i in range(10):
        Image.new("RGB", (40, 30), (10, 10, 10)).save(extra / f"g{i}.jpg")
    (extra / "sub").mkdir()  # same file name in a subfolder: a separate crop
    Image.new("RGB", (40, 30), (10, 10, 10)).save(extra / "sub" / "g0.jpg")
    out = tmp_path / "out"
    args = _args(
        ex,
        out,
        [
            "--test-labels",
            str(test_csv),
            "--extra",
            f"other_bird={extra}",
            "--max-no-bird-ratio",
            "10",
        ],
    )
    summary = pcd.build(args, miner=_FakeMiner())

    man = list(csv.DictReader((out / "manifest.csv").open()))
    # three class folders, both splits
    assert {m["class"] for m in man} == {"hummingbird", "other_bird", "no_bird"}
    assert {m["split"] for m in man} == {"train", "val"}
    # test frame excluded
    assert not any(m["frame"].startswith("01_WSCT0007") for m in man)
    # no motion-event group in both splits
    groups = defaultdict(set)
    for m in man:
        if m["group"]:
            groups[m["group"]].add(m["split"])
    assert all(len(s) == 1 for s in groups.values())
    assert summary["groups_in_both_splits"] == 0
    # negatives overlap no labelled box of their frame
    lab = defaultdict(list)
    for m in man:
        if m["source"] == "label":
            lab[m["frame"]].append(tuple(int(m[k]) for k in ("x1", "y1", "x2", "y2")))
    for m in man:
        if m["class"] == "no_bird":
            b = tuple(int(m[k]) for k in ("x1", "y1", "x2", "y2"))
            assert all(pcd.overlap_min(b, l) <= 0.1 for l in lab[m["frame"]])
    # mined: the low-confidence free box is used, the confident one goes to review
    mined = [m for m in man if m["source"] == "mined"]
    assert mined and all(float(m["det_conf"]) < 0.5 for m in mined)
    review = list(csv.DictReader((out / "review_candidates.csv").open()))
    assert review and all(float(r["det_conf"]) >= 0.5 for r in review)
    # extras
    assert sum(m["source"] == "extra" for m in man) == 11
    assert len({m["file"] for m in man}) == len(man)
    # files exist, letterboxed squares of the requested size
    for m in man[:20]:
        img = Image.open(out / m["file"])
        assert img.size == (64, 64)
    s = json.loads((out / "summary.json").read_text())
    assert len(s["manifest_sha256"]) == 64


def test_letterboxed_like_inference(tmp_path):
    """A tall labelled box is padded to a square, not stretched (same as pipeline)."""
    ex = _make_export(tmp_path)
    out = tmp_path / "out"
    pcd.build(_args(ex, out))
    man = list(csv.DictReader((out / "manifest.csv").open()))
    m = next(r for r in man if r["source"] == "label")
    arr = np.asarray(Image.open(out / m["file"]).convert("RGB")).astype(float)
    # Letterbox fill is a flat colour: the left and right edge columns have
    # near-zero variance, unlike the random-noise image content.
    assert arr[:, :3].std() < 2 and arr[:, 30:34].std() > 5


def test_no_bird_cap(tmp_path):
    ex = _make_export(tmp_path)
    out = tmp_path / "out"
    pcd.build(
        _args(ex, out, ["--max-no-bird-ratio", "0.5", "--random-per-blank", "3"])
    )
    man = list(csv.DictReader((out / "manifest.csv").open()))
    for split in ("train", "val"):
        birds = sum(m["split"] == split and m["class"] != "no_bird" for m in man)
        neg = sum(m["split"] == split and m["class"] == "no_bird" for m in man)
        assert neg <= int(0.5 * birds)
        on_disk = len(list((out / split / "no_bird").glob("*.jpg")))
        assert on_disk == neg


@pytest.mark.parametrize("cols,rows", [(1, 1), (2, 1), (3, 2), (4, 3)])
def test_tile_windows_cover_frame(cols, rows):
    w, h = 8432, 4624
    tiles = pcd.tile_windows(w, h, cols, rows, 0.2)
    assert len(tiles) == cols * rows
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == w
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == h
    # neighbouring tiles overlap
    if cols > 1:
        xs = sorted({t[0] for t in tiles})
        tw = tiles[0][2] - tiles[0][0]
        assert all(b - a < tw for a, b in zip(xs, xs[1:]))


def test_partial_boxes_inside_and_sized():
    rng = random.Random(0)
    box = (100, 200, 500, 400)
    area = 400 * 200
    for b in pcd.partial_boxes(rng, box, 200):
        assert box[0] <= b[0] < b[2] <= box[2] and box[1] <= b[1] < b[3] <= box[3]
        frac = (b[2] - b[0]) * (b[3] - b[1]) / area
        assert 0.15 <= frac <= 0.75


def test_partial_views_keep_the_class(tmp_path):
    ex = _make_export(tmp_path)
    out = tmp_path / "out"
    pcd.build(_args(ex, out, ["--partial-per-box", "2"]))
    man = list(csv.DictReader((out / "manifest.csv").open()))
    labels = [m for m in man if m["source"] == "label"]
    parts = [m for m in man if m["source"] == "partial"]
    assert len(parts) == 2 * len(labels)
    cls_of_frame = {m["frame"]: m["class"] for m in labels}
    assert all(m["class"] == cls_of_frame[m["frame"]] for m in parts)
    assert all(m["class"] != "no_bird" for m in parts)
