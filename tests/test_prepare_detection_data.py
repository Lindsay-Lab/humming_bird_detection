"""Tests for scripts/prepare_detection_data.py (SPECS.md F6)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "prepare_detection_data",
    Path(__file__).resolve().parents[1] / "scripts" / "prepare_detection_data.py",
)
pdd = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pdd  # @dataclass resolves its module via sys.modules
_spec.loader.exec_module(pdd)

# Frames at 1/10 resolution: 870×490, metadata strip round(272 * 490/4896) = 27 px.
W, H = 870, 490


def _frame(name, boxes=()):
    m = pdd._KEY.match(name)
    return pdd.Frame(None, Path(name), name, m["cam"], int(m["num"]), list(boxes))


HB = ("hummingbird", 0.5, 0.5, 0.2, 0.2)
BQ = ("bananaquit", 0.5, 0.5, 0.2, 0.2)


def test_groups_bird_runs_and_blank_blocks():
    # cam 01: birds at 10,11, gap of 2 blanks, bird at 14 -> one run 10..14;
    # gap of 3 blanks -> new run at 18; 45 blanks after -> blocks of 20.
    nums_bird = {10, 11, 14, 18}
    frames = [
        _frame(f"01_WSCT{n:04d}_JPG.rf.x{n}", [HB] if n in nums_bird else [])
        for n in range(1, 64)
    ]
    pdd.assign_groups(frames, max_blank_gap=2, blank_block=20)
    g = {f.num: f.group for f in frames}
    assert g[10] == g[12] == g[13] == g[14]  # blanks inside a run join it
    assert g[15] != g[14] and g[18] != g[14]  # 3-blank gap breaks the run
    assert g[1] == g[9] and g[1] != g[15]  # stretches before and after differ
    assert g[19] == g[38] and g[39] != g[38]  # blank blocks of 20


def test_shared_number_keeps_both_photos_in_one_group():
    a = _frame("09_WSCT0005_JPG.rf.aaa", [HB])
    b = _frame("09_WSCT0005_JPG.rf.bbb", [])
    pdd.assign_groups([a, b], 2, 20)
    assert a.group == b.group and a.name != b.name


def test_split_keeps_groups_whole_and_hits_fraction():
    frames = []
    for cam in ("01", "02", "03"):
        for n in range(1, 401):
            frames.append(
                _frame(
                    f"{cam}_WSCT{n:04d}_JPG.rf.{cam}{n}",
                    [HB if n % 40 < 3 else BQ] if n % 10 < 4 else [],
                )
            )
    pdd.assign_groups(frames, 2, 20)
    pdd.assign_kinds(frames)
    pdd.split_groups(frames, val_fraction=0.2, seed=0)
    splits = defaultdict(set)
    for f in frames:
        splits[f.group].add(f.split)
    assert all(len(s) == 1 for s in splits.values())
    for kind in ("hummingbird", "bird", "blank"):
        fk = [f for f in frames if f.kind == kind]
        if fk:
            share = sum(f.split == "val" for f in fk) / len(fk)
            assert 0.1 <= share <= 0.25, (kind, share)


def test_blank_subsample_fraction():
    frames = [
        _frame(f"01_WSCT{n:04d}_JPG.rf.{n}", [HB] if n <= 100 else [])
        for n in range(1, 1001)
    ]
    for f in frames:
        f.split = "train"
    kept = pdd.subsample_blanks(frames, 0.25, seed=0)
    blanks = sum(not f.has_bird for f in kept)
    assert blanks / len(kept) == pytest.approx(0.25, abs=0.01)


def test_convert_boxes_strip_crop_and_drops():
    strip = round(272 * H / 4896)
    crop_h = H - strip
    boxes = [
        ("hummingbird", 0.5, 0.5, 0.2, 0.2),  # unaffected
        ("bananaquit", 0.5, 0.92, 0.2, 0.08),  # bottom part in the strip: clipped
        ("bananaquit", 0.5, 0.99, 0.2, 0.04),  # mostly inside the strip: dropped
        ("hummingbird", 0.5, 0.5, 0.0005, 0.2),  # sliver: dropped
    ]
    kept, dropped = pdd.convert_boxes(boxes, W, H, min_box_px=16)
    assert len(kept) == 2 and [r for _, r in dropped] == [
        "mostly inside metadata strip",
        "side < 16 px",
    ]
    c, cx, cy, w, h = kept[0]
    assert c == 0 and cx == pytest.approx(0.5)
    assert cy * crop_h == pytest.approx(0.5 * H) and h * crop_h == pytest.approx(
        0.2 * H
    )
    _, _, cy2, _, h2 = kept[1]
    assert (cy2 + h2 / 2) * crop_h == pytest.approx(crop_h)  # clipped at the strip


def _make_export(root: Path) -> Path:
    ex = root / "export"
    (ex / "train" / "images").mkdir(parents=True)
    (ex / "train" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['bananaquit', 'hummingbird']\n")
    rng = np.random.default_rng(0)
    for cam in ("01", "09"):
        for n in range(1, 61):
            names = [f"{cam}_WSCT{n:04d}_JPG.rf.a"]
            if cam == "09" and n <= 5:
                names.append(f"{cam}_WSCT{n:04d}_JPG.rf.b")  # second card round
            for name in names:
                arr = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
                Image.fromarray(arr).save(ex / "train" / "images" / f"{name}.jpg")
                bird = n % 6 < 3
                cls = 1 if n % 12 < 3 else 0
                (ex / "train" / "labels" / f"{name}.txt").write_text(
                    f"{cls} 0.5 0.5 0.3 0.3\n" if bird else ""
                )
    return ex


def test_build_end_to_end(tmp_path):
    ex = _make_export(tmp_path)
    test_csv = tmp_path / "test_labels.csv"
    test_csv.write_text(
        "filename,label\n01_WSCT0007.JPG,none\n01_WSCT0008.JPG,hummingbird\n"
    )
    out = tmp_path / "out"
    args = pdd.parse_args(
        [
            "--export",
            str(ex),
            "--out",
            str(out),
            "--test-labels",
            str(test_csv),
            "--long-side",
            "400",
            "--workers",
            "2",
            "--blank-fraction",
            "0.3",
            "--val-fraction",
            "0.25",
        ]
    )
    summary = pdd.build(args)

    assert summary["frames_in_export"] == 125
    assert summary["excluded_test_name_matches"] == 2
    man = list(csv.DictReader((out / "manifest.csv").open()))
    names = {m["name"] for m in man}
    assert not any(n.startswith(("01_WSCT0007", "01_WSCT0008")) for n in names)
    groups = defaultdict(set)
    for m in man:
        groups[m["group"]].add(m["split"])
    assert all(len(s) == 1 for s in groups.values())
    assert {"train", "val"} == {m["split"] for m in man}

    # Images: strip cropped, then long side 400.
    m0 = man[0]
    img = Image.open(out / "images" / m0["split"] / f"{m0['name']}.jpg")
    assert img.size == (400, round((H - 27) * 400 / W))
    # Labels: class 0 only, one file per image.
    for m in man:
        rows = (
            (out / "labels" / m["split"] / f"{m['name']}.txt").read_text().split("\n")
        )
        assert all(r.split()[0] == "0" for r in rows if r)
    ds = (out / "dataset.yaml").read_text()
    assert "0: bird" in ds and str(out.resolve()) in ds
    s = json.loads((out / "summary.json").read_text())
    assert len(s["manifest_sha256"]) == 64
    for split in ("train", "val"):
        ps = s["per_split"][split]
        if ps["images"] >= 10:
            assert ps["blank"] / ps["images"] == pytest.approx(0.3, abs=0.08)


def _make_extra(root: Path) -> Path:
    """A V8-style export: names without camera prefix, card folder joined by '__'."""
    ex = root / "extra"
    (ex / "train" / "images").mkdir(parents=True)
    (ex / "train" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['hummingbird', 'other_bird']\n")
    rng = np.random.default_rng(1)
    for n in range(1, 41):
        name = f"card15feb__WSCT{n:04d}"
        arr = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        Image.fromarray(arr).save(ex / "train" / "images" / f"{name}.jpg")
        (ex / "train" / "labels" / f"{name}.txt").write_text(
            "0 0.5 0.5 0.3 0.3\n" if n % 8 == 0 else ""
        )
    return ex


def test_extra_export_merged_with_hard_negatives(tmp_path):
    ex = _make_export(tmp_path)
    extra = _make_extra(tmp_path)
    test_manifest = tmp_path / "test_manifest.csv"
    test_manifest.write_text("photo,reason\ncard15feb/WSCT0003.JPG,bird\n")
    out = tmp_path / "out"
    args = pdd.parse_args(
        [
            "--export",
            str(ex),
            "--extra-export",
            str(extra),
            "--exclude-stems",
            str(test_manifest),
            "--keep-extra-blanks",
            "--out",
            str(out),
            "--long-side",
            "200",
            "--workers",
            "2",
            "--blank-fraction",
            "0.2",
        ]
    )
    summary = pdd.build(args)
    man = list(csv.DictReader((out / "manifest.csv").open()))
    extra_rows = [m for m in man if m["extra"] == "True"]
    # 40 extra frames minus the excluded test photo, all kept (blanks too)
    assert len(extra_rows) == 39
    assert not any(m["name"] == "card15feb__WSCT0003" for m in man)
    assert {m["camera"] for m in extra_rows} == {"x0:card15feb"}
    # groups still never span splits
    groups = defaultdict(set)
    for m in man:
        groups[m["group"]].add(m["split"])
    assert all(len(s) == 1 for s in groups.values())
    assert summary["excluded_test_name_matches"] == 1


def test_extra_export_without_wsct_number_fails(tmp_path):
    ex = tmp_path / "bad"
    (ex / "train" / "labels").mkdir(parents=True)
    (ex / "data.yaml").write_text("names: ['bird']\n")
    (ex / "train" / "labels" / "photo1.txt").write_text("")
    with pytest.raises(ValueError, match="WSCT"):
        pdd.collect_frames(ex, use_images=False, default_cam="x0")
