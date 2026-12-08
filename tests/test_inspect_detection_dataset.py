"""Tests for scripts/inspect_detection_dataset.py (SPECS.md F4)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "inspect_detection_dataset",
    Path(__file__).resolve().parents[1] / "scripts" / "inspect_detection_dataset.py",
)
ids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ids)


def _add(export: Path, split: str, name: str, labels: list[str], size=(640, 360)):
    (export / split / "images").mkdir(parents=True, exist_ok=True)
    (export / split / "labels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(export / split / "images" / f"{name}.jpg")
    (export / split / "labels" / f"{name}.txt").write_text("\n".join(labels))


def _export(tmp_path: Path) -> Path:
    ex = tmp_path / "export"
    ex.mkdir()
    (ex / "data.yaml").write_text("names: ['hummingbird', 'nobird', 'other']\n")
    # Same source frame twice (augmentation copy) in two splits.
    _add(ex, "train", "03_WSCT0001_JPG.rf.aaa", ["0 0.5 0.5 0.2 0.2"])
    _add(ex, "valid", "03_WSCT0001_JPG.rf.bbb", ["0 0.5 0.5 0.2 0.2"])
    # Box reaching into the metadata strip (bottom 5.6 %).
    _add(ex, "train", "03_WSCT0002_JPG.rf.ccc", ["2 0.5 0.9 0.2 0.2"])
    # nobird box covering the frame, and an image with no label rows.
    _add(ex, "train", "03_WSCT0050_JPG.rf.ddd", ["1 0.5 0.5 1.0 1.0"])
    _add(ex, "test", "05_WSCT0399_JPG.rf.eee", [])
    _add(ex, "train", "IMG_1234.rf.fff", ["2 0.5 0.5 0.1 0.1"], size=(8704, 4896))
    return ex


def test_inspect_report(tmp_path):
    ex = _export(tmp_path)
    test_dir = tmp_path / "test_data"
    test_dir.mkdir()
    for n in ("05_WSCT0399.JPG", "05_WSCT0400.JPG"):
        Image.new("RGB", (8, 8)).save(test_dir / n)

    r = ids.inspect(ex, test_dir, max_gap=5)

    assert r["images"]["total"] == 6
    assert r["resolutions"] == {"640x360": 5, "8704x4896": 1}
    assert r["downscaled"] is True
    assert r["nobird_classes"] == ["nobird"]
    assert r["boxes_per_class"] == {"hummingbird": 2, "other": 2, "nobird": 1}
    assert r["images_with_bird_box"] == 4
    assert r["images_without_any_box"] == 1
    assert r["nobird"]["box_area_fraction"]["max"] == 1.0
    assert r["metadata_strip"]["bird_boxes_touching_strip"] == 1
    assert r["metadata_strip"]["bird_boxes_mostly_inside_strip"] == 0
    of = r["original_filenames"]
    assert of["recovered"] == 5 and of["unparsed_examples"] == ["IMG_1234.rf.fff.jpg"]
    assert of["copies_per_source_frame"] == {"1": 3, "2": 1}
    assert of["source_frames_in_several_splits"] == 1
    cam3 = r["event_grouping"]["per_camera"]["03"]
    assert cam3["event_groups"] == 2 and cam3["largest_group"] == 2
    assert r["test_overlap"]["files"] == ["05_WSCT0399.JPG"]


def test_event_groups():
    assert ids.event_groups([1, 2, 9, 3, 20, 24], max_gap=5) == [
        [1, 2, 3],
        [9],
        [20, 24],
    ]


def test_polygon_labels_reduced_to_box(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6")
    ((c, cx, cy, w, h),) = ids._read_labels(p)
    assert (c, round(cx, 3), round(cy, 3), round(w, 3), round(h, 3)) == (
        0,
        0.2,
        0.4,
        0.2,
        0.4,
    )


def test_cli_writes_json(tmp_path):
    ex = _export(tmp_path)
    out = tmp_path / "r" / "report.json"
    ids.main(["--export", str(ex), "--out", str(out)])
    assert json.loads(out.read_text())["images"]["total"] == 6


def test_labels_only_copy_via_http_range(tmp_path):
    """fetch_roboflow_labels reads labels from a remote zip by HTTP range; inspect reads the result."""
    import http.server
    import threading
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "fetch_roboflow_labels",
        Path(__file__).resolve().parents[1] / "scripts" / "fetch_roboflow_labels.py",
    )
    frl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frl)

    ex = _export(tmp_path)
    zpath = tmp_path / "export.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ex.rglob("*")):
            if p.is_file():
                zf.write(p, "root/" + p.relative_to(ex).as_posix())
        # Padding image so the zip spans many 1 KiB range blocks.
        zf.writestr("root/train/images/03_WSCT0900_JPG.rf.zzz.jpg", os.urandom(50_000))
    blob = zpath.read_bytes()

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start, end = map(int, self.headers["Range"].split("=")[1].split("-"))
            end = min(end, len(blob) - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(blob[start : end + 1])

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        remote = frl.HTTPRangeFile(
            f"http://127.0.0.1:{srv.server_port}/x.zip", block=1024
        )
        out = tmp_path / "labels_only"
        summary = frl.fetch(remote, out, sample_images=10, header_bytes=4096)
    finally:
        srv.shutdown()

    assert summary["images"] == 7 and summary["label_and_meta_files"] == 7
    assert not list(out.rglob("*.jpg"))  # no pixel data written
    assert remote.requests < len(blob) // 1024  # only part of the zip was read

    r = ids.inspect(out / "root")
    assert r["resolution_from_sample"] is True
    assert r["images"]["total"] == 7
    assert r["resolutions"] == {"640x360": 5, "8704x4896": 1}
    assert r["boxes_per_class"] == {"hummingbird": 2, "other": 2, "nobird": 1}


def test_full_zip_download_resumes(tmp_path):
    """download_zip resumes a partial file and after a dropped connection."""
    import http.server
    import threading
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "fetch_roboflow_labels",
        Path(__file__).resolve().parents[1] / "scripts" / "fetch_roboflow_labels.py",
    )
    frl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frl)

    zpath = tmp_path / "src.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("train/images/a.jpg", os.urandom(300_000))
        zf.writestr("data.yaml", "names: ['bird']\n")
    blob = zpath.read_bytes()
    state = {"dropped": False}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start, _, end = self.headers["Range"].split("=")[1].partition("-")
            start = int(start)
            end = int(end) if end else len(blob) - 1
            body = blob[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if len(body) > 1 and not state["dropped"]:  # drop the first real transfer
                state["dropped"] = True
                self.wfile.write(body[: len(body) // 3])
                self.wfile.flush()
                self.connection.close()
                return
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    dest = tmp_path / "dl" / "export.zip"
    dest.parent.mkdir()
    dest.write_bytes(blob[:1000])  # partial file from an earlier attempt
    try:
        frl.time.sleep = lambda s: None
        size = frl.download_zip(
            f"http://127.0.0.1:{srv.server_port}/x.zip", dest, chunk=4096
        )
    finally:
        srv.shutdown()
    assert size == len(blob) and dest.read_bytes() == blob
