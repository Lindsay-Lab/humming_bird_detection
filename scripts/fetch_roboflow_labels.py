"""Fetch only the labels of a Roboflow export, without downloading the images.

A Roboflow export is one zip file (~25 GB for the full-resolution camera
frames).  A zip keeps its table of contents at the end, so HTTP range requests
can read the member list and then only the small members wanted:

- ``data.yaml`` and README files
- every ``*/labels/*.txt``
- the first ``--header-bytes`` of ``--sample-images`` images, which is enough
  for PIL to read the JPEG resolution (images are spread across the splits)

It also prints the version's preprocessing and augmentation settings, and
writes ``image_list.txt`` (every image path in the zip) plus
``image_sizes.json`` (resolution of the sampled images).  The output directory
has the export's layout without pixel data, which
``scripts/inspect_detection_dataset.py`` reads directly.

``--full-zip PATH`` instead downloads the whole export zip, resuming a partial
file (useful on a cluster login node, where a browser download is not an
option).  That mode needs only the Python standard library.

The API key is read from the ROBOFLOW_API_KEY environment variable and never
printed.

Usage::

    python scripts/fetch_roboflow_labels.py \\
        --workspace humming-bird-detection \\
        --project label-birdfeeder-camera-observations \\
        --version 4 --format yolov11 \\
        --out data/raw/roboflow_v4_labels
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

API = "https://api.roboflow.com"
IMG_EXTS = {".jpg", ".jpeg", ".png"}


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with a block cache."""

    def __init__(self, url: str, block: int = 1 << 20) -> None:
        self.url, self.block, self.pos = url, block, 0
        self.cache: dict[int, bytes] = {}
        self.requests = 0
        probe = self._get(0, 0, raw=True)
        if probe.status != 206:
            raise RuntimeError(
                "Server ignores HTTP Range requests; cannot read labels only"
            )
        self.size = int(probe.headers["Content-Range"].rsplit("/", 1)[1])

    def _get(self, start: int, end: int, raw: bool = False):
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        self.requests += 1
        resp = urllib.request.urlopen(req, timeout=120)
        return resp if raw else resp.read()

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            if len(self.cache) > 256:
                self.cache.clear()
            start = i * self.block
            self.cache[i] = self._get(start, min(self.size, start + self.block) - 1)
        return self.cache[i]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos, self.block)
            chunk = self._block(i)[off : off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _api_json(path: str, key: str) -> dict:
    with urllib.request.urlopen(f"{API}/{path}?api_key={key}", timeout=120) as r:
        return json.load(r)


def export_link(workspace: str, project: str, version: int, fmt: str, key: str) -> str:
    """Return the signed zip URL, waiting while Roboflow generates the export."""
    path = f"{workspace}/{project}/{version}/{fmt}"
    for _ in range(60):
        data = _api_json(path, key)
        link = data.get("export", {}).get("link")
        if link:
            return link
        print(f"  export not ready ({data.get('progress', '?')}); waiting 10 s")
        time.sleep(10)
    raise TimeoutError("Roboflow export was not ready after 10 minutes")


def _is_label_or_meta(name: str) -> bool:
    p = PurePosixPath(name)
    return (p.suffix == ".txt" and p.parent.name == "labels") or p.name in {
        "data.yaml",
        "README.roboflow.txt",
        "README.dataset.txt",
    }


def _sample(images: list[str], n: int) -> list[str]:
    if n <= 0 or not images:
        return []
    step = max(1, len(images) // n)
    return images[::step][:n]


# Local file header: 30 fixed bytes, then name and extra field.  The local
# extra field can differ from the central one (e.g. zip64), hence the margin.
_LOCAL_MARGIN = 1024


def _read_member(
    remote: "HTTPRangeFile", info: zipfile.ZipInfo, limit: int | None = None
) -> bytes:
    """Fetch one member by its exact byte range; *limit* caps the bytes returned."""
    want = info.compress_size if limit is None else min(info.compress_size, limit)
    start = info.header_offset
    raw = remote._get(start, min(remote.size, start + 30 + _LOCAL_MARGIN + want) - 1)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"No local header for {info.filename}")
    n, e = struct.unpack("<HH", raw[26:30])
    data = raw[30 + n + e : 30 + n + e + want]
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompressobj(-15).decompress(data)
    raise ValueError(
        f"Unsupported compression {info.compress_type} for {info.filename}"
    )


def fetch(
    zip_file, out: Path, sample_images: int, header_bytes: int, workers: int = 16
) -> dict:
    """Read labels and image headers.  *zip_file* must be an HTTPRangeFile."""
    from PIL import Image  # noqa: PLC0415

    zf = zipfile.ZipFile(zip_file)
    infos = zf.infolist()
    labels = [i for i in infos if _is_label_or_meta(i.filename)]
    images = sorted(
        i.filename
        for i in infos
        if PurePosixPath(i.filename).suffix.lower() in IMG_EXTS
    )
    out.mkdir(parents=True, exist_ok=True)

    def _save(info: zipfile.ZipInfo) -> None:
        data = _read_member(zip_file, info)
        if zlib.crc32(data) != info.CRC:
            raise ValueError(f"CRC mismatch for {info.filename}")
        dest = out / info.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(_save, labels), 1):
            if i % 1000 == 0:
                print(f"  {i}/{len(labels)} label files")

    by_name = {i.filename: i for i in infos}
    names = _sample(images, sample_images)
    with ThreadPoolExecutor(workers) as pool:
        heads = list(
            pool.map(lambda n: _read_member(zip_file, by_name[n], header_bytes), names)
        )
    sizes: dict[str, list[int] | str] = {}
    for name, head in zip(names, heads):
        try:
            with Image.open(io.BytesIO(head)) as im:
                sizes[name] = list(im.size)
        except Exception as e:  # header beyond header_bytes, or not an image
            sizes[name] = f"unreadable: {type(e).__name__}"

    # Write the lists at the dataset root (next to data.yaml), which may sit
    # under a top-level directory inside the zip.
    yamls = [
        i.filename for i in labels if PurePosixPath(i.filename).name == "data.yaml"
    ]
    root = out / PurePosixPath(yamls[0]).parent if yamls else out
    (root / "image_list.txt").write_text("\n".join(images) + "\n")
    (root / "image_sizes.json").write_text(json.dumps(sizes, indent=2))
    return {
        "zip_members": len(infos),
        "zip_bytes_total": sum(i.file_size for i in infos),
        "images": len(images),
        "label_and_meta_files": len(labels),
        "sampled_image_sizes": sorted({str(v) for v in sizes.values()}),
    }


def download_zip(url: str, dest: Path, chunk: int = 8 << 20) -> int:
    """Stream *url* to *dest*, resuming from a partial file; return the final size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    probe = urllib.request.urlopen(
        urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=120
    )
    total = int(probe.headers["Content-Range"].rsplit("/", 1)[1])
    probe.close()
    if have > total:
        raise RuntimeError(
            f"{dest} is larger than the remote file; delete it and retry"
        )
    t0, start = time.time(), have
    while have < total:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r, dest.open("ab") as fh:
                while block := r.read(chunk):
                    fh.write(block)
                    have += len(block)
                    rate = (have - start) / max(1e-6, time.time() - t0) / 1e6
                    print(
                        f"\r  {have / 1e9:6.2f} / {total / 1e9:.2f} GB  {rate:6.1f} MB/s",
                        end="",
                        flush=True,
                    )
        except (
            OSError,
            http.client.HTTPException,
        ) as e:  # resume after a dropped connection
            print(f"\n  connection lost ({e}); resuming at {have / 1e9:.2f} GB")
            time.sleep(5)
    print()
    with zipfile.ZipFile(
        dest
    ) as zf:  # reads the central directory: catches truncation
        n = len(zf.infolist())
    print(f"Downloaded {dest} ({total / 1e9:.1f} GB, {n} zip members)")
    return total


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--format", default="yolov11")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample-images", type=int, default=30)
    ap.add_argument("--header-bytes", type=int, default=256 * 1024)
    ap.add_argument(
        "--zip-url", help="read this zip URL instead of asking the API (testing)"
    )
    ap.add_argument(
        "--full-zip",
        type=Path,
        help="download the whole export zip to this path instead of labels only",
    )
    args = ap.parse_args(argv)

    if args.zip_url:
        url = args.zip_url
    else:
        key = os.environ.get("ROBOFLOW_API_KEY")
        if not key:
            sys.exit("Set ROBOFLOW_API_KEY in the environment.")
        meta = _api_json(f"{args.workspace}/{args.project}/{args.version}", key)
        ver = meta.get("version", meta)
        settings = {
            k: ver.get(k)
            for k in ("images", "splits", "preprocessing", "augmentation")
        }
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "roboflow_version.json").write_text(json.dumps(settings, indent=2))
        print("Version settings:", json.dumps(settings, indent=2))
        url = export_link(args.workspace, args.project, args.version, args.format, key)

    # Small blocks: only the central directory is read through the block cache.
    if args.full_zip:
        download_zip(url, args.full_zip)
        return

    remote = HTTPRangeFile(url, block=256 * 1024)
    print(f"Export zip: {remote.size / 1e9:.1f} GB")
    summary = fetch(remote, args.out, args.sample_images, args.header_bytes)
    summary["http_range_requests"] = remote.requests
    print(json.dumps(summary, indent=2))
    print(
        f"Labels written to {args.out}; pass the directory holding data.yaml to inspect"
    )


if __name__ == "__main__":
    main()
