"""Released model weights: where they live, how to fetch and verify them.

``registry.json`` (next to this file) lists every released weight file with its
SHA-256 and size.  ``hbd models download`` fetches the files into the models
directory (``<repo>/models``, or ``$HBD_ROOT/models``), resuming partial
downloads and refusing files whose checksum does not match.

Download URL of a file: its own ``url`` if set, otherwise
``<base_url>/<file>``.  The environment variable ``HBD_MODELS_URL`` overrides
both, e.g. for a mirror on a cluster file system or a lab server.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from humming_bird_detection.project_paths import project_paths as _project_paths

REGISTRY_PATH = Path(__file__).with_name("registry.json")


class MissingWeightsError(FileNotFoundError):
    """A configured weight file is absent; the message says how to get it."""


@dataclass
class ModelFile:
    role: str  # detector | classifier
    file: str
    subdir: str  # relative to the models directory ("YOLO" or "")
    sha256: str
    bytes: int
    url: str | None = None
    architecture: str | None = None  # detectors: base model, e.g. yolo11m
    seed: int | None = None  # detectors: training seed
    license: str | None = None  # SPDX identifier

    def path(self, models_dir: Path | None = None) -> Path:
        return (models_dir or _project_paths.models) / self.subdir / self.file


def load_registry(path: Path | None = None) -> dict:
    return json.loads(Path(path or REGISTRY_PATH).read_text())


def model_files(registry: dict | None = None) -> list[ModelFile]:
    reg = registry or load_registry()
    return [ModelFile(**f) for f in reg["files"]]


def detector_files(
    architecture: str, num_seeds: int, registry: dict | None = None
) -> list[ModelFile]:
    """The released detectors of *architecture*, lowest seeds first, *num_seeds* of them."""
    det = [f for f in model_files(registry) if f.role == "detector"]
    archs = sorted({f.architecture for f in det if f.architecture})
    chosen = sorted(
        (f for f in det if f.architecture == architecture), key=lambda f: f.seed or 0
    )
    if not chosen:
        raise ValueError(
            f"No released detector for architecture {architecture!r}; "
            f"available: {', '.join(archs) or 'none'}"
        )
    if num_seeds > len(chosen):
        raise ValueError(
            f"detector.num_seeds={num_seeds}, but only {len(chosen)} {architecture} "
            "detectors are released"
        )
    return chosen[:num_seeds]


def file_url(f: ModelFile, registry: dict | None = None) -> str:
    reg = registry or load_registry()
    mirror = os.environ.get("HBD_MODELS_URL")
    if f.url and not mirror:
        return f.url
    base = mirror or reg.get("base_url")
    if not base:
        raise RuntimeError(
            "No download location is configured for the model weights yet. "
            "Set HBD_MODELS_URL to the folder that holds the release files, "
            "or ask the maintainers for the weights."
        )
    if "://" not in base:  # a local directory
        return Path(base).resolve().joinpath(f.file).as_uri()
    return base.rstrip("/") + "/" + f.file


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def check(models_dir: Path | None = None, registry: dict | None = None) -> list[dict]:
    """Status of every registered file: ok, missing or corrupt."""
    out = []
    for f in model_files(registry):
        p = f.path(models_dir)
        if not p.exists():
            status = "missing"
        elif p.stat().st_size != f.bytes or sha256_of(p) != f.sha256:
            status = "corrupt"
        else:
            status = "ok"
        out.append({"role": f.role, "file": f.file, "path": str(p), "status": status})
    return out


def _fetch(url: str, dest: Path, expected_bytes: int, retries: int = 5) -> None:
    """Download url to dest, resuming a partial file."""
    if url.startswith("file://"):
        shutil.copyfile(urllib.request.url2pathname(url[len("file://") :]), dest)
        return
    for attempt in range(retries):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= expected_bytes:
            return
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={have}-",
                "User-Agent": "humming-bird-detection",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if r.status == 206 else "wb"  # server ignored Range
                with dest.open(mode) as fh:
                    while block := r.read(1 << 20):
                        fh.write(block)
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def download(
    models_dir: Path | None = None,
    registry: dict | None = None,
    roles: list[str] | None = None,
    echo=print,
    files: list[str] | None = None,
) -> list[Path]:
    """Fetch missing or corrupt files; verify each by SHA-256.

    *files* restricts the download to these file names (e.g. those a config
    needs, see :func:`required_files`); *roles* to these roles.
    """
    reg = registry or load_registry()
    done = []
    for f in model_files(reg):
        if roles and f.role not in roles:
            continue
        if files is not None and f.file not in files:
            continue
        dest = f.path(models_dir)
        if (
            dest.exists()
            and dest.stat().st_size == f.bytes
            and sha256_of(dest) == f.sha256
        ):
            echo(f"ok          {dest}")
            done.append(dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        url = file_url(f, reg)
        echo(f"downloading {f.file} ({f.bytes / 1e6:.0f} MB) from {url}")
        _fetch(url, part, f.bytes)
        digest = sha256_of(part)
        if digest != f.sha256:
            part.unlink()
            raise RuntimeError(
                f"Checksum mismatch for {f.file}: got {digest}, "
                f"expected {f.sha256}. The partial file was deleted; retry."
            )
        part.replace(dest)
        echo(f"verified    {dest}")
        done.append(dest)
    return done


def required_files(cfg: dict, registry: dict | None = None) -> list[str]:
    """Registered file names a pipeline config needs (explicit non-registry files excluded)."""
    reg = registry or load_registry()
    names = {f.file for f in model_files(reg)}
    det = cfg["detector"]
    if det.get("model"):
        need = list(det["model"]) if isinstance(det["model"], list) else [det["model"]]
    else:
        need = [
            f.file
            for f in detector_files(det["architecture"], det.get("num_seeds", 1), reg)
        ]
    need.append(cfg["classifier"]["model"])
    return [n for n in need if n in names]


def require(path: Path, role: str) -> Path:
    """Return *path* if it exists, else raise with instructions to download it."""
    if Path(path).exists():
        return path
    try:
        known = {f.file for f in model_files()}
    except (OSError, ValueError, KeyError):
        known = set()
    hint = (
        "Run `hbd models download` to fetch the released weights."
        if Path(path).name in known
        else f"Check the {role}.model entry in pipeline.yaml, or run `hbd models download` "
        "and set it to a released file (`hbd models check` lists them)."
    )
    raise MissingWeightsError(f"{role} weights not found: {path}\n{hint}")


def set_single_class_name(src: Path, dest: Path, name: str = "bird") -> None:
    """Copy an Ultralytics checkpoint, naming its only class *name*.

    Ultralytics names the class of a ``single_cls`` training run ``item``; the
    released detector should say ``bird``.
    """
    import torch  # noqa: PLC0415

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        m = ckpt.get(key)
        if m is not None:
            if len(m.names) != 1:
                raise ValueError(f"{src} has {len(m.names)} classes; expected 1")
            m.names = {0: name}
    torch.save(ckpt, dest)
