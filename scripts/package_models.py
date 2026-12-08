"""Package the released model weights (SPECS.md R1).

Writes ``--out`` (default ``dist/models``):

    hbd_bird_detector_<tag>_<arch>_s<seed>.pt   one per fine-tuned detector, class renamed
                                                to 'bird'; AGPL-3.0 (Ultralytics derivative)
    hbd_hummingbird_classifier_<tag>.pt         classifier, copied unchanged; MIT
    SHA256SUMS                                  checksums of all weight files
    MODEL_CARD.md                               copy of docs/reference/model-card.md
    LICENSE-AGPL-3.0.txt, LICENSE-MIT.txt       licence texts

The architecture and seed of each detector are read from the training
metadata JSON next to it (written by ``scripts/train_detector.py``).  The
script rewrites ``humming_bird_detection/models/registry.json`` with names,
sizes, checksums and licences; ``--base-url`` sets the download location.

Usage::

    python scripts/package_models.py \\
        --detectors models/YOLO/bird_detector_yolo11*_s*_2026*.pt \\
        --classifier models/hummingbird_classifier.pt --tag v1 \\
        --base-url https://github.com/<org>/<repo>/releases/download/models-v1
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from humming_bird_detection.models.registry import (
    REGISTRY_PATH,
    set_single_class_name,
    sha256_of,
)

REPO = Path(__file__).resolve().parents[1]
DETECTOR_LICENSE = "AGPL-3.0-only"  # fine-tuned from Ultralytics YOLO11 (AGPL-3.0)
CLASSIFIER_LICENSE = (
    "MIT"  # fine-tuned from torchvision EfficientNetV2-S (BSD-3-Clause)
)


def detector_identity(path: Path) -> tuple[str, int]:
    """(architecture, seed) of a fine-tuned detector, from its metadata JSON."""
    meta_path = path.with_name(path.stem + "_metadata.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No training metadata for {path} (expected {meta_path})"
        )
    meta = json.loads(meta_path.read_text())
    return Path(meta["base_weights"]).stem, int(meta["train_seed"])


def package(
    detectors: list[Path],
    classifier: Path,
    out: Path,
    tag: str,
    registry_path: Path = REGISTRY_PATH,
    model_card: Path | None = None,
    base_url: str | None = None,
    licenses_dir: Path = REPO / "LICENSES",
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    seen = set()
    for src in detectors:
        arch, seed = detector_identity(src)
        if (arch, seed) in seen:
            raise ValueError(f"Two detectors for {arch} seed {seed}")
        seen.add((arch, seed))
        name = f"hbd_bird_detector_{tag}_{arch}_s{seed}.pt"
        set_single_class_name(src, out / name, "bird")
        entries.append(
            {
                "role": "detector",
                "file": name,
                "subdir": "YOLO",
                "architecture": arch,
                "seed": seed,
                "license": DETECTOR_LICENSE,
            }
        )
    cls_name = f"hbd_hummingbird_classifier_{tag}.pt"
    shutil.copy2(classifier, out / cls_name)
    entries.append(
        {
            "role": "classifier",
            "file": cls_name,
            "subdir": "",
            "license": CLASSIFIER_LICENSE,
        }
    )
    entries.sort(
        key=lambda e: (
            e["role"] != "detector",
            e.get("architecture") or "",
            e.get("seed") or 0,
        )
    )
    for e in entries:
        p = out / e["file"]
        e["sha256"], e["bytes"] = sha256_of(p), p.stat().st_size

    (out / "SHA256SUMS").write_text(
        "".join(f"{e['sha256']}  {e['file']}\n" for e in entries)
    )
    if model_card and model_card.exists():
        shutil.copy2(model_card, out / "MODEL_CARD.md")
    for spdx, fname in (("AGPL-3.0", "AGPL-3.0.txt"), ("MIT", "MIT.txt")):
        if (licenses_dir / fname).exists():
            shutil.copy2(licenses_dir / fname, out / f"LICENSE-{spdx}.txt")

    old = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    old_urls = {f["file"]: f.get("url") for f in old.get("files", [])}
    for e in entries:
        e["url"] = old_urls.get(e["file"])
    registry = {
        "release": tag,
        "base_url": base_url or old.get("base_url"),
        "files": entries,
    }
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")
    return registry


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--detectors", type=Path, nargs="+", required=True)
    ap.add_argument("--classifier", type=Path, required=True)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", type=Path, default=REPO / "dist" / "models")
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    ap.add_argument(
        "--model-card",
        type=Path,
        default=REPO / "docs" / "reference" / "model-card.md",
    )
    args = ap.parse_args(argv)
    reg = package(
        args.detectors,
        args.classifier,
        args.out,
        args.tag,
        args.registry,
        args.model_card,
        args.base_url,
    )
    print(json.dumps(reg, indent=2))


if __name__ == "__main__":
    main()
