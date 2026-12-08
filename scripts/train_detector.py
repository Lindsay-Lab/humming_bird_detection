"""Fine-tune a COCO-pretrained YOLO model as a 1-class bird detector (SPECS.md F7).

Reads the dataset written by ``prepare_detection_data.py`` and fine-tunes from
COCO weights at 640 px (the input size the pipeline uses).  The augmentation
departs from the Ultralytics defaults only where the camera geometry demands:
no vertical flips (birds do not appear upside down at a feeder) and a reduced
scale jitter range (near-camera birds already fill much of the frame).

On completion the best weights are copied to
``models/YOLO/bird_detector_<model>_s<seed>_<timestamp>.pt`` with a metadata
JSON beside them: dataset manifest hash, split seed, training seed, git
commit, hyperparameters and validation metrics.  Set the pipeline's
``detector.model`` to that file and ``detector.bird_class_id`` to 0.

Compute nodes are often offline: pass ``--weights`` as a local file
(``models/YOLO/yolo11m.pt``).  wandb logging is on when WANDB_API_KEY is set.

Usage::

    python scripts/train_detector.py \\
        --data data/processed/detection_v4/dataset.yaml \\
        --weights models/YOLO/yolo11m.pt --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def train_kwargs(args: argparse.Namespace, run_name: str) -> dict:
    """Ultralytics ``model.train`` arguments; kept separate so tests can inspect them."""
    return {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "seed": args.seed,
        "deterministic": True,
        "workers": args.workers,
        "device": args.device,
        "project": args.wandb_project,  # relative: saved under runs_dir/detect/
        "name": run_name,
        "exist_ok": False,
        "cache": args.cache,
        "single_cls": True,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "cos_lr": True,
        "close_mosaic": 10,
        "flipud": 0.0,
        "fliplr": 0.5,
        "scale": 0.3,
        "degrees": 0.0,
        "plots": True,
        "verbose": True,
    }


def write_artifacts(
    args, best: Path, metrics: dict, run_dir: Path, stamp: str
) -> Path:
    """Copy best weights to models/YOLO with a metadata JSON; return the weight path."""
    data_dir = Path(args.data).resolve().parent
    summary_path = data_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    stem = f"bird_detector_{Path(args.weights).stem}_s{args.seed}_{stamp}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / f"{stem}.pt"
    try:
        from humming_bird_detection.models.registry import (
            set_single_class_name,
        )  # noqa: PLC0415

        set_single_class_name(best, dest, "bird")  # Ultralytics calls it 'item'
    except Exception:  # not an Ultralytics checkpoint (tests) — copy as is
        shutil.copy2(best, dest)
    meta = {
        "weights": dest.name,
        "base_weights": Path(args.weights).name,
        "created": stamp,
        "git_commit": _git_commit(),
        "class_names": {0: "bird"},
        "pipeline_config": {
            "model": dest.name,
            "bird_class_id": 0,
            "imgsz": args.imgsz,
        },
        "dataset": {
            "yaml": str(Path(args.data).resolve()),
            "manifest_sha256": summary.get("manifest_sha256"),
            "split_seed": summary.get("params", {}).get("seed"),
            "per_split": summary.get("per_split"),
        },
        "train_seed": args.seed,
        "hyperparameters": train_kwargs(args, run_dir.name),
        "val_metrics": metrics,
        "run_dir": str(run_dir),
    }
    (args.out_dir / f"{stem}_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str)
    )
    return dest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True, help="dataset.yaml")
    ap.add_argument(
        "--weights", type=Path, required=True, help="COCO weights, local file"
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cache", default="ram", help="ram, disk, or false")
    ap.add_argument(
        "--runs-dir",
        type=Path,
        default=REPO / "models" / "YOLO" / "runs",
        help="Ultralytics runs_dir; runs land in <runs-dir>/detect/<wandb-project>/",
    )
    ap.add_argument("--out-dir", type=Path, default=REPO / "models" / "YOLO")
    ap.add_argument(
        "--wandb-project",
        default="hummingbird-detector",
        help="Ultralytics project name: the wandb project and the run subdirectory",
    )
    args = ap.parse_args(argv)
    if str(args.cache).lower() == "false":
        args.cache = False
    if not args.weights.exists():
        ap.error(
            f"--weights {args.weights} not found (compute nodes cannot download it)"
        )
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from ultralytics import YOLO, settings  # noqa: PLC0415

    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    names = yaml.safe_load(Path(args.data).read_text()).get("names")
    if (list(names.values()) if isinstance(names, dict) else names) != ["bird"]:
        raise SystemExit(f"Expected a 1-class 'bird' dataset, got names={names}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{Path(args.weights).stem}_s{args.seed}_{stamp}"
    # Ultralytics names the wandb project after `project`, so `project` stays a
    # plain name and the run location comes from runs_dir.  The settings file is
    # global (~/.config/Ultralytics), so the previous values are restored.
    saved = {k: settings.get(k) for k in ("wandb", "runs_dir")}
    settings.update({"wandb": use_wandb, "runs_dir": str(args.runs_dir.resolve())})
    try:
        model = YOLO(str(args.weights))
        model.train(**train_kwargs(args, run_name))
        run_dir = Path(model.trainer.save_dir)
        best = run_dir / "weights" / "best.pt"
        val = YOLO(str(best)).val(
            data=str(args.data),
            imgsz=args.imgsz,
            split="val",
            device=args.device,
            plots=False,
            project=args.wandb_project,
            name=f"{run_name}_val",
        )
    finally:
        settings.update(saved)
    metrics = {
        "precision": float(val.box.mp),
        "recall": float(val.box.mr),
        "mAP50": float(val.box.map50),
        "mAP50-95": float(val.box.map),
    }
    dest = write_artifacts(args, best, metrics, run_dir, stamp)
    print(json.dumps({"weights": str(dest), **metrics}, indent=2))


if __name__ == "__main__":
    main()
