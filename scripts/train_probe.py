"""Linear three-class probe on frozen foundation-model features (SPECS.md V7).

Benchmark for the fine-tuned EfficientNetV2-S: a general-purpose image model
stays frozen, and only a linear layer learns hummingbird / no_bird /
other_bird from the crops of ``prepare_classifier_data.py``.  Such features
often transfer better to images unlike the training set (new cameras, other
species), which is where the v1 classifier failed.

Backbones (``--backbone``):

``dinov2_vits14`` / ``dinov2_vitb14`` / ``dinov2_vitl14``
    DINOv2 via ``torch.hub`` (``facebookresearch/dinov2``; downloads once).
``bioclip``
    BioCLIP image encoder via ``open_clip`` (``hf-hub:imageomics/bioclip``);
    needs ``pip install open_clip_torch``.
``tiny``
    a small random CNN, for tests only.

Steps: extract features of every crop once (cached as ``features_<split>.npz``
in ``--out``), then train the linear head with class-weighted cross-entropy
and AdamW, keeping the epoch with the lowest validation loss.

Output (``--out``)::

    head.pt          {"format": "hbd-probe-v1", "backbone", "classes", "state_dict"}
    metrics.json     validation accuracy, confusion matrix, hummingbird
                     precision/recall at P(hummingbird) >= 0.5, per epoch loss

Usage::

    python scripts/train_probe.py --data data/processed/classifier_v2 \\
        --backbone dinov2_vitb14 --out models/probes/dinov2_vitb14
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CLASSES = ("hummingbird", "no_bird", "other_bird")  # ImageFolder order
FORMAT = "hbd-probe-v1"
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


class _Tiny(nn.Module):
    """Random CNN feature extractor (tests only)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=4),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


def load_backbone(name: str, device: str):
    """Return (feature function images->tensor, torchvision transform)."""
    from torchvision import transforms  # noqa: PLC0415

    if name == "tiny":
        torch.manual_seed(0)
        model = _Tiny().to(device).eval()
        tf = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
        return model, tf
    if name.startswith("dinov2_"):
        model = torch.hub.load("facebookresearch/dinov2", name).to(device).eval()
        tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(_MEAN, _STD),
            ]
        )
        return model, tf
    if name == "bioclip":
        import open_clip  # noqa: PLC0415

        model, _, preprocess = open_clip.create_model_and_transforms(
            "hf-hub:imageomics/bioclip"
        )
        model = model.to(device).eval()

        class _Enc(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m.encode_image(x)

        return _Enc(model), preprocess
    raise ValueError(f"Unknown backbone {name!r}")


def extract(
    model, tf, folder: Path, device: str, batch: int
) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of an ImageFolder directory."""
    from torch.utils.data import DataLoader  # noqa: PLC0415
    from torchvision import datasets  # noqa: PLC0415

    ds = datasets.ImageFolder(str(folder), transform=tf)
    if tuple(ds.classes) != CLASSES:
        raise ValueError(f"{folder}: classes {ds.classes}, expected {CLASSES}")
    feats, labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=batch, shuffle=False):
            f = model(x.to(device))
            feats.append(f.float().cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def _features(args, model, tf, split: str):
    cache = args.out / f"features_{split}.npz"
    if cache.exists() and not args.refresh:
        z = np.load(cache)
        return z["x"], z["y"]
    x, y = extract(model, tf, args.data / split, args.device, args.batch_size)
    np.savez_compressed(cache, x=x, y=y)
    return x, y


def train_head(
    xtr: np.ndarray,
    ytr: np.ndarray,
    xva: np.ndarray,
    yva: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> tuple[nn.Module, dict]:
    """Standardise features, fit a linear layer; return (head, metrics)."""
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    head = nn.Sequential(nn.Linear(xtr.shape[1], len(CLASSES)))
    norm = {
        "mean": torch.tensor(mu, dtype=torch.float32),
        "std": torch.tensor(sd, dtype=torch.float32),
    }
    xt = (torch.tensor(xtr, dtype=torch.float32) - norm["mean"]) / norm["std"]
    xv = (torch.tensor(xva, dtype=torch.float32) - norm["mean"]) / norm["std"]
    yt, yv = torch.tensor(ytr), torch.tensor(yva)
    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    w = torch.tensor(
        counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32
    )
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, history = float("inf"), None, []
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            loss = loss_fn(head(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vl = float(loss_fn(head(xv), yv))
        history.append(vl)
        if vl < best:
            best, best_state, best_ep = (
                vl,
                {k: v.clone() for k, v in head.state_dict().items()},
                ep,
            )
    head.load_state_dict(best_state)
    with torch.no_grad():
        prob = torch.softmax(head(xv), dim=1).numpy()
    hb = CLASSES.index("hummingbird")
    pred_hb = prob[:, hb] >= 0.5
    true_hb = yva == hb
    pred = prob.argmax(1)
    pred[pred_hb] = hb
    tp = int((pred_hb & true_hb).sum())
    fp = int((pred_hb & ~true_hb).sum())
    fn = int((~pred_hb & true_hb).sum())
    conf = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(yva, pred):
        conf[t, p] += 1
    metrics = {
        "best_epoch": best_ep,
        "best_val_loss": best,
        "val_accuracy": float((pred == yva).mean()),
        "hummingbird_precision": tp / (tp + fp) if tp + fp else float("nan"),
        "hummingbird_recall": tp / (tp + fn) if tp + fn else float("nan"),
        "confusion": {"classes": list(CLASSES), "rows_true_cols_pred": conf.tolist()},
        "val_loss_history": history,
    }
    head.norm = norm  # type: ignore[attr-defined]
    return head, metrics


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--data", type=Path, required=True, help="dir with train/ and val/"
    )
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    model, tf = load_backbone(args.backbone, args.device)
    xtr, ytr = _features(args, model, tf, "train")
    xva, yva = _features(args, model, tf, "val")
    head, metrics = train_head(
        xtr, ytr, xva, yva, args.epochs, args.lr, args.weight_decay, args.seed
    )
    torch.save(
        {
            "format": FORMAT,
            "backbone": args.backbone,
            "classes": list(CLASSES),
            "state_dict": head.state_dict(),
            "feature_mean": head.norm["mean"],
            "feature_std": head.norm["std"],
        },
        args.out / "head.pt",
    )
    metrics["backbone"] = args.backbone
    metrics["n_train"], metrics["n_val"] = int(len(ytr)), int(len(yva))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        json.dumps(
            {
                k: metrics[k]
                for k in (
                    "backbone",
                    "val_accuracy",
                    "hummingbird_precision",
                    "hummingbird_recall",
                )
            },
            indent=2,
        )
    )
    return metrics


if __name__ == "__main__":
    main()
