"""EfficientNetV2-S hummingbird classifier (binary v1 or three-class v2) — inference and training."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from humming_bird_detection.config import resolve_device
from humming_bird_detection.project_paths import project_paths as _project_paths

logger = logging.getLogger(__name__)

# ImageNet channel-wise mean and std used to normalise EfficientNetV2-S inputs.
# These values match the statistics of the ImageNet-1K training set and must be
# consistent with the EfficientNet_V2_S_Weights.IMAGENET1K_V1 pretrained weights
# loaded below.  Changing them would shift the input distribution away from what
# the pretrained filters expect.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

_VAL_TRANSFORMS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ]
)


# Class sets.  Binary (release v1): one logit, sigmoid = P(hummingbird).
# Three-class (SPECS.md V5): softmax over the ImageFolder order of the
# training directories, stored in the checkpoint.
BINARY_CLASSES = ("hummingbird", "other")
THREE_CLASSES = ("hummingbird", "no_bird", "other_bird")
# Fixed column order of predict_proba(), whatever the model's own order.
PROBA_CLASSES = ("hummingbird", "other_bird", "no_bird")
CHECKPOINT_FORMAT = "hbd-classifier-v2"


def _build_model(n_outputs: int = 1, pretrained: bool = True) -> nn.Module:
    """Return EfficientNetV2-S with an *n_outputs* head (1 = binary logit)."""
    backbone = models.efficientnet_v2_s(
        weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
    )
    in_features = backbone.classifier[1].in_features
    backbone.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, n_outputs),
    )
    return backbone


def _read_checkpoint(path: Path, device: str) -> tuple[dict, tuple[str, ...]]:
    """Return (state_dict, classes) from a v1 (bare state_dict) or v2 checkpoint."""
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and obj.get("format") == CHECKPOINT_FORMAT:
        return obj["state_dict"], tuple(obj["classes"])
    n_out = obj["classifier.1.weight"].shape[0]
    if n_out != 1:
        raise ValueError(
            f"{path}: bare state_dict with {n_out} outputs; three-class "
            "checkpoints must carry their class names (format hbd-classifier-v2)"
        )
    return obj, BINARY_CLASSES


class HummingbirdClassifier:
    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        confidence_threshold: float = 0.5,
    ) -> None:
        """Load weights from model_path, or initialise from ImageNet backbone.

        Binary (v1) and three-class (v2) checkpoints both load; ``classes``
        tells which.  ``confidence_threshold`` applies to P(hummingbird) in
        both cases.
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.classes: tuple[str, ...] = BINARY_CLASSES
        state = None
        if model_path is not None:
            resolved = Path(model_path)
            if resolved.exists():
                state, self.classes = _read_checkpoint(resolved, device)
            else:
                logger.warning(
                    "model_path '%s' does not exist; using ImageNet-pretrained backbone",
                    resolved,
                )
        n_out = 1 if self.binary else len(self.classes)
        # A checkpoint replaces every weight, so skip the ImageNet download.
        self._model = _build_model(n_out, pretrained=state is None)
        if state is not None:
            self._model.load_state_dict(state)
            logger.info(
                "Loaded classifier weights from %s (classes: %s)",
                model_path,
                ", ".join(self.classes),
            )
        self._model.to(device)
        self._model.eval()

    @property
    def binary(self) -> bool:
        return tuple(self.classes) == BINARY_CLASSES

    def _batch(self, images: list[np.ndarray]) -> torch.Tensor:
        from PIL import Image as PILImage  # noqa: PLC0415

        tensors = []
        for bgr in images:
            rgb = bgr[:, :, ::-1].copy()
            pil = PILImage.fromarray(rgb.astype(np.uint8))
            tensors.append(_VAL_TRANSFORMS(pil))
        return torch.stack(tensors).to(self.device)

    def predict_proba(self, images: list[np.ndarray]) -> np.ndarray:
        """(N, 3) probabilities in PROBA_CLASSES order; binary models give NaN no_bird."""
        if not images:
            return np.zeros((0, 3))
        with torch.no_grad():
            out = self._model(self._batch(images))
        if self.binary:
            p = torch.sigmoid(out.squeeze(1)).cpu().numpy().astype(float)
            return np.stack([p, 1 - p, np.full_like(p, np.nan)], axis=1)
        probs = torch.softmax(out, dim=1).cpu().numpy().astype(float)
        idx = [self.classes.index(c) for c in PROBA_CLASSES]
        return probs[:, idx]

    def classify(self, images: list[np.ndarray]) -> list[dict]:
        """Per crop: class and the three probabilities.

        The class is ``hummingbird`` when P(hummingbird) >= the threshold,
        else the more probable of ``other_bird`` and ``no_bird``.
        """
        rows = []
        for p_hb, p_other, p_none in self.predict_proba(images):
            if p_hb >= self.confidence_threshold:
                cls = "hummingbird"
            elif np.isnan(p_none) or p_other >= p_none:
                cls = "other_bird"
            else:
                cls = "no_bird"
            rows.append(
                {
                    "class": cls,
                    "p_hummingbird": float(p_hb),
                    "p_other_bird": float(p_other),
                    "p_no_bird": None if np.isnan(p_none) else float(p_none),
                }
            )
        return rows

    def predict(self, images: list[np.ndarray]) -> list[tuple[int, float]]:
        """Classify 224×224 BGR uint8 arrays: (1 if hummingbird else 0, P(hummingbird))."""
        return [
            (1 if r["class"] == "hummingbird" else 0, r["p_hummingbird"])
            for r in self.classify(images)
        ]

    def train_model(
        self,
        train_dir: str | Path,
        val_dir: str | Path,
        epochs: int = 30,
        lr: float = 3e-4,
        batch_size: int = 32,
        output_path: str | Path | None = None,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
        wandb_run=None,
        num_workers: int = 0,
    ) -> dict:
        """Fine-tune the classifier on labelled crops.

        ``train_dir`` / ``val_dir`` hold ImageFolder sub-directories, either
        ``hummingbird/`` and ``other/`` (binary, one logit, BCE with
        ``pos_weight``) or ``hummingbird/``, ``other_bird/`` and ``no_bird/``
        (three classes, softmax, class-weighted cross-entropy).  The head is
        rebuilt to match; the backbone is kept.

        Training proceeds in two phases:
        - Phase 1 (epochs 1–5): backbone frozen, only the classification head
          is updated at the full learning rate.
        - Phase 2 (remaining epochs): all parameters unfrozen, LR reduced to
          ``lr / 10``, ``CosineAnnealingLR`` applied for smooth decay.

        If ``epochs`` ≤ 5 the backbone remains frozen for the entire run
        (Phase 2 never executes); a warning is logged in this case.

        ``num_workers`` is passed to both DataLoaders.  The default (0) ensures
        reproducible sample ordering by avoiding multiprocessing non-determinism;
        increase on multi-core machines for faster data loading.

        Early stopping monitors validation loss; the best checkpoint is saved
        at ``output_path`` (defaults to
        ``project_paths.models / "hummingbird_classifier.pt"``): a bare
        state_dict for binary models (release v1 format), a dict with the
        class names for three-class models.  Validation precision and recall
        are those of the hummingbird class under the decision rule of
        :meth:`classify` at threshold 0.5.

        Returns ``{"best_val_loss": float, "best_epoch": int}``.
        """
        train_dir = Path(train_dir)
        val_dir = Path(val_dir)
        save_path = (
            Path(output_path)
            if output_path is not None
            else (_project_paths.models / "hummingbird_classifier.pt")
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)

        _TRAIN_TRANSFORMS = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.1, 0.1),  # shift up to 10% of image dims
                    scale=(0.9, 1.1),  # zoom ±10%
                ),
                transforms.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.2),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
            ]
        )

        train_dataset = datasets.ImageFolder(
            str(train_dir), transform=_TRAIN_TRANSFORMS
        )
        val_dataset = datasets.ImageFolder(str(val_dir), transform=_VAL_TRANSFORMS)

        hb_idx = train_dataset.class_to_idx.get("hummingbird")
        if hb_idx is None:
            raise ValueError(
                "Expected a 'hummingbird' subdirectory inside train_dir; "
                f"found classes: {list(train_dataset.class_to_idx.keys())}"
            )
        found = tuple(train_dataset.classes)
        if found == THREE_CLASSES:
            multiclass = True
        elif set(found) == set(BINARY_CLASSES):
            multiclass = False
        else:
            raise ValueError(
                f"Classes {found} are neither {BINARY_CLASSES} nor {THREE_CLASSES}"
            )
        if tuple(val_dataset.classes) != found:
            raise ValueError(
                f"val classes {val_dataset.classes} differ from train classes {found}"
            )

        counts = np.bincount(
            [lbl for _, lbl in train_dataset.samples], minlength=len(found)
        )
        if (counts == 0).any():
            raise ValueError(
                "Training set must contain every class; counts per class: "
                + ", ".join(f"{c}={n}" for c, n in zip(found, counts))
            )

        # Rebuild the head for the class set, keeping the backbone.
        in_features = self._model.classifier[1].in_features
        n_out = len(found) if multiclass else 1
        if self._model.classifier[1].out_features != n_out:
            self._model.classifier[1] = nn.Linear(in_features, n_out)
        self.classes = found if multiclass else BINARY_CLASSES
        self._model.to(self.device)

        if multiclass:
            weights = counts.sum() / (len(found) * counts)
            criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(weights, dtype=torch.float32).to(self.device)
            )
            logger.info(
                "Training set: %s  →  class weights %s",
                dict(zip(found, counts.tolist())),
                np.round(weights, 3).tolist(),
            )
        else:
            n_positive = int(counts[hb_idx])
            n_negative = int(counts.sum()) - n_positive
            pos_weight = torch.tensor(
                [n_negative / n_positive], dtype=torch.float32
            ).to(self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            logger.info(
                "Training set: %d hummingbird, %d other  →  pos_weight=%.3f",
                n_positive,
                n_negative,
                pos_weight.item(),
            )

        def _loss_and_hb(logits, folder_labels):
            """Loss, predicted-hummingbird mask, true-hummingbird mask."""
            if multiclass:
                targets = folder_labels.to(self.device)
                loss = criterion(logits, targets)
                p_hb = torch.softmax(logits, dim=1)[:, hb_idx]
                pred_cls = logits.argmax(dim=1)
                correct = pred_cls.eq(targets)
            else:
                targets = folder_labels.eq(hb_idx).float().to(self.device)
                logits = logits.squeeze(1)
                loss = criterion(logits, targets)
                p_hb = torch.sigmoid(logits)
                correct = (p_hb >= 0.5).eq(targets.bool())
            true_hb = folder_labels.to(self.device).eq(hb_idx)
            return loss, p_hb >= 0.5, true_hb, correct

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )

        head_freeze_epochs = min(5, epochs)
        if epochs <= head_freeze_epochs:
            logger.warning(
                "epochs=%d ≤ head_freeze_epochs=%d: the backbone will remain frozen "
                "for the entire training run and Phase 2 (full fine-tuning) will "
                "never execute. Set epochs > %d to enable backbone fine-tuning.",
                epochs,
                head_freeze_epochs,
                head_freeze_epochs,
            )

        # --- Phase 1: head-only ---
        for param in self._model.features.parameters():
            param.requires_grad = False
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self._model.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0
        best_state: dict = copy.deepcopy(self._model.state_dict())

        def _save(state: dict) -> None:
            if multiclass:
                torch.save(
                    {
                        "format": CHECKPOINT_FORMAT,
                        "classes": list(found),
                        "state_dict": state,
                    },
                    save_path,
                )
            else:
                torch.save(state, save_path)

        for epoch in range(1, epochs + 1):
            if epoch == head_freeze_epochs + 1:
                for param in self._model.parameters():
                    param.requires_grad = True
                optimizer = torch.optim.AdamW(
                    self._model.parameters(),
                    lr=lr / 10,
                    weight_decay=weight_decay,
                )
                remaining = epochs - head_freeze_epochs
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=remaining,
                    eta_min=1e-6,
                )
                logger.info("Epoch %d: unfreezing backbone, lr=%.2e", epoch, lr / 10)

            # --- train ---
            self._model.train()
            train_loss = 0.0
            train_correct = 0
            for images, folder_labels in train_loader:
                images = images.to(self.device)
                optimizer.zero_grad()
                loss, _, _, correct = _loss_and_hb(self._model(images), folder_labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(images)
                train_correct += int(correct.sum().item())
            train_loss /= len(train_dataset)
            train_acc = train_correct / len(train_dataset)

            if epoch > head_freeze_epochs:
                scheduler.step()  # type: ignore[possibly-undefined]
            current_lr = optimizer.param_groups[0]["lr"]

            # --- validate ---
            self._model.eval()
            val_loss = 0.0
            n_correct = tp = fp = fn = 0
            with torch.no_grad():
                for images, folder_labels in val_loader:
                    images = images.to(self.device)
                    loss, pred_hb, true_hb, correct = _loss_and_hb(
                        self._model(images), folder_labels
                    )
                    val_loss += loss.item() * len(images)
                    n_correct += int(correct.sum().item())
                    tp += int((pred_hb & true_hb).sum().item())
                    fp += int((pred_hb & ~true_hb).sum().item())
                    fn += int((~pred_hb & true_hb).sum().item())
            val_loss /= len(val_dataset)
            val_acc = n_correct / len(val_dataset)
            val_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            val_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            val_f1 = (
                2 * val_prec * val_rec / (val_prec + val_rec)
                if (val_prec + val_rec) > 0
                else 0.0
            )

            is_best = val_loss < best_val_loss

            logger.info(
                "Epoch %d/%d  lr=%.2e  train_loss=%.4f  train_acc=%.3f"
                "  val_loss=%.4f  val_acc=%.3f  val_prec=%.3f"
                "  val_rec=%.3f  val_f1=%.3f%s",
                epoch,
                epochs,
                current_lr,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                val_prec,
                val_rec,
                val_f1,
                "  ← best" if is_best else "",
            )

            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": train_loss,
                        "train/accuracy": train_acc,
                        "train/lr": current_lr,
                        "val/loss": val_loss,
                        "val/accuracy": val_acc,
                        "val/precision": val_prec,
                        "val/recall": val_rec,
                        "val/f1": val_f1,
                        "val/is_best": is_best,
                    },
                    step=epoch,
                )

            if is_best:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                best_state = copy.deepcopy(self._model.state_dict())
                _save(best_state)
                logger.info("  → New best — checkpoint saved to %s", save_path)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(
                        "Early stopping at epoch %d (no improvement for %d epochs)",
                        epoch,
                        early_stopping_patience,
                    )
                    break

        self._model.load_state_dict(best_state)
        self._model.eval()
        logger.info(
            "Training complete — best_val_loss=%.4f at epoch %d",
            best_val_loss,
            best_epoch,
        )
        return {"best_val_loss": best_val_loss, "best_epoch": best_epoch}


def classifier_path(cfg: dict) -> Path:
    """Weight file named by ``classifier.model``: a name in models/ or a path."""
    return _project_paths.models / cfg["classifier"]["model"]


def build_classifier(cfg: dict) -> HummingbirdClassifier:
    """Instantiate HummingbirdClassifier from a pipeline config dict."""
    from humming_bird_detection.models.registry import require  # noqa: PLC0415

    cls_cfg = cfg["classifier"]
    # The pipeline must never run an untrained classifier: HummingbirdClassifier
    # falls back to ImageNet weights when the file is absent (for training).
    model_path = require(classifier_path(cfg), "classifier")
    return HummingbirdClassifier(
        model_path=model_path,
        device=resolve_device(cls_cfg.get("device")),
        confidence_threshold=cls_cfg["confidence_threshold"],
    )
