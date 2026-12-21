"""Tests for humming_bird_detection.models.classifier."""

from __future__ import annotations

import numpy as np
import pytest

from unittest.mock import MagicMock, patch

from humming_bird_detection.models.classifier import (
    HummingbirdClassifier,
    build_classifier,
)


@pytest.fixture(scope="module")
def classifier():
    """Classifier with no saved weights — uses ImageNet backbone."""
    return HummingbirdClassifier(model_path=None, device="cpu")


def _random_images(n: int = 3) -> list[np.ndarray]:
    return [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(n)]


def test_model_loads_without_weights():
    # Should not raise even when model_path is None
    clf = HummingbirdClassifier(model_path=None)
    assert clf is not None


def test_predict_output_length(classifier):
    images = _random_images(3)
    results = classifier.predict(images)
    assert len(results) == 3


def test_predict_confidence_range(classifier):
    results = classifier.predict(_random_images(4))
    for _, conf in results:
        assert 0.0 <= conf <= 1.0


def test_predict_label_binary(classifier):
    results = classifier.predict(_random_images(4))
    for label, _ in results:
        assert label in {0, 1}


# ---------------------------------------------------------------------------
# train_model() tests — use tiny synthetic datasets (no real images required)
# ---------------------------------------------------------------------------

from PIL import Image  # noqa: E402


def _make_tiny_dataset(base: "pathlib.Path") -> tuple["pathlib.Path", "pathlib.Path"]:
    """Create minimal ImageFolder-compatible train/val directories."""
    import pathlib

    for split in ("train", "val"):
        for cls in ("hummingbird", "other"):
            d = base / split / cls
            d.mkdir(parents=True)
            for i in range(2):
                img = Image.fromarray(
                    np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                )
                img.save(d / f"{cls}_{i}.jpg")
    return base / "train", base / "val"


def test_train_model_returns_result_dict(tmp_path):
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    result = clf.train_model(
        train_dir,
        val_dir,
        epochs=1,
        batch_size=4,
        output_path=tmp_path / "ckpt.pt",
        early_stopping_patience=2,
    )
    assert "best_val_loss" in result
    assert "best_epoch" in result
    assert isinstance(result["best_val_loss"], float)
    assert isinstance(result["best_epoch"], int)


def test_train_model_saves_checkpoint(tmp_path):
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    ckpt = tmp_path / "ckpt.pt"
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    clf.train_model(train_dir, val_dir, epochs=1, output_path=ckpt)
    assert ckpt.exists()


def test_train_model_checkpoint_loadable(tmp_path):
    """Saved state_dict must be loadable by a fresh HummingbirdClassifier.__init__."""
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    ckpt = tmp_path / "ckpt.pt"
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    clf.train_model(train_dir, val_dir, epochs=1, output_path=ckpt)

    # Load into a new instance — should not raise
    clf2 = HummingbirdClassifier(model_path=ckpt, device="cpu")
    results = clf2.predict(_random_images(2))
    assert len(results) == 2


def test_train_model_early_stopping_no_error(tmp_path):
    """Early stopping with patience=1 must terminate without raising."""
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    result = clf.train_model(
        train_dir,
        val_dir,
        epochs=10,
        batch_size=4,
        output_path=tmp_path / "ckpt.pt",
        early_stopping_patience=1,
    )
    # Must have stopped early (epoch <= 10) and returned valid dict
    assert result["best_epoch"] >= 1
    assert result["best_val_loss"] >= 0.0


def test_nonexistent_model_path_logs_warning(tmp_path, caplog):
    """A non-existent model_path should log a warning instead of raising."""
    import logging

    with caplog.at_level(logging.WARNING):
        clf = HummingbirdClassifier(
            model_path=tmp_path / "does_not_exist.pt", device="cpu"
        )
    assert clf is not None
    assert any("does not exist" in r.message for r in caplog.records)


def test_train_model_raises_on_missing_hummingbird_class(tmp_path):
    """train_model must raise ValueError when no 'hummingbird' subdir is present."""
    for split in ("train", "val"):
        for cls in ("robin", "sparrow"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            for i in range(2):
                img = Image.fromarray(
                    np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                )
                img.save(d / f"{cls}_{i}.jpg")
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    with pytest.raises(ValueError, match="hummingbird"):
        clf.train_model(tmp_path / "train", tmp_path / "val", epochs=1)


def test_train_model_only_one_class_raises(tmp_path):
    """train_model must raise ValueError when only one class has samples."""
    for split in ("train", "val"):
        d = tmp_path / split / "hummingbird"
        d.mkdir(parents=True)
        # 'other' directory exists but is empty
        (tmp_path / split / "other").mkdir(parents=True)
        for i in range(2):
            img = Image.fromarray(
                np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
            )
            img.save(d / f"hb_{i}.jpg")
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    with pytest.raises(Exception):  # ValueError or ImageFolder error
        clf.train_model(tmp_path / "train", tmp_path / "val", epochs=1)


def test_build_classifier_factory():
    """build_classifier() constructs a HummingbirdClassifier from a config dict."""
    cfg = {
        "classifier": {
            "model": "hummingbird_classifier.pt",
            "confidence_threshold": 0.7,
        }
    }
    # model_path won't exist on disk; __init__ handles that with a warning
    clf = build_classifier(cfg)
    assert isinstance(clf, HummingbirdClassifier)
    assert clf.confidence_threshold == 0.7


def test_train_model_with_wandb_run(tmp_path):
    """wandb_run.log() is called once per epoch when wandb_run is provided."""
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    mock_wandb = MagicMock()
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    clf.train_model(
        train_dir,
        val_dir,
        epochs=1,
        output_path=tmp_path / "ckpt.pt",
        wandb_run=mock_wandb,
    )
    assert mock_wandb.log.called


def test_train_model_phase2_scheduler_step(tmp_path):
    """Running >5 epochs triggers Phase 2 (backbone unfreeze) and scheduler.step."""
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    result = clf.train_model(
        train_dir,
        val_dir,
        epochs=7,
        output_path=tmp_path / "ckpt.pt",
        early_stopping_patience=10,
    )
    assert result["best_epoch"] >= 1


def test_build_classifier_resolves_device():
    """build_classifier() passes the resolved classifier.device to the model."""
    cfg = {
        "classifier": {
            "model": "hummingbird_classifier.pt",
            "confidence_threshold": 0.5,
            "device": "auto",
        }
    }
    with patch(
        "humming_bird_detection.models.classifier.resolve_device",
        return_value="cpu",
    ) as mock_resolve:
        clf = build_classifier(cfg)
    mock_resolve.assert_called_once_with("auto")
    assert clf.device == "cpu"


# ---------------------------------------------------------------------------
# Three-class classifier (SPECS.md V5)
# ---------------------------------------------------------------------------

import torch  # noqa: E402

from humming_bird_detection.models.classifier import (  # noqa: E402
    CHECKPOINT_FORMAT,
    THREE_CLASSES,
)


def _make_three_class_dataset(base):
    for split in ("train", "val"):
        for i, cls in enumerate(THREE_CLASSES):
            d = base / split / cls
            d.mkdir(parents=True)
            for j in range(3):
                arr = np.full((32, 32, 3), 60 * i + 10 * j, dtype=np.uint8)
                Image.fromarray(arr).save(d / f"{cls}_{j}.jpg")
    return base / "train", base / "val"


def test_three_class_training_roundtrip(tmp_path):
    train_dir, val_dir = _make_three_class_dataset(tmp_path)
    ckpt = tmp_path / "ckpt.pt"
    clf = HummingbirdClassifier(model_path=None, device="cpu")
    clf.train_model(train_dir, val_dir, epochs=1, batch_size=4, output_path=ckpt)
    assert clf.classes == THREE_CLASSES
    saved = torch.load(ckpt, weights_only=True)
    assert saved["format"] == CHECKPOINT_FORMAT
    assert tuple(saved["classes"]) == THREE_CLASSES

    clf2 = HummingbirdClassifier(model_path=ckpt, device="cpu")
    assert clf2.classes == THREE_CLASSES and not clf2.binary
    proba = clf2.predict_proba(_random_images(2))
    assert proba.shape == (2, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    rows = clf2.classify(_random_images(2))
    assert {r["class"] for r in rows} <= set(THREE_CLASSES) | {"other_bird"}
    assert all(r["p_no_bird"] is not None for r in rows)


def test_v1_binary_checkpoint_still_loads(tmp_path):
    train_dir, val_dir = _make_tiny_dataset(tmp_path)
    ckpt = tmp_path / "v1.pt"
    HummingbirdClassifier(model_path=None).train_model(
        train_dir, val_dir, epochs=1, output_path=ckpt
    )
    state = torch.load(ckpt, weights_only=True)
    assert "classifier.1.weight" in state  # bare state_dict, v1 format
    clf = HummingbirdClassifier(model_path=ckpt)
    assert clf.binary
    proba = clf.predict_proba(_random_images(3))
    assert np.isnan(proba[:, 2]).all()
    assert np.allclose(proba[:, 0] + proba[:, 1], 1.0)
    assert all(r["p_no_bird"] is None for r in clf.classify(_random_images(1)))


@pytest.mark.parametrize(
    "proba,threshold,expected",
    [
        ([0.6, 0.3, 0.1], 0.5, "hummingbird"),
        ([0.4, 0.5, 0.1], 0.5, "other_bird"),
        ([0.4, 0.1, 0.5], 0.5, "no_bird"),
        ([0.45, 0.1, 0.45], 0.4, "hummingbird"),  # threshold, not argmax
        ([0.6, 0.3, 0.1], 0.7, "other_bird"),
    ],
)
def test_classify_decision_rule(proba, threshold, expected):
    clf = HummingbirdClassifier.__new__(HummingbirdClassifier)
    clf.confidence_threshold = threshold
    with patch.object(
        HummingbirdClassifier, "predict_proba", return_value=np.array([proba])
    ):
        assert clf.classify([None])[0]["class"] == expected
        assert clf.predict([None])[0][0] == (1 if expected == "hummingbird" else 0)


def test_train_rejects_unknown_class_set(tmp_path):
    for split in ("train", "val"):
        for cls in ("hummingbird", "other", "no_bird"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(d / "a.jpg")
    with pytest.raises(ValueError, match="neither"):
        HummingbirdClassifier().train_model(
            tmp_path / "train", tmp_path / "val", epochs=1
        )


_V2 = __import__("pathlib").Path(__file__).resolve().parents[1] / "models"


@pytest.mark.skipif(
    not (_V2 / "hbd_hummingbird_classifier_v2.pt").exists(),
    reason="three-class v2 weights not present (SPECS.md V6)",
)
def test_v2_weights_reject_background_patches():
    """Regression for the v1 failure: >= 95 % of background patches are not hummingbirds."""
    rng = np.random.default_rng(0)
    clf = HummingbirdClassifier(model_path=_V2 / "hbd_hummingbird_classifier_v2.pt")
    # Smooth synthetic backgrounds: lawn green, wall white, shadow dark, glass grey.
    colours = [(40, 120, 60), (225, 225, 215), (30, 35, 30), (150, 150, 160)]
    patches = []
    for c in colours:
        for _ in range(25):
            base = np.array(c, dtype=float)[None, None, ::-1]
            noise = rng.normal(0, 12, (224, 224, 3))
            patches.append(np.clip(base + noise, 0, 255).astype(np.uint8))
    p_hb = clf.predict_proba(patches)[:, 0]
    assert (p_hb < 0.5).mean() >= 0.95
