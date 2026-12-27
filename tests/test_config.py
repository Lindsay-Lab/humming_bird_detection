"""Tests for humming_bird_detection.config."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import pytest

from humming_bird_detection.config import load_config, resolve_device


def _write_yaml(path: Path, text: str) -> None:
    path.write_text(dedent(text))


_MINIMAL_YAML = """\
    image:
      margin_px: 272
    detector:
      model: yolo11n.pt
      bird_class_id: 14
      confidence_threshold: 0.3
    classifier:
      model: hummingbird_classifier.pt
      image_size: 224
      confidence_threshold: 0.5
    preprocessing:
      pad_fraction: 0.10
"""


def test_load_config_returns_dict(tmp_path):
    cfg_file = tmp_path / "pipeline.yaml"
    _write_yaml(cfg_file, _MINIMAL_YAML)
    cfg = load_config(cfg_file)
    assert isinstance(cfg, dict)


def test_load_config_correct_values(tmp_path):
    cfg_file = tmp_path / "pipeline.yaml"
    _write_yaml(cfg_file, _MINIMAL_YAML)
    cfg = load_config(cfg_file)
    assert cfg["image"]["margin_px"] == 272
    assert cfg["detector"]["confidence_threshold"] == pytest.approx(0.3)
    assert cfg["classifier"]["image_size"] == 224
    assert cfg["preprocessing"]["pad_fraction"] == pytest.approx(0.10)


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="pipeline.yaml"):
        load_config(tmp_path / "nonexistent.yaml")


def test_load_config_missing_section_raises(tmp_path):
    cfg_file = tmp_path / "pipeline.yaml"
    _write_yaml(
        cfg_file,
        """\
        image:
          margin_px: 272
        detector:
          model: yolo11n.pt
          bird_class_id: 14
          confidence_threshold: 0.3
        classifier:
          model: hummingbird_classifier.pt
          image_size: 224
          confidence_threshold: 0.5
        """,
    )  # missing 'preprocessing' section
    with pytest.raises(KeyError, match="preprocessing"):
        load_config(cfg_file)


def test_load_config_missing_key_raises(tmp_path):
    cfg_file = tmp_path / "pipeline.yaml"
    _write_yaml(
        cfg_file,
        """\
        image:
          margin_px: 272
        detector:
          model: yolo11n.pt
          confidence_threshold: 0.3
        classifier:
          model: hummingbird_classifier.pt
          image_size: 224
          confidence_threshold: 0.5
        preprocessing:
          pad_fraction: 0.10
        """,
    )  # missing detector.bird_class_id
    with pytest.raises(KeyError, match="bird_class_id"):
        load_config(cfg_file)


def test_load_config_extra_keys_allowed(tmp_path):
    """Extra keys in the YAML must not raise — future-proofing."""
    cfg_file = tmp_path / "pipeline.yaml"
    _write_yaml(
        cfg_file,
        """\
        image:
          margin_px: 272
        detector:
          model: yolo11n.pt
          bird_class_id: 14
          confidence_threshold: 0.3
        classifier:
          model: hummingbird_classifier.pt
          image_size: 224
          confidence_threshold: 0.5
        preprocessing:
          pad_fraction: 0.10
        experimental:
          new_feature: true
        """,
    )
    cfg = load_config(cfg_file)
    assert cfg["experimental"]["new_feature"] is True


# ---------------------------------------------------------------------------
# resolve_device
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
@pytest.mark.parametrize("requested", [None, "auto", "AUTO"])
def test_resolve_device_auto(requested, cuda, mps, expected):
    """auto/None picks the first available of CUDA, MPS, CPU."""
    with (
        patch("torch.cuda.is_available", return_value=cuda),
        patch("torch.backends.mps.is_available", return_value=mps),
    ):
        assert resolve_device(requested) == expected


@pytest.mark.parametrize("requested", ["cpu", "cuda", "cuda:1"])
def test_resolve_device_explicit_passthrough(requested):
    """An explicit, available device is returned unchanged."""
    with patch("torch.cuda.is_available", return_value=True):
        assert resolve_device(requested) == requested


@pytest.mark.parametrize("requested", ["cuda", "cuda:0"])
def test_resolve_device_unavailable_cuda_raises(requested):
    """An explicit CUDA request without CUDA fails instead of falling back."""
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(ValueError, match="CUDA is not available"):
            resolve_device(requested)


def test_resolve_device_unavailable_mps_raises():
    """An explicit MPS request without MPS fails instead of falling back."""
    with patch("torch.backends.mps.is_available", return_value=False):
        with pytest.raises(ValueError, match="MPS is not available"):
            resolve_device("mps")


def test_shipped_pipeline_config_uses_released_detector():
    """The shipped pipeline.yaml runs the released 1-class detector without SAHI."""
    cfg = load_config()
    det = cfg["detector"]
    assert det["architecture"] == "yolo11m" and det["num_seeds"] == 3
    assert det.get("model") is None and det["bird_class_id"] == 0
    assert det["imgsz"] == 640
    assert det.get("slice_grid") is None and det.get("slice_size") is None
    assert cfg["metadata"]["ocr_all_photos"] is True


def test_detector_needs_architecture_or_model(tmp_path):
    p = tmp_path / "pipeline.yaml"
    _write_yaml(
        p,
        """\
        image:
          margin_px: 272
        detector:
          bird_class_id: 0
          confidence_threshold: 0.2
        classifier:
          model: c.pt
          image_size: 224
          confidence_threshold: 0.5
        preprocessing:
          pad_fraction: 0.10
        """,
    )
    with pytest.raises(KeyError, match="architecture"):
        load_config(p)
    p.write_text(
        p.read_text().replace(
            "bird_class_id: 0",
            "bird_class_id: 0\n  architecture: yolo11m\n  num_seeds: 0",
        )
    )
    with pytest.raises(ValueError, match="num_seeds"):
        load_config(p)


def test_detector_model_list_must_hold_names(tmp_path):
    p = tmp_path / "pipeline.yaml"
    p.write_text(
        "image: {margin_px: 272}\n"
        "detector: {bird_class_id: 0, confidence_threshold: 0.25, model: [a.pt, '']}\n"
        "classifier: {model: c.pt, image_size: 224, confidence_threshold: 0.5}\n"
        "preprocessing: {pad_fraction: 0.1}\n"
    )
    with pytest.raises(ValueError, match="detector.model"):
        load_config(p)
    p.write_text(p.read_text().replace("a.pt, ''", "a.pt, b.pt"))
    assert load_config(p)["detector"]["model"] == ["a.pt", "b.pt"]
