"""Config loader for the hummingbird detection pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from ruamel.yaml import YAML

from humming_bird_detection.project_paths import project_paths as _project_paths

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = _project_paths.data.interim / "pipeline.yaml"

# Minimum required structure of a valid pipeline config.
_REQUIRED_KEYS: dict[str, set[str]] = {
    "image": {"margin_px"},
    "detector": {"bird_class_id", "confidence_threshold"},
    "classifier": {"model", "image_size", "confidence_threshold"},
    "preprocessing": {"pad_fraction"},
}


def _validate_config(cfg: dict) -> None:
    """Raise KeyError if cfg is missing any required section or key."""
    for section, keys in _REQUIRED_KEYS.items():
        if section not in cfg:
            raise KeyError(
                f"Pipeline config is missing required section '{section}'. "
                f"Check data/interim/pipeline.yaml."
            )
        for key in keys:
            if key not in cfg[section]:
                raise KeyError(
                    f"Pipeline config is missing required key '{section}.{key}'. "
                    f"Check data/interim/pipeline.yaml."
                )


def _validate_detector(cfg: dict) -> None:
    det = cfg["detector"]
    if not det.get("model") and not det.get("architecture"):
        raise KeyError(
            "Pipeline config needs detector.architecture (released fine-tuned detector, "
            "e.g. yolo11m) or detector.model (an explicit weight file)."
        )
    model = det.get("model")
    if isinstance(model, list) and not all(isinstance(m, str) and m for m in model):
        raise ValueError(f"detector.model list must hold file names, got {model!r}")
    n = det.get("num_seeds", 1)
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"detector.num_seeds must be a positive integer, got {n!r}")


def resolve_device(requested: str | None = None) -> str:
    """Return the torch device string to run on, resolving ``"auto"``.

    ``None`` and ``"auto"`` pick the first available of CUDA, MPS, CPU.  An
    explicitly requested accelerator that is unavailable raises ``ValueError``
    rather than silently falling back to a much slower CPU run.
    """
    import torch  # noqa: PLC0415 - keep config loading free of a torch import

    device = "auto" if requested is None else str(requested).lower()
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(
            f"Config requests device '{requested}' but CUDA is not available. "
            "Use device: auto or cpu, or check the GPU allocation."
        )
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError(
            f"Config requests device '{requested}' but MPS is not available."
        )
    return device


def load_config(path: str | Path | None = None) -> dict:
    """Load pipeline.yaml and return its contents as a plain dict."""
    resolved = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
    if not resolved.exists():
        raise FileNotFoundError(
            f"Pipeline config not found at '{resolved}'. "
            "Create data/interim/pipeline.yaml or pass an explicit path."
        )
    yaml = YAML()
    with resolved.open() as fh:
        cfg = yaml.load(fh)
    _validate_config(cfg)
    _validate_detector(cfg)
    logger.debug("Loaded config from %s", resolved)
    return dict(cfg)
