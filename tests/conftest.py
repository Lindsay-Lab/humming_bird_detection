# Shared pytest fixtures for the hummingbird detection test suite.

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from humming_bird_detection.models.detector import BirdDetector


@pytest.fixture
def detector():
    """BirdDetector with no tiling, YOLO mocked."""
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_model = MagicMock()
        mock_model.names = {14: "bird"}
        mock_yolo_cls.return_value = mock_model
        d = BirdDetector(
            model_path=Path("/fake/model.pt"),
            bird_class_id=14,
            confidence_threshold=0.3,
        )
    return d


@pytest.fixture
def tiled_detector():
    """BirdDetector with slice_size=640, YOLO and SAHI both mocked."""
    with patch("humming_bird_detection.models.detector.YOLO") as mock_yolo_cls:
        mock_model = MagicMock()
        mock_model.names = {14: "bird"}
        mock_yolo_cls.return_value = mock_model
        d = BirdDetector(
            model_path=Path("/fake/model.pt"),
            bird_class_id=14,
            confidence_threshold=0.3,
            slice_size=640,
            overlap_ratio=0.2,
        )
    return d


@pytest.fixture(autouse=True)
def _weights_present(request, monkeypatch):
    """Unit tests mock the models, so weight files need not exist on disk.

    Weights are gitignored; without this, build_detector/build_classifier
    tests would pass only on machines that happen to hold the files.
    tests/test_registry.py tests the real check.
    """
    if request.module.__name__.endswith(
        "test_registry"
    ) or request.node.get_closest_marker("integration"):
        return
    monkeypatch.setattr(
        "humming_bird_detection.models.registry.require", lambda path, role: path
    )
