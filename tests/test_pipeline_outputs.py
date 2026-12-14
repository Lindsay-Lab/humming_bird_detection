"""Photo table, run record and --output-dir (SPECS.md O1)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from humming_bird_detection.data.metadata import PhotoMetadata
from humming_bird_detection.models.detector import Detection
from humming_bird_detection.workflow.pipeline import process_directory

CFG = {
    "image": {"margin_px": 10},
    "preprocessing": {"pad_fraction": 0.1},
    "classifier": {"image_size": 224},
    "metadata": {"ocr_all_photos": True},
}
META = PhotoMetadata(
    filename="x",
    temperature=80.0,
    camera_id="CAMERA 3",
    date="07 APR 2025",
    time="06:32 AM",
)


def _img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((60, 80, 3), dtype=np.uint8))


def _detector(bird_files: set[str]):
    d = MagicMock()
    d.last_pass = None

    def detect(image):
        name = d._current
        if name in bird_files:
            d.last_pass = "direct"
            return [Detection(bbox=(0, 0, 20, 20), confidence=0.8)]
        d.last_pass = "none"
        return []

    d.detect.side_effect = detect
    return d


@pytest.fixture
def run(tmp_path):
    """Run process_directory over a fixture tree; returns (photos_df, birds_df, paths)."""

    def _run(files, birds, cfg=CFG, recursive=False, resume=False, meta=META, fail=()):
        inp = tmp_path / "in"
        for f in files:
            _img(inp / f)
        det = _detector(set(birds))
        cls = MagicMock()
        cls.predict.side_effect = lambda crops: [(1, 0.9)] * len(crops)
        real_imread = cv2.imread

        def imread(path, *a):
            det._current = Path(path).relative_to(inp).as_posix()
            if det._current in fail:
                raise ValueError("boom")
            return real_imread(path, *a)

        out = tmp_path / "out"
        with (
            patch(
                "humming_bird_detection.workflow.pipeline.parse_metadata",
                return_value=meta,
            ),
            patch(
                "humming_bird_detection.workflow.pipeline.cv2.imread",
                side_effect=imread,
            ),
        ):
            df = process_directory(
                inp,
                out / "detections.csv",
                det,
                cls,
                cfg,
                photos_csv=out / "photos.csv",
                recursive=recursive,
                resume=resume,
                progress=False,
            )
        return pd.read_csv(out / "photos.csv"), df, out, det

    return _run


def test_photo_table_includes_blank_photos(run):
    photos, birds, _, _ = run(["a.jpg", "b.jpg", "c.jpg"], birds=["b.jpg"])
    assert list(photos["filename"]) == ["a.jpg", "b.jpg", "c.jpg"]
    assert list(photos["has_bird"]) == [False, True, False]
    assert list(photos["num_hummingbirds"]) == [0, 1, 0]
    assert set(photos["status"]) == {"ok"}
    assert (
        photos.loc[0, "datetime"] == "2025-04-07T06:32:00"
    )  # blanks carry timestamps
    assert photos.loc[0, "time_source"] == "ocr"  # synthetic JPEGs carry no EXIF
    assert list(photos["detector_pass"]) == ["none", "direct", "none"]
    assert len(birds) == 1


def test_blank_photos_without_ocr_when_disabled(run):
    cfg = {**CFG, "metadata": {"ocr_all_photos": False}}
    photos, _, _, _ = run(["a.jpg", "b.jpg"], birds=["b.jpg"], cfg=cfg)
    assert list(photos["status"]) == ["ocr_skipped", "ok"]
    assert pd.isna(photos.loc[0, "camera"])


def test_unreadable_and_failing_photos_do_not_stop_the_run(run, tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    (inp / "broken.jpg").write_bytes(b"not a jpeg")
    photos, _, _, _ = run(["a.jpg", "z.jpg"], birds=["a.jpg"], fail=("z.jpg",))
    status = dict(zip(photos["filename"], photos["status"]))
    assert status == {"a.jpg": "ok", "broken.jpg": "unreadable", "z.jpg": "error"}


def test_incomplete_ocr_is_flagged(run):
    meta = PhotoMetadata(
        filename="x", temperature=None, camera_id=None, date="07 APR 2025", time=None
    )
    photos, _, _, _ = run(["a.jpg"], birds=[], meta=meta)
    assert photos.loc[0, "status"] == "ocr_incomplete"


def test_recursive_keeps_same_names_apart(run):
    photos, _, _, _ = run(
        ["card1/03_WSCT0001.JPG", "card2/03_WSCT0001.JPG"],
        birds=["card2/03_WSCT0001.JPG"],
        recursive=True,
    )
    assert list(photos["filename"]) == [
        "card1/03_WSCT0001.JPG",
        "card2/03_WSCT0001.JPG",
    ]
    assert list(photos["has_bird"]) == [False, True]


def test_resume_completes_both_tables(run, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    # a.jpg done (bird), b.jpg done in the bird sidecar only (interrupted between appends).
    (out / "detections.partial.csv").write_text(
        "filename,date,time,temperature,camera,bird_index,bbox_x1,bbox_y1,bbox_x2,bbox_y2,"
        "detection_confidence,classification_confidence,is_hummingbird,ocr_repairs\n"
        "a.jpg,07 APR 2025,06:32 AM,80.0,CAMERA 3,0,0,0,20,20,0.8,0.9,True,\n"
        "b.jpg,,,,,-1,,,,,,,,\n"
    )
    (out / "photos.partial.csv").write_text(
        "filename,date,time,temperature,camera,status,detector_pass,num_detections,"
        "image_width,image_height,seconds,ocr_repairs\n"
        "a.jpg,07 APR 2025,06:32 AM,80.0,CAMERA 3,ok,direct,1,80,60,0.1,\n"
    )
    photos, birds, _, det = run(
        ["a.jpg", "b.jpg", "c.jpg"], birds=["a.jpg", "c.jpg"], resume=True
    )
    assert det.detect.call_count == 2  # b.jpg and c.jpg; a.jpg resumed
    assert list(photos["filename"]) == ["a.jpg", "b.jpg", "c.jpg"]
    assert list(photos["has_bird"]) == [True, False, True]
    assert sorted(birds["filename"]) == ["a.jpg", "c.jpg"]
    assert not (out / "photos.partial.csv").exists()


def test_cli_output_dir_writes_all_outputs(tmp_path):
    from humming_bird_detection.cli import cli

    inp = tmp_path / "in"
    for f in ("a.jpg", "b.jpg"):
        _img(inp / f)
    det = _detector({"a.jpg"})
    det._current = "a.jpg"  # imread is not patched here; detect() sees a.jpg first
    cls = MagicMock()
    cls.predict.side_effect = lambda crops: [(1, 0.9)] * len(crops)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    cfg = {
        **CFG,
        "detector": {"model": "x.pt"},
        "classifier": {"model": "c.pt", "image_size": 224},
    }

    def detect_once(image):
        r = (
            [Detection(bbox=(0, 0, 20, 20), confidence=0.8)]
            if det.detect.call_count == 1
            else []
        )
        det.last_pass = "direct" if r else "none"
        return r

    det.detect.side_effect = detect_once
    with (
        patch("humming_bird_detection.cli.load_config", return_value=cfg),
        patch("humming_bird_detection.cli.build_detector", return_value=det),
        patch("humming_bird_detection.cli.build_classifier", return_value=cls),
        patch("humming_bird_detection.cli.detector_paths", return_value=[weights]),
        patch("humming_bird_detection.cli.classifier_path", return_value=weights),
        patch(
            "humming_bird_detection.workflow.pipeline.parse_metadata",
            return_value=META,
        ),
        patch(
            "humming_bird_detection.workflow.dashboard.build_dashboard",
            side_effect=lambda d: Path(d) / "dashboard.html",
        ) as mock_dash,
    ):
        res = CliRunner().invoke(
            cli,
            [
                "detect",
                "--input-dir",
                str(inp),
                "--output-dir",
                str(tmp_path / "run"),
                "--no-progress",
                "--no-report",
            ],
        )
    assert res.exit_code == 0, res.output
    run_dir = tmp_path / "run"
    for f in ("detections.csv", "photos.csv", "report.txt", "run.json"):
        assert (run_dir / f).exists(), f
    mock_dash.assert_called_once()
    rec = json.loads((run_dir / "run.json").read_text())
    assert rec["results"]["photos"] == 2 and rec["results"]["photos_with_bird"] == 1
    assert rec["models"]["detector"]["sha256"] and rec["software"]["torch"]
    assert rec["config"]["metadata"]["ocr_all_photos"] is True
    assert rec["outputs"]["dashboard"] == "dashboard.html"


def test_cli_requires_one_output_option(tmp_path):
    from humming_bird_detection.cli import cli

    (tmp_path / "in").mkdir()
    res = CliRunner().invoke(cli, ["detect", "--input-dir", str(tmp_path / "in")])
    assert res.exit_code != 0 and "exactly one" in res.output


def test_photo_record_uses_exif_time_and_flash(tmp_path):
    """EXIF time (seconds) wins over the OCR strip; a fired flash means night."""
    from unittest.mock import MagicMock, patch

    from PIL import Image

    from humming_bird_detection.data.metadata import PhotoMetadata
    from humming_bird_detection.workflow.pipeline import process_photo

    p = tmp_path / "x.jpg"
    exif = Image.Exif()
    exif[0x8769] = {36867: "2024:01:19 06:40:23", 37385: 1}
    Image.new("RGB", (80, 60), (60, 140, 80)).save(p, exif=exif)
    det = MagicMock()
    det.detect.return_value = []
    meta = PhotoMetadata("x", 70.0, "CAMERA 1", "19 JAN 2024", "06:41 AM")
    cfg = {
        "image": {"margin_px": 10},
        "preprocessing": {"pad_fraction": 0.1},
        "classifier": {"image_size": 224},
        "metadata": {"ocr_all_photos": True},
    }
    with patch(
        "humming_bird_detection.workflow.pipeline.parse_metadata", return_value=meta
    ):
        photo, _ = process_photo(p, det, MagicMock(), cfg)
        assert photo["datetime"] == "2024-01-19T06:40:23"
        assert photo["time_source"] == "exif"
        assert photo["light"] == "night"
        cfg["metadata"]["time_source"] = "ocr"
        photo, _ = process_photo(p, det, MagicMock(), cfg)
        assert photo["datetime"] == "2024-01-19T06:41:00"
        assert photo["time_source"] == "ocr"


def test_no_bird_boxes_are_not_birds(tmp_path):
    """A box classified no_bird stays in detections.csv but is no bird (V5)."""
    from unittest.mock import MagicMock, patch

    import cv2
    import numpy as np
    import pandas as pd

    from humming_bird_detection.data.metadata import PhotoMetadata
    from humming_bird_detection.models.classifier import HummingbirdClassifier
    from humming_bird_detection.models.detector import Detection
    from humming_bird_detection.workflow.pipeline import process_directory

    inp = tmp_path / "in"
    inp.mkdir()
    for n in ("a.jpg", "b.jpg"):
        cv2.imwrite(str(inp / n), np.zeros((60, 80, 3), dtype=np.uint8))
    det = MagicMock()
    det.detect.side_effect = [
        [Detection((0, 0, 20, 20), 0.8), Detection((30, 0, 50, 20), 0.3)],
        [Detection((0, 0, 20, 20), 0.3)],
    ]
    clf = HummingbirdClassifier.__new__(HummingbirdClassifier)
    rows = iter(
        [
            [
                {
                    "class": "hummingbird",
                    "p_hummingbird": 0.9,
                    "p_other_bird": 0.05,
                    "p_no_bird": 0.05,
                },
                {
                    "class": "no_bird",
                    "p_hummingbird": 0.1,
                    "p_other_bird": 0.1,
                    "p_no_bird": 0.8,
                },
            ],
            [
                {
                    "class": "no_bird",
                    "p_hummingbird": 0.2,
                    "p_other_bird": 0.1,
                    "p_no_bird": 0.7,
                }
            ],
        ]
    )
    cfg = {
        "image": {"margin_px": 10},
        "preprocessing": {"pad_fraction": 0.1},
        "classifier": {"image_size": 32},
        "metadata": {"ocr_all_photos": True},
        "visits": {"rule": "gap"},
    }
    meta = PhotoMetadata("x", 80.0, "CAMERA 3", "07 APR 2025", "06:32 AM")
    with (
        patch(
            "humming_bird_detection.workflow.pipeline.parse_metadata",
            return_value=meta,
        ),
        patch.object(
            HummingbirdClassifier, "classify", lambda self, crops: next(rows)
        ),
    ):
        process_directory(
            inp,
            tmp_path / "out" / "detections.csv",
            det,
            clf,
            cfg,
            photos_csv=tmp_path / "out" / "photos.csv",
            progress=False,
        )
    birds = pd.read_csv(tmp_path / "out" / "detections.csv")
    photos = pd.read_csv(tmp_path / "out" / "photos.csv").set_index("filename")
    assert len(birds) == 3 and (birds["class"] == "no_bird").sum() == 2
    assert photos.loc["a.jpg", "num_total_birds"] == 1
    assert photos.loc["a.jpg", "num_no_bird"] == 1
    assert photos.loc["a.jpg", "num_detections"] == 2
    assert not photos.loc["b.jpg", "has_bird"]
    assert photos.loc["b.jpg", "num_no_bird"] == 1
    visits = pd.read_csv(tmp_path / "out" / "visits.csv")
    assert len(visits) == 1  # b.jpg has no bird, so no visit
