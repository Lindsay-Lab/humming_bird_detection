"""Tests for humming_bird_detection.models.registry and `hbd models` (SPECS.md R2)."""

from __future__ import annotations

import http.server
import importlib.util
import json
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

from humming_bird_detection.models import registry as reg

REPO = Path(__file__).resolve().parents[1]


def _release(tmp_path: Path) -> tuple[Path, dict]:
    files = tmp_path / "release"
    files.mkdir()
    entries = []
    for role, name, sub, data in (
        ("detector", "det.pt", "YOLO", b"d" * 5000),
        ("classifier", "cls.pt", "", b"c" * 3000),
    ):
        (files / name).write_bytes(data)
        entries.append(
            {
                "role": role,
                "file": name,
                "subdir": sub,
                "sha256": reg.sha256_of(files / name),
                "bytes": len(data),
                "url": None,
            }
        )
    return files, {"release": "t", "base_url": None, "files": entries}


@pytest.fixture
def http_dir():
    servers = []

    def serve(directory: Path) -> str:
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(  # noqa: E731
            *a, directory=str(directory), **k
        )
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_port}"

    yield serve
    for s in servers:
        s.shutdown()


def test_download_verifies_and_skips_present(tmp_path, http_dir):
    files, r = _release(tmp_path)
    r["base_url"] = http_dir(files)
    models = tmp_path / "models"
    got = reg.download(models, r, echo=lambda m: None)
    assert [p.relative_to(models).as_posix() for p in got] == ["YOLO/det.pt", "cls.pt"]
    assert {c["status"] for c in reg.check(models, r)} == {"ok"}
    log = []
    reg.download(models, r, echo=log.append)  # second call: nothing fetched
    assert all(m.startswith("ok") for m in log)


def test_resume_partial_download(tmp_path, http_dir):
    files, r = _release(tmp_path)
    r["base_url"] = http_dir(files)
    models = tmp_path / "models"
    (models / "YOLO").mkdir(parents=True)
    (models / "YOLO" / "det.pt.part").write_bytes(b"d" * 1200)
    reg.download(models, r, roles=["detector"], echo=lambda m: None)
    assert (models / "YOLO" / "det.pt").read_bytes() == b"d" * 5000


def test_corrupt_download_is_rejected(tmp_path, http_dir):
    files, r = _release(tmp_path)
    (files / "cls.pt").write_bytes(b"x" * 3000)  # served content differs from registry
    r["base_url"] = http_dir(files)
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        reg.download(tmp_path / "models", r, echo=lambda m: None)
    assert not (tmp_path / "models" / "cls.pt").exists()
    assert not (tmp_path / "models" / "cls.pt.part").exists()


def test_local_directory_mirror_and_env_override(tmp_path, monkeypatch):
    files, r = _release(tmp_path)
    monkeypatch.setenv("HBD_MODELS_URL", str(files))
    reg.download(tmp_path / "m", r, echo=lambda m: None)
    assert {c["status"] for c in reg.check(tmp_path / "m", r)} == {"ok"}


def test_env_mirror_wins_over_file_url(tmp_path, monkeypatch):
    files, r = _release(tmp_path)
    for e in r["files"]:
        e["url"] = "https://example.invalid/" + e["file"]
    monkeypatch.setenv("HBD_MODELS_URL", str(files))
    reg.download(tmp_path / "m", r, echo=lambda m: None)
    assert {c["status"] for c in reg.check(tmp_path / "m", r)} == {"ok"}


def test_no_location_configured(tmp_path, monkeypatch):
    _, r = _release(tmp_path)
    monkeypatch.delenv("HBD_MODELS_URL", raising=False)
    with pytest.raises(RuntimeError, match="No download location"):
        reg.download(tmp_path / "m", r, echo=lambda m: None)


def test_require_names_the_command(tmp_path):
    with pytest.raises(reg.MissingWeightsError, match="hbd models download"):
        reg.require(tmp_path / "nope.pt", "detector")
    p = tmp_path / "w.pt"
    p.write_bytes(b"x")
    assert reg.require(p, "detector") == p


def test_build_detector_missing_weights_message(tmp_path, monkeypatch):
    from humming_bird_detection.models.detector import build_detector

    monkeypatch.setattr(
        "humming_bird_detection.models.detector.detector_paths",
        lambda cfg: [tmp_path / "missing.pt"],
    )
    with pytest.raises(reg.MissingWeightsError, match="hbd models download"):
        build_detector(
            {
                "detector": {
                    "model": "missing.pt",
                    "bird_class_id": 0,
                    "confidence_threshold": 0.2,
                }
            }
        )


def test_shipped_registry_is_well_formed():
    r = reg.load_registry()
    files = reg.model_files(r)
    assert {f.role for f in files} == {"detector", "classifier"}
    assert all(len(f.sha256) == 64 and f.bytes > 0 and f.license for f in files)
    assert all(f.license == "AGPL-3.0-only" for f in files if f.role == "detector")
    assert {(f.architecture, f.seed) for f in files if f.role == "detector"} == {
        (a, s) for a in ("yolo11m", "yolo11x") for s in range(3)
    }
    assert r["base_url"].startswith("https://github.com/")


def test_cli_models_check_and_download(tmp_path, monkeypatch):
    from humming_bird_detection.cli import cli

    files, r = _release(tmp_path)
    regfile = tmp_path / "registry.json"
    regfile.write_text(json.dumps(r))
    monkeypatch.setattr(reg, "REGISTRY_PATH", regfile)
    monkeypatch.setenv("HBD_MODELS_URL", str(files))
    cfg = tmp_path / "pipeline.yaml"
    cfg.write_text(
        "image: {margin_px: 272}\npreprocessing: {pad_fraction: 0.1}\n"
        "detector: {model: det.pt, bird_class_id: 0, confidence_threshold: 0.2}\n"
        "classifier: {model: cls.pt, image_size: 224, confidence_threshold: 0.5}\n"
    )
    opts = ["--dest", str(tmp_path / "m"), "--config", str(cfg)]
    runner = CliRunner()
    res = runner.invoke(cli, ["models", "check", *opts])
    assert res.exit_code == 1 and "missing" in res.output
    res = runner.invoke(cli, ["models", "download", *opts])
    assert res.exit_code == 0, res.output
    res = runner.invoke(cli, ["models", "check", *opts])
    assert res.exit_code == 0 and "missing" not in res.output


def _registry_with_seeds():
    files = [
        {
            "role": "detector",
            "file": f"d_{a}_s{s}.pt",
            "subdir": "YOLO",
            "sha256": "0" * 64,
            "bytes": 1,
            "architecture": a,
            "seed": s,
            "license": "AGPL-3.0-only",
        }
        for a in ("yolo11m", "yolo11x")
        for s in (2, 0, 1)
    ]
    files.append(
        {
            "role": "classifier",
            "file": "c.pt",
            "subdir": "",
            "sha256": "0" * 64,
            "bytes": 1,
            "license": "MIT",
        }
    )
    return {"release": "t", "base_url": None, "files": files}


def test_detector_files_by_architecture_and_seeds():
    r = _registry_with_seeds()
    assert [f.file for f in reg.detector_files("yolo11x", 2, r)] == [
        "d_yolo11x_s0.pt",
        "d_yolo11x_s1.pt",
    ]
    with pytest.raises(ValueError, match="only 3"):
        reg.detector_files("yolo11m", 4, r)
    with pytest.raises(ValueError, match="available: yolo11m, yolo11x"):
        reg.detector_files("yolo26x", 1, r)


def test_required_files_follow_config():
    r = _registry_with_seeds()
    cfg = {
        "detector": {"architecture": "yolo11m", "num_seeds": 3},
        "classifier": {"model": "c.pt"},
    }
    assert reg.required_files(cfg, r) == [
        "d_yolo11m_s0.pt",
        "d_yolo11m_s1.pt",
        "d_yolo11m_s2.pt",
        "c.pt",
    ]
    cfg["detector"] = {
        "model": "yolo11x.pt",
        "architecture": "yolo11m",
    }  # explicit file wins
    assert reg.required_files(cfg, r) == ["c.pt"]
    cfg["detector"] = {"model": ["d_yolo11m_s0.pt", "/abs/run.pt"]}  # ensemble list
    assert reg.required_files(cfg, r) == ["d_yolo11m_s0.pt", "c.pt"]


def test_package_models_renames_class_and_writes_registry(tmp_path):
    ft = sorted((REPO / "models" / "YOLO").glob("bird_detector_yolo11m_s*_2026*.pt"))[
        :2
    ]
    if len(ft) < 2:
        pytest.skip(
            "needs fine-tuned 1-class checkpoints with metadata in models/YOLO"
        )
    spec = importlib.util.spec_from_file_location(
        "pm", REPO / "scripts" / "package_models.py"
    )
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    cls = tmp_path / "c.pt"
    cls.write_bytes(b"classifier")
    regfile = tmp_path / "registry.json"
    r = pm.package(ft, cls, tmp_path / "dist", "vt", regfile, base_url="https://x/y")
    from ultralytics import YOLO

    names = [e["file"] for e in r["files"]]
    assert names[:2] == [
        "hbd_bird_detector_vt_yolo11m_s0.pt",
        "hbd_bird_detector_vt_yolo11m_s1.pt",
    ]
    assert YOLO(str(tmp_path / "dist" / names[0])).names == {0: "bird"}
    sums = dict(
        line.split()[::-1]
        for line in (tmp_path / "dist" / "SHA256SUMS").read_text().splitlines()
    )
    assert all(sums[e["file"]] == e["sha256"] for e in r["files"])
    assert [e["license"] for e in r["files"]] == [
        "AGPL-3.0-only",
        "AGPL-3.0-only",
        "MIT",
    ]
    assert (tmp_path / "dist" / "LICENSE-AGPL-3.0.txt").exists()
    assert json.loads(regfile.read_text())["base_url"] == "https://x/y"
