"""Click CLI entry point for the hummingbird detection pipeline."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

import click
import pandas as pd

from humming_bird_detection.config import load_config
from humming_bird_detection.models.classifier import build_classifier, classifier_path
from humming_bird_detection.models.detector import build_detector, detector_paths
from humming_bird_detection.utils.utils import load_df
from humming_bird_detection.workflow.analysis import (
    export_summary_json,
    generate_plots,
    generate_report,
)
from humming_bird_detection.workflow.pipeline import process_directory
from humming_bird_detection.workflow.run_record import (
    WarningCollector,
    build_run_record,
    write_run_record,
)

logger = logging.getLogger(__name__)


@click.group()
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    show_default=True,
    help="Logging verbosity.",
)
def cli(log_level: str) -> None:
    """Hummingbird Detection Pipeline CLI."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


@cli.command()
@click.option(
    "--input-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Directory of JPEG photos to process.",
)
@click.option(
    "--output-dir",
    default=None,
    type=click.Path(file_okay=False),
    help=(
        "Directory for all outputs of this run: detections.csv (one row per "
        "bird), photos.csv (one row per photo, blanks included), run.json "
        "(provenance), report.txt and dashboard.html.  Recommended."
    ),
)
@click.option(
    "--output-csv",
    default=None,
    type=click.Path(),
    help="Legacy: path of the bird-level CSV; the photo table goes next to it.",
)
@click.option(
    "--recursive",
    is_flag=True,
    default=False,
    help="Also process photos in sub-directories of --input-dir.",
)
@click.option(
    "--dashboard/--no-dashboard",
    default=True,
    show_default=True,
    help="Write dashboard.html into --output-dir.",
)
@click.option(
    "--config",
    default=None,
    type=click.Path(exists=True),
    help="Path to pipeline.yaml. Defaults to data/interim/pipeline.yaml.",
)
@click.option(
    "--detector-model",
    default=None,
    help="Override detector model filename from config (e.g. yolo11s.pt).",
)
@click.option(
    "--classifier-model",
    default=None,
    type=click.Path(),
    help="Override classifier model path from config.",
)
@click.option(
    "--no-deduplication",
    is_flag=True,
    default=False,
    help="Skip grouping photos into visits (visits.csv, is_duplicate).",
)
@click.option(
    "--no-suspected-duplicates",
    is_flag=True,
    default=False,
    help="Skip composition-based suspected-duplicate flagging.",
)
@click.option(
    "--no-tiling",
    is_flag=True,
    default=False,
    help=(
        "Disable SAHI tiled inference (fast mode). Only a single full-image "
        "YOLO pass is run per image. Much faster on CPU, but small/far birds "
        "may be missed. Overrides detector.slice_grid / slice_size in config."
    ),
)
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help=(
        "Resume an interrupted run: skip images already recorded in the "
        "<output>.partial.csv sidecar and continue from where it stopped."
    ),
)
@click.option(
    "--progress/--no-progress",
    default=True,
    show_default=True,
    help="Show a progress bar with ETA (falls back to periodic logs).",
)
@click.option(
    "--report/--no-report",
    default=True,
    show_default=True,
    help="Print a comprehensive analysis report after processing.",
)
@click.option(
    "--json-summary",
    default=None,
    type=click.Path(),
    help="Write a machine-readable JSON summary to this path.",
)
@click.option(
    "--plots-dir",
    default=None,
    type=click.Path(),
    help="Directory to save analysis plots (PNG).",
)
def detect(
    input_dir: str,
    output_dir: str | None,
    output_csv: str | None,
    recursive: bool,
    dashboard: bool,
    config: str | None,
    detector_model: str | None,
    classifier_model: str | None,
    no_deduplication: bool,
    no_suspected_duplicates: bool,
    no_tiling: bool,
    resume: bool,
    progress: bool,
    report: bool,
    json_summary: str | None,
    plots_dir: str | None,
) -> None:
    """Process a directory of camera photos and write observation tables."""
    if (output_dir is None) == (output_csv is None):
        raise click.UsageError("Give exactly one of --output-dir or --output-csv.")
    started = datetime.now()
    warnings = WarningCollector()
    logging.getLogger().addHandler(warnings)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        output_csv = str(out / "detections.csv")
        photos_csv = out / "photos.csv"
    else:
        photos_csv = None

    cfg = load_config(config)

    # Apply CLI overrides.
    if detector_model is not None:
        cfg["detector"]["model"] = detector_model
    if classifier_model is not None:
        cfg["classifier"]["model"] = classifier_model
    if no_tiling:
        # Fast mode: disable SAHI tiling by clearing both tiling keys.
        cfg["detector"]["slice_size"] = None
        cfg["detector"]["slice_grid"] = None

    detector = build_detector(cfg)
    classifier = build_classifier(cfg)

    # Strip deduplication / suspected-duplicate config so build_postprocessors
    # won't add them when the user asked to skip.
    if no_deduplication:
        cfg.pop("deduplication", None)
        cfg.pop("visits", None)
    if no_suspected_duplicates:
        cfg.pop("suspected_duplicates", None)

    df = process_directory(
        input_dir=input_dir,
        output_csv=output_csv,
        detector=detector,
        classifier=classifier,
        cfg=cfg,
        resume=resume,
        progress=progress,
        photos_csv=photos_csv,
        recursive=recursive,
    )
    photos_path = df.attrs.get("photos_csv") or str(output_csv).replace(
        ".csv", "_per_photo.csv"
    )
    click.echo(f"Bird-level CSV : {output_csv} ({len(df)} records)")
    click.echo(f"Photo table    : {photos_path}")

    report_text = generate_report(df, cfg) if not df.empty else "No birds detected."
    if report:
        click.echo(report_text)

    if json_summary is not None:
        p = export_summary_json(df, json_summary, cfg)
        click.echo(f"JSON summary written to {p}")

    if plots_dir is not None and not df.empty:
        paths = generate_plots(df, plots_dir, cfg)
        click.echo(f"Generated {len(paths)} plot(s) in {plots_dir}")

    if output_dir is not None:
        out = Path(output_dir)
        (out / "report.txt").write_text(report_text + "\n")
        logging.getLogger().removeHandler(warnings)
        photos_df = pd.read_csv(photos_path)
        outputs = {
            "detections": "detections.csv",
            "photos": "photos.csv",
            "report": "report.txt",
            "run_record": "run.json",
        }
        if df.attrs.get("visits_csv"):
            outputs["visits"] = "visits.csv"
        if dashboard:
            outputs["dashboard"] = "dashboard.html"
        record = build_run_record(
            cfg=cfg,
            input_dir=input_dir,
            output_dir=out,
            started=started,
            finished=datetime.now(),
            photos=photos_df,
            birds=df,
            model_paths={
                **_detector_roles(detector_paths(cfg)),
                "classifier": classifier_path(cfg),
            },
            options={
                "recursive": recursive,
                "resume": resume,
                "no_tiling": no_tiling,
                "no_deduplication": no_deduplication,
                "no_suspected_duplicates": no_suspected_duplicates,
            },
            warnings=warnings,
            outputs=outputs,
        )
        write_run_record(record, out / "run.json")
        click.echo(f"Run record     : {out / 'run.json'}")
        if dashboard:
            from humming_bird_detection.workflow.dashboard import (
                build_dashboard,
            )  # noqa: PLC0415

            path = build_dashboard(out)
            click.echo(f"Dashboard      : {path}")


@cli.command()
@click.option(
    "--train-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Training data directory (must contain hummingbird/ and other/ subdirs).",
)
@click.option(
    "--val-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Validation data directory (must contain hummingbird/ and other/ subdirs).",
)
@click.option(
    "--output-model",
    default=None,
    type=click.Path(),
    help="Path to save trained weights (.pt). Defaults to models/hummingbird_classifier.pt.",
)
@click.option(
    "--config",
    default=None,
    type=click.Path(exists=True),
    help="Path to pipeline.yaml. Defaults to data/interim/pipeline.yaml.",
)
@click.option("--epochs", default=None, type=int, help="Override training epochs.")
@click.option("--lr", default=None, type=float, help="Override learning rate.")
@click.option("--batch-size", default=None, type=int, help="Override batch size.")
def train(
    train_dir: str,
    val_dir: str,
    output_model: str | None,
    config: str | None,
    epochs: int | None,
    lr: float | None,
    batch_size: int | None,
) -> None:
    """Fine-tune the hummingbird classifier on labeled data."""
    cfg = load_config(config)
    train_cfg = cfg.get("training", {})

    # CLI options override config values; None falls back to config.
    resolved_epochs = epochs if epochs is not None else train_cfg.get("epochs", 30)
    resolved_lr = lr if lr is not None else train_cfg.get("learning_rate", 3e-4)
    resolved_batch = (
        batch_size if batch_size is not None else train_cfg.get("batch_size", 32)
    )

    classifier = build_classifier(cfg)
    result = classifier.train_model(
        train_dir=train_dir,
        val_dir=val_dir,
        epochs=resolved_epochs,
        lr=resolved_lr,
        batch_size=resolved_batch,
        output_path=output_model,
        weight_decay=train_cfg.get("weight_decay", 1e-4),
        early_stopping_patience=train_cfg.get("early_stopping_patience", 5),
    )
    click.echo(
        f"Training complete. Best val loss: {result['best_val_loss']:.4f} "
        f"at epoch {result['best_epoch']}."
    )


@cli.command()
@click.option(
    "--input-csv",
    required=True,
    type=click.Path(exists=True),
    help="Path to a pipeline output CSV to analyze.",
)
@click.option(
    "--config",
    default=None,
    type=click.Path(exists=True),
    help="Path to pipeline.yaml (for threshold annotations).",
)
@click.option(
    "--json-summary",
    default=None,
    type=click.Path(),
    help="Write a machine-readable JSON summary to this path.",
)
@click.option(
    "--plots-dir",
    default=None,
    type=click.Path(),
    help="Directory to save analysis plots (PNG).",
)
@click.option(
    "--per-photo-csv",
    default=None,
    type=click.Path(),
    help="Export a per-photo aggregated CSV to this path.",
)
@click.option(
    "--no-report",
    is_flag=True,
    default=False,
    help="Suppress the terminal report (useful with --json-summary only).",
)
def analyze(
    input_csv: str,
    config: str | None,
    json_summary: str | None,
    plots_dir: str | None,
    per_photo_csv: str | None,
    no_report: bool,
) -> None:
    """Analyze an existing detection CSV and produce a comprehensive report."""
    cfg = load_config(config) if config else None
    df = load_df(input_csv)

    if df.empty:
        click.echo("CSV is empty — nothing to analyze.")
        return

    if not no_report:
        click.echo(generate_report(df, cfg))

    if json_summary is not None:
        p = export_summary_json(df, json_summary, cfg)
        click.echo(f"JSON summary written to {p}")

    if plots_dir is not None:
        paths = generate_plots(df, plots_dir, cfg)
        click.echo(f"Generated {len(paths)} plot(s) in {plots_dir}")

    if per_photo_csv is not None:
        from humming_bird_detection.workflow.postprocessing import aggregate_to_photos

        photos_df = aggregate_to_photos(df)
        photos_df.to_csv(per_photo_csv, index=False)
        click.echo(
            f"Per-photo CSV written to {per_photo_csv} ({len(photos_df)} photos)"
        )


def _detector_roles(paths: list) -> dict:
    """run.json model roles: 'detector', or 'detector_1'… for an ensemble."""
    if len(paths) == 1:
        return {"detector": paths[0]}
    return {f"detector_{i + 1}": p for i, p in enumerate(paths)}


@cli.command()
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--images",
    default=None,
    type=click.Path(exists=True, file_okay=False),
    help="Where the input photos are now, if they moved since the run (for thumbnails).",
)
@click.option("--out", default=None, type=click.Path(), help="Output HTML path.")
def dashboard(run_dir: str, images: str | None, out: str | None) -> None:
    """(Re)build dashboard.html for an existing run directory."""
    from humming_bird_detection.workflow.dashboard import (
        build_dashboard,
    )  # noqa: PLC0415

    path = build_dashboard(run_dir, out=out, images=images)
    click.echo(f"Dashboard: {path}")


@cli.group()
def models() -> None:
    """Download and check the released model weights."""


_CONFIG_OPT = click.option(
    "--config",
    default=None,
    type=click.Path(exists=True),
    help="pipeline.yaml whose models to fetch/check (default: data/interim/pipeline.yaml).",
)
_DEST_OPT = click.option(
    "--dest",
    default=None,
    type=click.Path(file_okay=False),
    help="Models directory (default: <repo>/models or $HBD_ROOT/models).",
)


def _needed(config: str | None, all_files: bool) -> list[str] | None:
    from humming_bird_detection.models import registry  # noqa: PLC0415

    if all_files:
        return None
    try:
        return registry.required_files(load_config(config))
    except (KeyError, ValueError) as e:
        raise click.ClickException(str(e)) from e


@models.command("download")
@_DEST_OPT
@_CONFIG_OPT
@click.option(
    "--all",
    "all_files",
    is_flag=True,
    default=False,
    help="Fetch every released file (all architectures and seeds), not only "
    "those the configuration uses.",
)
@click.option(
    "--role",
    "roles",
    multiple=True,
    type=click.Choice(["detector", "classifier"]),
    help="Only this model (repeatable).",
)
def models_download(
    dest: str | None, config: str | None, all_files: bool, roles: tuple[str, ...]
) -> None:
    """Fetch the released weights the configuration uses and verify their SHA-256."""
    from humming_bird_detection.models import registry  # noqa: PLC0415

    try:
        registry.download(
            Path(dest) if dest else None,
            roles=list(roles) or None,
            echo=click.echo,
            files=_needed(config, all_files),
        )
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    click.echo("All requested model files are present and verified.")


@models.command("check")
@_DEST_OPT
@_CONFIG_OPT
def models_check(dest: str | None, config: str | None) -> None:
    """List the released weight files; fail if one the configuration uses is not intact."""
    from humming_bird_detection.models import registry  # noqa: PLC0415

    reg = registry.load_registry()
    needed = set(_needed(config, False) or [])
    click.echo(f"Release {reg.get('release')}  (* = used by the configuration)")
    rows = registry.check(Path(dest) if dest else None)
    for r in rows:
        mark = "*" if r["file"] in needed else " "
        click.echo(f"{mark} {r['status']:8s} {r['role']:10s} {r['path']}")
    if any(r["status"] != "ok" for r in rows if r["file"] in needed):
        click.echo("Run `hbd models download` to fetch missing or corrupt files.")
        sys.exit(1)
