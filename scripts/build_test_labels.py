"""Build photo-level ground-truth labels for a test image directory.

Combines the pipeline's per-photo output with a manual review of its errors
(SPECS.md F3).  The review lists only the photos the pipeline got wrong, so
every other photo keeps the pipeline's verdict.

Label per photo:
    hummingbird  at least one hummingbird in the photo
    other        birds present, none of them a hummingbird
    none         no bird

Review format (Markdown):
    ## Non-hummingbird in photo -> not recognized     → other
    ## Hummingbird in photo -> not recognized         → hummingbird
    ## No Bird in photo -> flagged as hummingbird     → none
    - <filename>
    :                     (all files numbered between the neighbouring entries)
    - <filename>

A listed filename whose camera prefix does not exist is resolved to the one
existing file with the same WSCT number (the review used `03_` for frames of
cameras 4 and 5).  Ambiguous or missing numbers raise an error.

Usage:
    python scripts/build_test_labels.py \\
        --images data/raw/test_data \\
        --predictions output/test_data_run/observations_per_photo.csv \\
        --review output/test_data_run/manual-review.md \\
        --override 05_WSCT0399.JPG=hummingbird \\
        --out data/interim/test_data_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

LABELS = ("hummingbird", "other", "none")
_SECTION_LABEL = {
    "non-hummingbird in photo": "other",
    "hummingbird in photo": "hummingbird",
    "no bird in photo": "none",
}
_NUM = re.compile(r"WSCT(\d+)", re.IGNORECASE)


def _wsct(name: str) -> int:
    m = _NUM.search(name)
    if m is None:
        raise ValueError(f"No WSCT number in filename '{name}'")
    return int(m.group(1))


def _resolve(name: str, files: list[str]) -> str:
    if name in files:
        return name
    matches = [f for f in files if _wsct(f) == _wsct(name)]
    if len(matches) != 1:
        raise ValueError(
            f"Cannot resolve '{name}': {len(matches)} files share its WSCT number"
        )
    return matches[0]


def parse_review(text: str, files: list[str]) -> dict[str, str]:
    """Return {filename: label} for every photo named or spanned in the review."""
    out: dict[str, str] = {}
    label: str | None = None
    entries: list[str | None] = []  # None marks a ':' range marker

    def _flush() -> None:
        for i, e in enumerate(entries):
            if e is None:
                if i == 0 or i == len(entries) - 1 or entries[i + 1] is None:
                    raise ValueError("':' range marker needs an entry on each side")
                a, b = entries[i - 1], entries[i + 1]
                prefix = a.split("_")[0]
                if b.split("_")[0] != prefix:
                    raise ValueError(f"Range {a}..{b} spans two cameras")
                lo, hi = _wsct(a), _wsct(b)
                for f in files:
                    if f.startswith(prefix + "_") and lo <= _wsct(f) <= hi:
                        out[f] = label
            else:
                out[e] = label
        entries.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("##"):
            _flush()
            head = line.lstrip("#").strip().lower()
            label = next(
                (lab for key, lab in _SECTION_LABEL.items() if head.startswith(key)),
                None,
            )
            continue
        if label is None:
            continue
        if line == ":":
            entries.append(None)
        elif line.startswith("- "):
            entries.append(_resolve(line[2:].strip(), files))
    _flush()
    return out


def pipeline_label(row: dict) -> str:
    if row["has_hummingbird"].strip().lower() == "true":
        return "hummingbird"
    return "other" if int(row["num_total_birds"]) > 0 else "none"


def build_labels(
    files: list[str],
    predictions: list[dict],
    review_text: str,
    overrides: dict[str, str],
) -> list[dict]:
    pred = {r["filename"]: pipeline_label(r) for r in predictions}
    review = parse_review(review_text, files)
    rows = []
    for f in files:
        label, source = pred.get(f, "none"), "pipeline"
        if f in review:
            label, source = review[f], "review"
        if f in overrides:
            label, source = overrides[f], "override"
        rows.append(
            {
                "filename": f,
                "label": label,
                "has_bird": label != "none",
                "has_hummingbird": label == "hummingbird",
                "source": source,
            }
        )
    return rows


def _parse_override(s: str) -> tuple[str, str]:
    name, _, label = s.partition("=")
    if label not in LABELS:
        raise argparse.ArgumentTypeError(f"override label must be one of {LABELS}")
    return name, label


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--override", type=_parse_override, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    files = sorted(p.name for p in args.images.iterdir() if p.suffix.lower() == ".jpg")
    with args.predictions.open() as fh:
        predictions = list(csv.DictReader(fh))
    overrides = {_resolve(n, files): lab for n, lab in args.override}
    rows = build_labels(files, predictions, args.review.read_text(), overrides)

    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {lab: sum(r["label"] == lab for r in rows) for lab in LABELS}
    print(f"Wrote {len(rows)} rows to {args.out}: {counts}")


if __name__ == "__main__":
    main()
