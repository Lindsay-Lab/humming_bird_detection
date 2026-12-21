"""Self-contained HTML dashboard for one pipeline run (SPECS.md O2).

``build_dashboard(run_dir)`` reads ``photos.csv``, ``detections.csv`` and
``run.json`` from a run directory and writes ``dashboard.html`` beside them.
Figures are rendered with matplotlib and embedded as PNG data URIs, and so are
thumbnails of detections, so the file needs no server, no network and no other
files.

Statistical choices
-------------------
* **Photos are not an effort measure.** The cameras fire on motion, so wind
  moving the feeder produces photos. No statistic divides by photos taken.
* **Visit** = a hummingbird photo with ``is_duplicate = False``: the first
  hummingbird photo of a visit, per camera, as formed by the ``visits``
  configuration (``workflow/visits.py``; default: photos at most 60 s apart).
* **Effort** = camera deployment time, taken as the span from a camera's
  first to its last photo, counted in camera-hours. Assumes the camera worked
  throughout that span; a camera that stopped mid-span would lower the rates.
* **Rates** = visits per camera-day. Their uncertainty is a bootstrap over
  days (days, not photos, are the resampling unit, because photos within a
  burst are not independent), shown only when a camera has at least
  ``MIN_DAYS_FOR_CI`` days.

The numeric content is computed by small pure functions so it can be tested
and reused without rendering. Plots follow Tufte's rules (adopted skill
``tufte-data-viz``): off-white background, serif type, no top/right spines,
range-frame axes, direct labels instead of legends, gray with one accent.
"""

from __future__ import annotations

import base64
import io
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Classifier outputs in this band count as uncertain and are offered for review.
UNCERTAIN_BAND = (0.2, 0.8)
# Bootstrap intervals need enough days to mean anything.
MIN_DAYS_FOR_CI = 5
BOOTSTRAP_REPS = 2000
# Rates from less recording than this are marked unreliable (one visit in half
# a day reads as two per day).
MIN_CAMERA_DAYS_FOR_RATE = 1.0
BOOTSTRAP_SEED = 0

# Tufte palette (tufte-data-viz, typography-and-color): gray first, one accent.
BG = "#fffff8"
TEXT = "#111111"
TEXT2 = "#666666"
TEXT3 = "#999999"
AXIS = "#cccccc"
GRAY = "#7a7a7a"
LIGHT = "#cfcfcf"
ACCENT = "#e41a1c"  # hummingbirds
SERIF = ["Palatino", "Palatino Linotype", "Book Antiqua", "Georgia", "DejaVu Serif"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def load_run(run_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    run_dir = Path(run_dir)
    photos = pd.read_csv(run_dir / "photos.csv")
    det_path = run_dir / "detections.csv"
    birds = (
        pd.read_csv(det_path)
        if det_path.exists() and det_path.stat().st_size
        else pd.DataFrame()
    )
    rec_path = run_dir / "run.json"
    record = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    for col in (
        "has_bird",
        "has_hummingbird",
        "is_duplicate",
        "is_suspected_duplicate",
    ):
        if col in photos:
            photos[col] = _as_bool(photos[col])
    if "is_duplicate" not in photos:
        photos["is_duplicate"] = False
    photos["dt"] = pd.to_datetime(photos.get("datetime"), errors="coerce")
    photos["camera"] = photos["camera"].fillna("unknown camera")
    if not birds.empty and "class" in birds:
        # Boxes the classifier called no_bird are detector false positives.
        birds = birds[birds["class"] != "no_bird"].reset_index(drop=True)
    if not birds.empty and "is_hummingbird" in birds:
        birds["is_hummingbird"] = _as_bool(birds["is_hummingbird"])
    return photos, birds, record


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def visit_flags(photos: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(hummingbird visit, other-bird visit) per photo: first photo of a burst."""
    first = ~photos["is_duplicate"]
    hb = photos["has_hummingbird"] & first
    other = photos["has_bird"] & ~photos["has_hummingbird"] & first
    return hb, other


def deployment(photos: pd.DataFrame) -> pd.DataFrame:
    """Hour-by-hour deployment grid: one row per camera, calendar day and hour
    between the camera's first and last photo, with that hour's visits and
    photo count.

    Effort assumption: a camera is operating from its first to its last photo.
    The first and last hour count in full; for runs over many days that edge
    effect is negligible, for runs of one or two days it is not.
    """
    hb, other = visit_flags(photos)
    p = photos.assign(_hb=hb, _other=other)
    p = p[p["dt"].notna()]
    rows = []
    for cam, g in p.groupby("camera", sort=True):
        start, end = g["dt"].min().floor("h"), g["dt"].max().floor("h")
        hours = pd.date_range(start, end, freq="h")
        key = g["dt"].dt.floor("h")
        grid = pd.DataFrame({"camera": cam, "hour_start": hours})
        grid["hb_visits"] = (
            grid["hour_start"]
            .map(g.loc[g["_hb"], "dt"].dt.floor("h").value_counts())
            .fillna(0)
        )
        grid["other_visits"] = (
            grid["hour_start"]
            .map(g.loc[g["_other"], "dt"].dt.floor("h").value_counts())
            .fillna(0)
        )
        grid["photos"] = grid["hour_start"].map(key.value_counts()).fillna(0)
        rows.append(grid)
    if not rows:
        return pd.DataFrame(
            columns=[
                "camera",
                "hour_start",
                "hb_visits",
                "other_visits",
                "photos",
                "day",
                "hour",
            ]
        )
    out = pd.concat(rows, ignore_index=True)
    out["day"] = out["hour_start"].dt.normalize()
    out["hour"] = out["hour_start"].dt.hour
    for c in ("hb_visits", "other_visits", "photos"):
        out[c] = out[c].astype(int)
    return out


def daily_table(dep: pd.DataFrame) -> pd.DataFrame:
    """Per camera and day: deployed hours, visits, photos."""
    if dep.empty:
        return pd.DataFrame(
            columns=["camera", "day", "hours", "hb_visits", "other_visits", "photos"]
        )
    return (
        dep.groupby(["camera", "day"])
        .agg(
            hours=("hour", "size"),
            hb_visits=("hb_visits", "sum"),
            other_visits=("other_visits", "sum"),
            photos=("photos", "sum"),
        )
        .reset_index()
    )


def bootstrap_rate(
    visits: np.ndarray,
    hours: np.ndarray,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95 % percentile interval of visits per 24 h, resampling days."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(visits), size=(reps, len(visits)))
    rates = visits[idx].sum(axis=1) / hours[idx].sum(axis=1) * 24
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(lo), float(hi)


def per_camera_table(photos: pd.DataFrame) -> pd.DataFrame:
    hb, other = visit_flags(photos)
    daily = daily_table(deployment(photos))
    rows = []
    for cam, g in photos.groupby("camera", sort=True):
        d = daily[daily["camera"] == cam]
        hours = float(d["hours"].sum())
        visits = int(hb[g.index].sum())
        timed_visits = int(d["hb_visits"].sum())
        rate = timed_visits / hours * 24 if hours else float("nan")
        lo = hi = float("nan")
        if len(d) >= MIN_DAYS_FOR_CI:
            lo, hi = bootstrap_rate(
                d["hb_visits"].to_numpy(float), d["hours"].to_numpy(float)
            )
        rows.append(
            {
                "camera": cam,
                "first": g["dt"].min(),
                "last": g["dt"].max(),
                "camera_days": hours / 24,
                "days_without_photos": int((d["photos"] == 0).sum()),
                "photos": len(g),
                "hummingbird_photos": int(g["has_hummingbird"].sum()),
                "hummingbird_visits": visits,
                "visits_per_day": rate,
                "rate_reliable": hours / 24 >= MIN_CAMERA_DAYS_FOR_RATE,
                "ci_low": lo,
                "ci_high": hi,
                "other_bird_visits": int(other[g.index].sum()),
                "blank_photos": int((~g["has_bird"]).sum()),
                "data_issues": int(
                    g["status"].isin(["unreadable", "error", "ocr_incomplete"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def hourly_rates(dep: pd.DataFrame) -> pd.DataFrame:
    """Per hour of day, all cameras pooled: visits per camera-day deployed in that hour."""
    out = pd.DataFrame({"hour": range(24)})
    if dep.empty:
        return out.assign(
            camera_days=0,
            hb_visits=0,
            other_visits=0,
            hb_rate=np.nan,
            other_rate=np.nan,
        )
    g = dep.groupby("hour").agg(
        camera_days=("hour", "size"),
        hb_visits=("hb_visits", "sum"),
        other_visits=("other_visits", "sum"),
    )
    out = out.join(g, on="hour").fillna(
        {"camera_days": 0, "hb_visits": 0, "other_visits": 0}
    )
    denom = out["camera_days"].replace(0, np.nan)
    out["hb_rate"] = out["hb_visits"] / denom
    out["other_rate"] = out["other_visits"] / denom
    return out


def key_figures(photos: pd.DataFrame, birds: pd.DataFrame) -> dict[str, Any]:
    n = len(photos)
    status = (
        photos["status"].value_counts() if "status" in photos else pd.Series(dtype=int)
    )
    issues = int(
        sum(status.get(s, 0) for s in ("unreadable", "error", "ocr_incomplete"))
    )
    hb, other = visit_flags(photos)
    cams = per_camera_table(photos)
    camera_days = float(cams["camera_days"].sum()) if not cams.empty else 0.0
    dep_visits = int(daily_table(deployment(photos))["hb_visits"].sum())
    uncertain = 0
    if not birds.empty and "classification_confidence" in birds:
        p = birds["classification_confidence"]
        uncertain = int(((p >= UNCERTAIN_BAND[0]) & (p <= UNCERTAIN_BAND[1])).sum())
    return {
        "photos": n,
        "photos_with_bird": int(photos["has_bird"].sum()),
        "photos_with_hummingbird": int(photos["has_hummingbird"].sum()),
        "photos_blank": int((~photos["has_bird"]).sum()),
        "hummingbird_visits": int(hb.sum()),
        "other_bird_visits": int(other.sum()),
        "visits_per_camera_day": (
            dep_visits / camera_days if camera_days else float("nan")
        ),
        "camera_days": camera_days,
        "bird_detections": int(len(birds)),
        "uncertain_classifications": uncertain,
        "data_issues": issues,
        "status_counts": {str(k): int(v) for k, v in status.items()},
        "cameras": int(photos["camera"].nunique()),
        "first": photos["dt"].min(),
        "last": photos["dt"].max(),
    }


def review_candidates(
    birds: pd.DataFrame,
    n_uncertain: int = 24,
    n_sample: int = 12,
    n_low: int = 12,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Uncertain classifications (closest to 0.5 first), a sample of confident
    hummingbirds, and the detections the detector was least sure of (the most
    likely false positives)."""
    if birds.empty or "classification_confidence" not in birds:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    p = birds["classification_confidence"]
    unc = birds[(p >= UNCERTAIN_BAND[0]) & (p <= UNCERTAIN_BAND[1])].copy()
    unc = unc.assign(_d=(unc["classification_confidence"] - 0.5).abs()).sort_values(
        "_d"
    )
    hb = birds[birds["is_hummingbird"] & (p > UNCERTAIN_BAND[1])]
    sample = hb.sample(min(n_sample, len(hb)), random_state=seed) if len(hb) else hb
    low = birds.nsmallest(min(n_low, len(birds)), "detection_confidence")
    return unc.head(n_uncertain).drop(columns="_d"), sample, low


# ---------------------------------------------------------------------------
# Findings: one computed sentence per chart (titles state what the data shows)
# ---------------------------------------------------------------------------


def _fmt_rate(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"


def findings(
    kf: dict, cams: pd.DataFrame, hourly: pd.DataFrame, daily: pd.DataFrame
) -> dict:
    out = {}
    if not daily.empty and daily["hb_visits"].sum() > 0:
        top = daily.sort_values("hb_visits", ascending=False).iloc[0]
        out["daily"] = (
            f"The busiest day was {top['day']:%d %b %Y} at {top['camera'].title()}, "
            f"with {int(top['hb_visits'])} visits."
        )
    rated = hourly[hourly["camera_days"] > 0]
    if not rated.empty and rated["hb_visits"].sum() > 0:
        top = rated.sort_values("hb_rate", ascending=False).iloc[0]
        out["hourly"] = (
            f"Visits peaked between {int(top['hour']):02d}:00 and "
            f"{int(top['hour']) + 1:02d}:00, at {top['hb_rate']:.1f} per camera-day."
        )
    c = (
        cams[cams.get("rate_reliable", True) & cams["visits_per_day"].notna()]
        if len(cams)
        else cams
    )
    if len(c) > 1:
        c = c.sort_values("visits_per_day", ascending=False)
        out["cameras"] = (
            f"{c.iloc[0]['camera'].title()} had the most visits per day "
            f"({_fmt_rate(c.iloc[0]['visits_per_day'])}), "
            f"{c.iloc[-1]['camera'].title()} the fewest "
            f"({_fmt_rate(c.iloc[-1]['visits_per_day'])})."
        )
    return out


# ---------------------------------------------------------------------------
# Figures (tufte-data-viz: rules/matplotlib.md)
# ---------------------------------------------------------------------------


def _plt():
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": SERIF,
            "font.size": 10,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.labelcolor": TEXT2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "xtick.color": TEXT3,
            "ytick.color": TEXT3,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "legend.frameon": False,
        }
    )
    return plt


def _fig_to_uri(fig) -> str:
    import matplotlib.pyplot as plt  # noqa: PLC0415

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _range_frame(ax, x=None, y=None):
    if x is not None and len(x):
        ax.spines["bottom"].set_bounds(min(x), max(x))
    if y is not None and len(y):
        ax.spines["left"].set_bounds(min(y), max(y))


def fig_daily(daily: pd.DataFrame) -> str | None:
    """Small multiples: hummingbird visits per day per camera, same scale."""
    if daily.empty:
        return None
    import matplotlib.dates as mdates  # noqa: PLC0415

    plt = _plt()
    cams = sorted(daily["camera"].unique())
    ymax = max(1, int(daily[["hb_visits", "other_visits"]].to_numpy().max()))
    x0, x1 = daily["day"].min(), daily["day"].max()
    fig, axes = plt.subplots(
        len(cams), 1, figsize=(9, 1.5 * len(cams) + 0.4), sharex=True, squeeze=False
    )
    hb_top = daily.loc[daily["hb_visits"].idxmax()]
    other_top = daily.loc[daily["other_visits"].idxmax()]
    for ax, cam in zip(axes[:, 0], cams):
        d = daily[daily["camera"] == cam]
        ax.bar(d["day"], d["hb_visits"], width=0.7, color=ACCENT)
        o = d[d["other_visits"] > 0]
        ax.plot(
            o["day"],
            o["other_visits"],
            ls="none",
            marker="_",
            ms=9,
            mew=1.4,
            color=GRAY,
        )
        nophoto = d[d["photos"] == 0]
        ax.plot(
            nophoto["day"],
            [-0.06 * ymax] * len(nophoto),
            ls="none",
            marker="x",
            ms=4,
            color=TEXT3,
            clip_on=False,
        )
        ax.set_ylim(0, ymax * 1.1)
        ax.set_yticks([0, ymax])
        ax.set_xlim(x0 - pd.Timedelta(hours=18), x1 + pd.Timedelta(hours=18))
        _range_frame(ax, x=[mdates.date2num(x0), mdates.date2num(x1)], y=[0, ymax])
        ax.text(
            0.0, 1.02, cam.title(), transform=ax.transAxes, color=TEXT, fontsize=10
        )
        # Direct labels instead of a legend, beside the largest value of each series.
        if cam == hb_top["camera"] and hb_top["hb_visits"] > 0:
            ax.annotate(
                "hummingbird visits",
                (hb_top["day"], hb_top["hb_visits"]),
                xytext=(-12, -2),
                textcoords="offset points",
                color=ACCENT,
                fontsize=9,
                ha="right",
                va="top",
            )
        if cam == other_top["camera"] and other_top["other_visits"] > 0:
            ax.annotate(
                "other-bird visits",
                (other_top["day"], other_top["other_visits"]),
                xytext=(10, 0),
                textcoords="offset points",
                color=GRAY,
                fontsize=9,
                va="center",
            )
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.subplots_adjust(hspace=0.55)
    return _fig_to_uri(fig)


def fig_hourly(hourly: pd.DataFrame) -> str | None:
    rated = hourly[hourly["camera_days"] > 0]
    if rated.empty or rated["hb_visits"].sum() + rated["other_visits"].sum() == 0:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar(rated["hour"], rated["hb_rate"], width=0.75, color=ACCENT)
    o = rated[rated["other_rate"] > 0]
    ax.plot(
        o["hour"], o["other_rate"], ls="none", marker="_", ms=10, mew=1.4, color=GRAY
    )
    top = float(np.nanmax(rated[["hb_rate", "other_rate"]].to_numpy()))
    ax.set_xlim(-0.8, 23.8)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_ylabel("visits per camera-day")
    _range_frame(ax, x=[0, 23], y=[0, top])
    h = int(rated.loc[rated["hb_rate"].idxmax(), "hour"])
    ax.annotate(
        "hummingbirds",
        (h, rated["hb_rate"].max()),
        xytext=(10, -4),
        textcoords="offset points",
        color=ACCENT,
        fontsize=9,
        va="top",
    )
    if rated["other_visits"].sum() > 0:
        k = int(rated.loc[rated["other_rate"].idxmax(), "hour"])
        ax.annotate(
            "other birds",
            (k, rated["other_rate"].max()),
            xytext=(-10, 0),
            textcoords="offset points",
            color=GRAY,
            fontsize=9,
            ha="right",
            va="center",
        )
    return _fig_to_uri(fig)


def fig_cameras(cams: pd.DataFrame) -> str | None:
    """Dot plot of visits per camera-day, sorted, with bootstrap intervals."""
    c = cams[cams["visits_per_day"].notna()].sort_values("visits_per_day")
    if len(c) < 2:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(c) + 0.9))
    y = np.arange(len(c))
    has_ci = c["ci_low"].notna().to_numpy()
    ax.hlines(y[has_ci], c["ci_low"][has_ci], c["ci_high"][has_ci], color=LIGHT, lw=3)
    rel = c["rate_reliable"].to_numpy(bool)
    ax.plot(c["visits_per_day"][rel], y[rel], "o", color=ACCENT, ms=5)
    ax.plot(c["visits_per_day"][~rel], y[~rel], "o", mfc=BG, mec=ACCENT, mew=1, ms=5)
    for yi, (_, r) in zip(y, c.iterrows()):
        right = r["ci_high"] if not math.isnan(r["ci_high"]) else r["visits_per_day"]
        note = (
            ""
            if r["rate_reliable"]
            else f"  ({r['camera_days']:.1f} camera-days, unreliable)"
        )
        ax.text(
            right,
            yi,
            f"  {r['visits_per_day']:.1f}{note}",
            va="center",
            color=TEXT2,
            fontsize=9,
        )
    ax.set_yticks(y, [s.title() for s in c["camera"]], color=TEXT)
    ax.set_ylim(-0.6, len(c) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xmax = float(np.nanmax(c[["visits_per_day", "ci_high"]].to_numpy())) or 1.0
    ax.set_xlim(0, xmax * 1.35)
    _range_frame(ax, x=[0, xmax])
    ax.set_xlabel("hummingbird visits per camera-day")
    return _fig_to_uri(fig)


def fig_temperature(photos: pd.DataFrame) -> str | None:
    t = pd.to_numeric(photos.get("temperature"), errors="coerce")
    hb, _ = visit_flags(photos)
    ok = t.notna() & photos["dt"].notna()
    if ok.sum() < 5 or (ok & hb).sum() == 0:
        return None
    plt = _plt()
    hour = photos["dt"].dt.hour + photos["dt"].dt.minute / 60
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(hour[ok & ~hb], t[ok & ~hb], "o", ms=2.5, color=LIGHT)
    ax.plot(hour[ok & hb], t[ok & hb], "o", ms=4, color=ACCENT)
    ax.set_xlim(-0.5, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylabel("°F (camera sensor)")
    _range_frame(ax, x=[hour[ok].min(), hour[ok].max()], y=[t[ok].min(), t[ok].max()])
    i = t[ok & hb].idxmax()
    ax.annotate(
        "hummingbird visits",
        (hour[i], t[i]),
        xytext=(8, 4),
        textcoords="offset points",
        color=ACCENT,
        fontsize=9,
    )
    j = hour[ok & ~hb].idxmin() if (ok & ~hb).any() else None
    if j is not None:  # earliest gray dot: the left margin is usually empty
        ax.annotate(
            "other photos",
            (hour[j], t[j]),
            xytext=(-8, 0),
            textcoords="offset points",
            color=TEXT3,
            fontsize=9,
            ha="right",
            va="center",
        )
    return _fig_to_uri(fig)


def fig_confidence(birds: pd.DataFrame, det_threshold: float | None) -> str | None:
    if birds.empty:
        return None
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.8))
    bins = np.linspace(0, 1, 21)
    n1, _, _ = a1.hist(birds["detection_confidence"], bins=bins, color=GRAY)
    if det_threshold is not None:
        a1.axvline(det_threshold, color=TEXT2, lw=0.8, ls=(0, (2, 2)))
        a1.text(
            det_threshold,
            max(n1) * 1.02,
            f" threshold {det_threshold:g}",
            color=TEXT2,
            fontsize=8,
            va="bottom",
        )
    a1.set_xlabel("detection confidence")
    a1.set_ylabel("birds")
    a2.axvspan(*UNCERTAIN_BAND, color="#f2efe4", lw=0)
    n2, _, patches = a2.hist(birds["classification_confidence"], bins=bins, color=GRAY)
    for p, left in zip(patches, bins[:-1]):
        if left >= 0.5:
            p.set_facecolor(ACCENT)
    a2.text(
        np.mean(UNCERTAIN_BAND),
        max(n2) * 0.95,
        "uncertain",
        ha="center",
        color=TEXT3,
        fontsize=8,
    )
    a2.set_xlabel("P(hummingbird) from the classifier")
    for a, n in ((a1, n1), (a2, n2)):
        a.set_xlim(-0.02, 1.02)
        _range_frame(a, x=[0, 1], y=[0, max(n)])
    return _fig_to_uri(fig)


# ---------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------


def _thumb(input_dir: Path | None, row: pd.Series, size: int = 180) -> str | None:
    """Embedded crop of one detection, or None when the photo is not reachable."""
    if input_dir is None:
        return None
    path = input_dir / str(row["filename"])
    if not path.exists():
        return None
    import cv2  # noqa: PLC0415

    img = cv2.imread(str(path))
    if img is None:
        return None
    x1, y1, x2, y2 = (
        int(row[c]) for c in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")
    )
    pad_x, pad_y = int(0.1 * (x2 - x1)), int(0.1 * (y2 - y1))
    crop = img[max(0, y1 - pad_y) : y2 + pad_y, max(0, x1 - pad_x) : x2 + pad_x]
    if crop.size == 0:
        return None
    s = size / max(crop.shape[:2])
    crop = cv2.resize(
        crop,
        (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
        interpolation=cv2.INTER_AREA,
    )
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return (
        "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        if ok
        else None
    )


def _gallery(input_dir: Path | None, rows: pd.DataFrame) -> list[dict]:
    items = []
    for _, r in rows.iterrows():
        items.append(
            {
                "filename": r["filename"],
                "uri": _thumb(input_dir, r),
                "det": float(r["detection_confidence"]),
                "p_hb": float(r["classification_confidence"]),
                "label": "hummingbird" if r["is_hummingbird"] else "other",
                "when": " ".join(
                    str(r[c]) for c in ("date", "time") if pd.notna(r.get(c))
                ),
                "camera": (
                    str(r.get("camera")).title() if pd.notna(r.get("camera")) else ""
                ),
            }
        )
    return items


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _fmt_dt(x) -> str:
    return x.strftime("%d %b %Y %H:%M") if pd.notna(x) else "–"


def build_dashboard(
    run_dir: str | Path,
    out: str | Path | None = None,
    images: str | Path | None = None,
) -> Path:
    """Render ``dashboard.html`` for the run in *run_dir*; return its path."""
    from jinja2 import Environment, PackageLoader, select_autoescape  # noqa: PLC0415

    run_dir = Path(run_dir)
    photos, birds, record = load_run(run_dir)
    kf = key_figures(photos, birds)
    dep = deployment(photos)
    daily = daily_table(dep)
    cams = per_camera_table(photos)
    hourly = hourly_rates(dep)
    cfg = record.get("config", {})
    det_t = cfg.get("detector", {}).get("confidence_threshold")
    window = cfg.get("deduplication", {}).get("window_seconds")
    if images is not None:
        input_dir = Path(images)
    else:
        input_dir = Path(record["input_dir"]) if record.get("input_dir") else None
    if input_dir is not None and not input_dir.is_dir():
        input_dir = None
    uncertain, sample, low = review_candidates(birds)
    unc_tiles, sample_tiles = _gallery(input_dir, uncertain), _gallery(
        input_dir, sample
    )
    low_tiles = _gallery(input_dir, low)
    tiles = unc_tiles + sample_tiles + low_tiles
    images_available = not tiles or any(t["uri"] for t in tiles)

    figures = {
        "daily": fig_daily(daily),
        "hourly": fig_hourly(hourly),
        "cameras": fig_cameras(cams),
        "temperature": fig_temperature(photos),
        "confidence": fig_confidence(birds, det_t),
    }
    cam_rows = [
        {
            **r,
            "camera": str(r["camera"]).title(),
            "first": _fmt_dt(r["first"]),
            "last": _fmt_dt(r["last"]),
        }
        for r in cams.to_dict("records")
    ]
    env = Environment(
        loader=PackageLoader("humming_bird_detection.workflow", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
    )
    env.filters["num"] = lambda v: f"{v:,}" if isinstance(v, (int, np.integer)) else v
    env.filters["rate"] = _fmt_rate
    html = env.get_template("dashboard.html.j2").render(
        run_name=run_dir.name,
        generated=datetime.now().strftime("%d %b %Y %H:%M"),
        record=record,
        kf=kf,
        period=(_fmt_dt(kf["first"]), _fmt_dt(kf["last"])),
        cams=cam_rows,
        figures=figures,
        findings=findings(kf, cams, hourly, daily),
        uncertain=unc_tiles,
        sample=sample_tiles,
        low=low_tiles,
        images_available=images_available,
        uncertain_band=UNCERTAIN_BAND,
        min_days_for_ci=MIN_DAYS_FOR_CI,
        min_camera_days=f"{MIN_CAMERA_DAYS_FOR_RATE:g}",
        window=window,
        cfg=cfg,
        software=record.get("software", {}),
        models=record.get("models", {}),
        results=record.get("results", {}),
        warnings=record.get("warnings", {}),
    )
    dest = Path(out) if out else run_dir / "dashboard.html"
    dest.write_text(html, encoding="utf-8")
    return dest
