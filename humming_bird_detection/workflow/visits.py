"""Group bird photos into visits (SPECS.md V2).

A **visit** is a run of bird photos of one camera close together in time.
Two rules decide whether a photo continues the current visit:

``gap``
    the photo is at most ``max_gap_seconds`` after the previous photo of the
    visit (single linkage), and at most ``max_duration_seconds`` after the
    visit's first photo when that cap is set.
``window``
    the photo is at most ``window_seconds`` after the visit's first photo
    (the rule of the former ``deduplication`` section).

Photos whose time comes from the OCR strip (``time_source == "ocr"``) have
minute precision; a comparison that involves such a photo uses the fallback
rule (``fallback_rule``, ``fallback_seconds``; default: same camera-minute).
Within one timestamp, photos are ordered by file name (the camera counter).

With ``split_by_hummingbird`` photos with a hummingbird form visits only with
each other, and photos of other birds only with each other.  Without it, all
bird photos of a camera form visits together and ``hummingbird_rule`` decides
whether a visit is a hummingbird visit from the evidence of all its photos:

``any``       at least ``min_photos`` photos with a hummingbird
``majority``  more than half of the photos, and at least ``min_photos``
``mean_p``    mean over photos of the photo's highest P(hummingbird) at or
              above ``p_threshold``, and at least ``min_photos`` photos
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

RULES = ("gap", "window")
HB_RULES = ("any", "majority", "mean_p")

VISIT_COLUMNS = [
    "visit_id",
    "camera",
    "stream",
    "start",
    "end",
    "duration_seconds",
    "n_photos",
    "n_hummingbird_photos",
    "max_p_hummingbird",
    "mean_p_hummingbird",
    "is_hummingbird_visit",
    "rule",
    "time_source",
    "light",
    "first_photo",
]


@dataclass(frozen=True)
class VisitConfig:
    rule: str = "gap"
    max_gap_seconds: float = 60.0
    max_duration_seconds: float | None = None
    window_seconds: float = 18.0
    fallback_rule: str = "window"
    fallback_seconds: float = 59.0
    split_by_hummingbird: bool = True
    hummingbird_rule: str = "any"
    min_photos: int = 1
    p_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"visits.rule must be one of {RULES}, got {self.rule!r}")
        if self.fallback_rule not in RULES:
            raise ValueError(
                f"visits.fallback_rule must be one of {RULES}, got {self.fallback_rule!r}"
            )
        if self.hummingbird_rule not in HB_RULES:
            raise ValueError(
                f"visits.hummingbird_rule must be one of {HB_RULES}, "
                f"got {self.hummingbird_rule!r}"
            )
        if self.min_photos < 1:
            raise ValueError("visits.min_photos must be >= 1")


def visit_config(cfg: dict) -> VisitConfig | None:
    """Return the visit rule from *cfg*; None when visits are switched off.

    A ``visits`` section wins.  Without it, a legacy ``deduplication``
    section maps to ``rule: window`` with its ``window_seconds`` and
    ``split_by_hummingbird``.
    """
    if cfg.get("visits"):
        v = dict(cfg["visits"])
        if "p_threshold" not in v and "classifier" in cfg:
            v["p_threshold"] = float(
                cfg["classifier"].get("confidence_threshold", 0.5)
            )
        known = VisitConfig.__dataclass_fields__
        unknown = set(v) - set(known)
        if unknown:
            raise KeyError(f"Unknown visits keys: {sorted(unknown)}")
        return VisitConfig(**v)
    if cfg.get("deduplication"):
        d = cfg["deduplication"]
        return VisitConfig(
            rule="window",
            window_seconds=float(d.get("window_seconds", 18)),
            split_by_hummingbird=bool(d.get("split_by_hummingbird", True)),
        )
    return None


def _joins(
    vc: VisitConfig,
    t: pd.Timestamp,
    prev: pd.Timestamp,
    start: pd.Timestamp,
    precise: bool,
) -> tuple[bool, str]:
    """Whether a photo at *t* continues a visit; also the rule that decided."""
    if not precise:
        rule, limit = vc.fallback_rule, vc.fallback_seconds
        name = "fallback"
    else:
        rule = vc.rule
        limit = vc.max_gap_seconds if rule == "gap" else vc.window_seconds
        name = rule
    if rule == "gap":
        ok = (t - prev).total_seconds() <= limit
        if ok and precise and vc.max_duration_seconds is not None:
            ok = (t - start).total_seconds() <= vc.max_duration_seconds
    else:
        ok = (t - start).total_seconds() <= limit
    return ok, name


def _photo_p(birds: pd.DataFrame) -> pd.Series:
    """Highest P(hummingbird) per photo, from the bird-level table."""
    if birds is None or birds.empty:
        return pd.Series(dtype=float)
    col = "p_hummingbird" if "p_hummingbird" in birds else "classification_confidence"
    if col not in birds:
        return pd.Series(dtype=float)
    return birds.groupby(birds["filename"].astype(str))[col].max()


def _hb_call(vc: VisitConfig, n: int, n_hb: int, mean_p: float) -> bool:
    if n < vc.min_photos:
        return False
    if vc.hummingbird_rule == "any":
        return n_hb >= vc.min_photos
    if vc.hummingbird_rule == "majority":
        return n_hb * 2 > n
    return bool(pd.notna(mean_p) and mean_p >= vc.p_threshold)


def assign_visits(
    photos: pd.DataFrame, birds: pd.DataFrame | None, vc: VisitConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (photos with ``visit_id`` and ``is_duplicate``, visit table).

    Only bird photos (``has_bird``) belong to visits.  ``is_duplicate`` is
    true for every photo of a visit after its first.  Photos without a
    readable time form a visit of their own each.
    """
    photos = photos.copy()
    photos["visit_id"] = pd.Series(
        [None] * len(photos), index=photos.index, dtype=object
    )
    photos["is_duplicate"] = False
    if photos.empty or "has_bird" not in photos:
        return photos, pd.DataFrame(columns=VISIT_COLUMNS)

    p_photo = _photo_p(birds)
    bird = photos[photos["has_bird"].astype(bool)].copy()
    if bird.empty:
        return photos, pd.DataFrame(columns=VISIT_COLUMNS)
    bird["_t"] = pd.to_datetime(bird.get("datetime"), errors="coerce")
    src = (
        bird["time_source"]
        if "time_source" in bird
        else pd.Series("ocr", index=bird.index)
    )
    bird["_precise"] = src.astype(str).eq("exif")
    bird["_hb"] = bird["has_hummingbird"].astype(bool)
    bird["_p"] = bird["filename"].astype(str).map(p_photo)
    cam = bird["camera"] if "camera" in bird else pd.Series(None, index=bird.index)
    bird["_cam"] = cam.astype(object).where(cam.notna(), "")
    if vc.split_by_hummingbird:
        bird["_stream"] = bird["_hb"].map({True: "hummingbird", False: "other"})
    else:
        bird["_stream"] = "bird"
    bird = bird.sort_values(
        ["_cam", "_stream", "_t", "filename"], na_position="last", kind="stable"
    )

    visits: list[dict] = []
    members: dict = {}  # photo index -> visit_id

    def _close(cur: dict) -> None:
        idx = cur["idx"]
        g = bird.loc[idx]
        n, n_hb = len(g), int(g["_hb"].sum())
        mean_p = float(g["_p"].mean()) if g["_p"].notna().any() else float("nan")
        lights = g["light"].dropna() if "light" in g else pd.Series(dtype=object)
        visits.append(
            {
                "visit_id": cur["id"],
                "camera": cur["cam"] or None,
                "stream": cur["stream"],
                "start": cur["start"],
                "end": cur["prev"],
                "duration_seconds": (
                    (cur["prev"] - cur["start"]).total_seconds()
                    if pd.notna(cur["start"])
                    else None
                ),
                "n_photos": n,
                "n_hummingbird_photos": n_hb,
                "max_p_hummingbird": (
                    float(g["_p"].max()) if g["_p"].notna().any() else None
                ),
                "mean_p_hummingbird": None if pd.isna(mean_p) else mean_p,
                "is_hummingbird_visit": _hb_call(vc, n, n_hb, mean_p),
                "rule": "+".join(sorted(cur["rules"])) or None,
                "time_source": "exif" if g["_precise"].all() else "ocr",
                "light": lights.mode().iloc[0] if not lights.empty else None,
                "first_photo": str(g["filename"].iloc[0]),
            }
        )
        for i in idx:
            members[i] = cur["id"]

    counters: dict[tuple, int] = {}
    cur: dict | None = None
    for i, row in bird.iterrows():
        key = (row["_cam"], row["_stream"])
        t, precise = row["_t"], bool(row["_precise"])
        joined, rule = False, None
        if (
            cur is not None
            and cur["key"] == key
            and pd.notna(t)
            and pd.notna(cur["prev"])
        ):
            joined, rule = _joins(
                vc, t, cur["prev"], cur["start"], precise and cur["precise"]
            )
        if joined:
            cur["idx"].append(i)
            cur["prev"] = t
            cur["precise"] = precise
            cur["rules"].add(rule)
            continue
        if cur is not None:
            _close(cur)
        k = counters.get(key, 0)
        counters[key] = k + 1
        cur = {
            "key": key,
            "id": f"{row['_cam'] or 'unknown'}|{row['_stream']}|{k:05d}",
            "cam": row["_cam"],
            "stream": row["_stream"],
            "start": t,
            "prev": t,
            "precise": precise,
            "idx": [i],
            "rules": set(),
        }
    if cur is not None:
        _close(cur)

    photos.loc[list(members), "visit_id"] = pd.Series(members)
    first = {v["first_photo"] for v in visits}
    in_visit = photos["visit_id"].notna()
    photos.loc[in_visit, "is_duplicate"] = (
        ~photos.loc[in_visit, "filename"].astype(str).isin(first)
    )
    table = pd.DataFrame(visits, columns=VISIT_COLUMNS)
    for col in ("start", "end"):
        table[col] = pd.to_datetime(table[col]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    logger.info(
        "Visits (%s): %d visits from %d bird photos, %d hummingbird visits",
        vc.rule,
        len(table),
        len(bird),
        int(table["is_hummingbird_visit"].sum()) if len(table) else 0,
    )
    return photos, table
