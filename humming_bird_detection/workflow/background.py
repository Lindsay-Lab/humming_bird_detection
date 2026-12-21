"""Optional background filter for detector boxes (SPECS.md V3).

The cameras do not move, so an object that is in the frame in the photos
before and after a photo is part of the scene: the feeder's glass, a wall
edge, a shadow.  For each photo with detections the filter builds a
background as the per-pixel median of ``k`` other photos of the same camera
and the same light regime (day or night), taken at least
``min_separation_seconds`` and at most ``max_span_seconds`` away.  A box
whose pixels barely differ from that background is dropped.

Safety rules, because a dropped hummingbird is a missed visit:

* fail open: with fewer than ``min_neighbours`` usable photos the box is kept
  (``bg_status = too_few_neighbours``);
* boxes with detection confidence at or above ``protect_confidence`` are
  always kept (``bg_status = protected``); real birds scored about 0.9 on
  camera 1, false positives at most 0.52 except one blurred shape (0.78);
* ``min_separation_seconds`` keeps the photos of the same burst out of the
  background, so a bird that perches for a while is not part of it.

Night photos (flash fired, or grey / dark frames) are compared only with
night photos, day photos only with day photos.  Images are decoded at
reduced size (JPEG draft mode), so a background costs a few small decodes.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from humming_bird_detection.data.metadata import light_regime, read_exif

logger = logging.getLogger(__name__)

STATUS_OFF = "off"
STATUS_KEPT = "kept"
STATUS_DROPPED = "dropped"
STATUS_PROTECTED = "protected"
STATUS_FEW = "too_few_neighbours"


@dataclass(frozen=True)
class BackgroundConfig:
    enabled: bool = False
    k: int = 8
    min_neighbours: int = 4
    min_separation_seconds: float = 120.0
    max_span_seconds: float = 1800.0
    thumb_width: int = 544
    pixel_threshold: float = 0.10
    min_changed_fraction: float = 0.05
    protect_confidence: float = 0.7
    cache_size: int = 256

    @classmethod
    def from_cfg(cls, cfg: dict) -> BackgroundConfig:
        """Read the ``background_filter`` section; missing section = disabled."""
        sec = dict(cfg.get("background_filter") or {})
        unknown = set(sec) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"Unknown background_filter keys: {sorted(unknown)}")
        return cls(**sec)


@dataclass
class _Entry:
    path: Path
    camera: str
    time: float | None  # POSIX seconds
    order: int  # position in (camera, time, name) order
    flash: bool | None
    light: str | None = None  # filled lazily from the thumbnail when needed


class BackgroundFilter:
    """Decide for each detector box whether it differs from the scene background."""

    def __init__(
        self,
        paths: list[Path],
        bc: BackgroundConfig,
        margin_px: int,
        night_saturation: float = 0.05,
        night_brightness: float = 0.15,
    ) -> None:
        self.bc = bc
        self.margin_px = int(margin_px)
        self.night_saturation = night_saturation
        self.night_brightness = night_brightness
        self._thumbs: OrderedDict[Path, tuple[np.ndarray, float]] = OrderedDict()
        entries = []
        for p in paths:
            info = read_exif(p)
            cam = info.camera or str(Path(p).parent)
            t = info.datetime.timestamp() if info.datetime else None
            entries.append(_Entry(Path(p), cam, t, 0, info.flash_fired))
        entries.sort(
            key=lambda e: (e.camera, e.time is None, e.time or 0.0, e.path.name)
        )
        self._by_cam: dict[str, list[_Entry]] = {}
        for e in entries:
            lst = self._by_cam.setdefault(e.camera, [])
            e.order = len(lst)
            lst.append(e)
        self._by_path = {e.path: e for e in entries}
        logger.info(
            "Background filter: indexed %d photos from %d camera(s)",
            len(entries),
            len(self._by_cam),
        )

    # ------------------------------------------------------------------
    def _thumb(self, path: Path) -> tuple[np.ndarray, float]:
        """(float32 RGB thumbnail without the metadata strip in 0-1, scale)."""
        hit = self._thumbs.get(path)
        if hit is not None:
            self._thumbs.move_to_end(path)
            return hit
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as im:
            full_w, full_h = im.size
            tw = self.bc.thumb_width
            th = max(1, round(full_h * tw / full_w))
            im.draft("RGB", (tw, th))
            arr = np.asarray(im.convert("RGB").resize((tw, th)), dtype=np.float32)
        scale = tw / full_w
        cut = int(round(self.margin_px * scale))
        if cut:
            arr = arr[:-cut]
        out = (arr / 255.0, scale)
        self._thumbs[path] = out
        if len(self._thumbs) > self.bc.cache_size:
            self._thumbs.popitem(last=False)
        return out

    def _light(self, e: _Entry) -> str | None:
        if e.light is None:
            if e.flash:
                e.light = "night"
            else:
                thumb, _ = self._thumb(e.path)
                bgr = (thumb[..., ::-1] * 255).astype(np.uint8)
                e.light = light_regime(
                    bgr, e.flash, self.night_saturation, self.night_brightness
                )
        return e.light

    def neighbours(self, path: Path) -> list[Path]:
        """Photos for the background of *path*: same camera and light, k nearest."""
        e = self._by_path.get(Path(path))
        if e is None:
            return []
        lst = self._by_cam[e.camera]
        light = self._light(e)
        cands: list[tuple[float, _Entry]] = []
        for o in lst:
            if o is e:
                continue
            if e.time is not None and o.time is not None:
                d = abs(o.time - e.time)
                if d < self.bc.min_separation_seconds or d > self.bc.max_span_seconds:
                    continue
            elif e.time is None and o.time is None:
                d = float(abs(o.order - e.order))  # file order when untimed
            else:
                continue
            cands.append((d, o))
        cands.sort(key=lambda x: x[0])
        out = []
        for _, o in cands:
            if self._light(o) == light:
                out.append(o.path)
                if len(out) == self.bc.k:
                    break
        return out

    def changed_fractions(
        self, path: Path, bboxes: list[tuple[int, int, int, int]]
    ) -> tuple[list[float | None], str | None]:
        """Changed-pixel fraction per box, or (Nones, status) when not computable."""
        nbs = self.neighbours(path)
        if len(nbs) < self.bc.min_neighbours:
            return [None] * len(bboxes), STATUS_FEW
        img, scale = self._thumb(Path(path))
        stack = [self._thumb(p)[0] for p in nbs]
        stack = [s for s in stack if s.shape == img.shape]
        if len(stack) < self.bc.min_neighbours:
            return [None] * len(bboxes), STATUS_FEW
        bg = np.median(np.stack(stack), axis=0)
        # Match global brightness, so a cloud passing does not count as change.
        gain = (np.median(bg) + 1e-3) / (np.median(img) + 1e-3)
        diff = np.abs(img * gain - bg).max(axis=2)
        changed = diff > self.bc.pixel_threshold
        h, w = changed.shape
        out: list[float | None] = []
        for x1, y1, x2, y2 in bboxes:
            a = max(0, min(w - 1, int(x1 * scale)))
            b = max(a + 1, min(w, int(np.ceil(x2 * scale))))
            c = max(0, min(h - 1, int(y1 * scale)))
            d = max(c + 1, min(h, int(np.ceil(y2 * scale))))
            out.append(float(changed[c:d, a:b].mean()))
        return out, None

    def decide(self, path: Path, detections: list) -> tuple[list, list[dict], int]:
        """Return (kept detections, per-kept-box info, number dropped)."""
        if not detections:
            return [], [], 0
        fracs, status = self.changed_fractions(
            Path(path), [d.bbox for d in detections]
        )
        kept, info, dropped = [], [], 0
        for det, frac in zip(detections, fracs):
            if status is not None:
                st = status
            elif det.confidence >= self.bc.protect_confidence:
                st = STATUS_PROTECTED
            elif frac < self.bc.min_changed_fraction:
                dropped += 1
                logger.info(
                    "Background filter dropped a box in %s (changed %.3f, det %.2f)",
                    Path(path).name,
                    frac,
                    det.confidence,
                )
                continue
            else:
                st = STATUS_KEPT
            kept.append(det)
            info.append({"bg_changed_fraction": frac, "bg_status": st})
        return kept, info, dropped
