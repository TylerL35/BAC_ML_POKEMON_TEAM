"""The pristine reference: a card's reference image -> nominal frame and border kind.

``from_image`` resizes the asset to the 1024 x 1430 analysis warp (which also
corrects the 0.7273 tcgdex asset aspect) after trimming a 1 px outline, then walks
inward from each side looking for the printed frame edge. The result feeds centering
(nominal frame position) and whitening (``border_kind``) in the measurement stage.

Real tcgdex assets differ from the synthetic cards in ways the frame-edge walk must
survive (see the task report):
* the card's rounded corners sit on a black background, so the border colour is
  measured on the *middle 60 %* of each side, away from the corners;
* the scan has a dome shading (edges darker than the centre), so the frame edge is
  located as the midpoint step between the outer border level and the inner art level
  rather than by an absolute flat-border delta-E threshold;
* the bottom border carries the copyright line, a transient bump inside the border
  that the midpoint step ignores and that is excluded from the foil-texture measure.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CANON_W = 1024
CANON_H = 1430
BACK_BAND_FRAC = 0.025
CORNER_RADIUS_MM = 3.0

# Frame-edge walk parameters (Task 6 Step 3).
_STRIP_FRAC = 0.015    # outer border-colour strip, as a fraction of the side
_SEARCH_FRAC = 0.12    # no edge within 12 % of the side -> no frame
_DE_THRESH = 12.0      # minimum border->art delta-E step that counts as a frame
_CONSECUTIVE = 3       # ...sustained for this many consecutive pixels
# Foil flag: standard deviation of (shading-detrended) L inside the border band.
# The brief says > 10 on raw L, but the dome shading alone puts raw L at ~16 for
# every smooth card; detrended L is ~0.9 for smooth borders and ~6 for the synthetic
# foil noise, so 3.0 separates the two (see the task report).
_FOIL_L_STD = 3.0


@dataclass
class PristineRef:
    canon_bgr: np.ndarray
    frame_frac: tuple[float, float, float, float] | None
    border_kind: str
    border_lab: tuple[float, float, float] | None
    corner_radius_mm: float


def _delta_e(lab: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """OpenCV-LAB delta-E (uint8 scale) from a (3,) reference."""
    d = lab.astype(np.float32) - ref.astype(np.float32)
    return np.sqrt(np.sum(d * d, axis=-1))


def _side_border_lab(lab: np.ndarray, side: str) -> np.ndarray:
    """Median LAB of the outer 1.5 % strip along the middle 60 % of one side.

    The corners are excluded because the card's rounded corners sit on a black
    background that would drag the median down.
    """
    h, w = lab.shape[:2]
    if side == "l":
        strip = lab[int(0.2 * h):int(0.8 * h), : max(1, int(round(_STRIP_FRAC * w)))]
    elif side == "r":
        strip = lab[int(0.2 * h):int(0.8 * h), w - max(1, int(round(_STRIP_FRAC * w))):]
    elif side == "t":
        strip = lab[: max(1, int(round(_STRIP_FRAC * h))), int(0.2 * w):int(0.8 * w)]
    else:  # "b"
        strip = lab[h - max(1, int(round(_STRIP_FRAC * h))):, int(0.2 * w):int(0.8 * w)]
    return np.median(strip.reshape(-1, 3), axis=0)


def _side_profile(lab: np.ndarray, side: str, ref_lab: np.ndarray) -> np.ndarray:
    """Mean delta-E per inward step, averaged over the side's middle 60 %.

    ``profile[d]`` is at distance ``d`` from the card edge (d = 0 at the edge).
    """
    h, w = lab.shape[:2]
    if side == "l":
        r0, r1 = int(0.2 * h), int(0.8 * h)
        return _delta_e(lab[r0:r1, :], ref_lab).mean(axis=0)
    if side == "r":
        r0, r1 = int(0.2 * h), int(0.8 * h)
        return _delta_e(lab[r0:r1, :], ref_lab).mean(axis=0)[::-1]
    if side == "t":
        c0, c1 = int(0.2 * w), int(0.8 * w)
        return _delta_e(lab[:, c0:c1], ref_lab).mean(axis=1)
    c0, c1 = int(0.2 * w), int(0.8 * w)
    return _delta_e(lab[:, c0:c1], ref_lab).mean(axis=1)[::-1]


def _find_edge(
    profile: np.ndarray, limit: int, strip_px: int, de_thresh: float
) -> int | None:
    """The printed frame edge, robust to dome shading and the bottom copyright line.

    The border and art levels are measured at the outer and inner ends of the search
    region; the frame edge is where the profile crosses their midpoint and stays above
    it for 3 steps. A step smaller than ``de_thresh`` means there is no frame (art runs
    to the edge), and the copyright line (a transient bump inside the bottom border,
    well below the art level) is skipped because it never reaches the midpoint.
    """
    limit = min(limit, len(profile) - _CONSECUTIVE)
    border_level = float(np.median(profile[:strip_px]))
    art_level = float(np.median(profile[limit - strip_px:limit]))
    if art_level - border_level < de_thresh:
        return None
    threshold = border_level + (art_level - border_level) / 2.0
    for d in range(limit):
        if all(profile[d + k] > threshold for k in range(_CONSECUTIVE)):
            return d
    return None


def _combined_border_lab(lab: np.ndarray) -> np.ndarray:
    """Median LAB over the four outer 1.5 % strips (middle 60 % of each) combined."""
    h, w = lab.shape[:2]
    sl = max(1, int(round(_STRIP_FRAC * w)))
    st = max(1, int(round(_STRIP_FRAC * h)))
    r0, r1 = int(0.2 * h), int(0.8 * h)
    c0, c1 = int(0.2 * w), int(0.8 * w)
    strips = [
        lab[r0:r1, :sl],
        lab[r0:r1, w - sl:],
        lab[:st, c0:c1],
        lab[h - st:, c0:c1],
    ]
    return np.median(np.concatenate([s.reshape(-1, 3) for s in strips], axis=0), axis=0)


def _band_l_std(lab: np.ndarray) -> float:
    """Standard deviation of L over the outer 1.5 % border strip, dome shading removed.

    The shading is a gradient along each side, so it is removed by subtracting the
    per-scanline mean before taking the standard deviation; what remains is the
    border's own texture (foil noise vs flat print). The strip is used rather than
    the whole edge-to-frame band so the blurry border/art transition (real assets)
    does not inflate the number.
    """
    h, w = lab.shape[:2]
    sl = max(1, int(round(_STRIP_FRAC * w)))
    st = max(1, int(round(_STRIP_FRAC * h)))
    r0, r1 = int(0.2 * h), int(0.8 * h)
    c0, c1 = int(0.2 * w), int(0.8 * w)
    lch = lab[..., 0]
    left = lch[r0:r1, :sl]
    right = lch[r0:r1, w - sl:]
    top = lch[:st, c0:c1]
    # The bottom border carries the copyright line, so it is excluded from the
    # texture measure; left/right/top are clean borders on every card.
    parts = [
        (left - left.mean(axis=1, keepdims=True)).ravel(),
        (right - right.mean(axis=1, keepdims=True)).ravel(),
        (top - top.mean(axis=0, keepdims=True)).ravel(),
    ]
    return float(np.std(np.concatenate(parts)))


def from_image(asset_bgr: np.ndarray) -> PristineRef:
    """Turn a card's reference image into its nominal frame position and border kind."""
    img = np.asarray(asset_bgr)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("pristine asset must be a 3-channel BGR image")
    if img.shape[0] > 2 and img.shape[1] > 2:
        img = img[1:-1, 1:-1]  # trim the 1 px outline

    canon = cv2.resize(img, (CANON_W, CANON_H), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(canon, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]

    edges: dict[str, int | None] = {}
    for side in ("l", "r", "t", "b"):
        border_lab = _side_border_lab(lab, side)
        profile = _side_profile(lab, side, border_lab)
        dim = w if side in ("l", "r") else h
        limit = int(round(_SEARCH_FRAC * dim))
        strip_px = max(1, int(round(_STRIP_FRAC * dim)))
        edges[side] = _find_edge(profile, limit, strip_px, _DE_THRESH)

    if all(e is None for e in edges.values()):
        return PristineRef(canon, None, "none", None, CORNER_RADIUS_MM)

    l, r, t, b = edges["l"], edges["r"], edges["t"], edges["b"]
    frame_frac = (
        (l / w) if l is not None else 0.0,
        (r / w) if r is not None else 0.0,
        (t / h) if t is not None else 0.0,
        (b / h) if b is not None else 0.0,
    )
    border_lab = tuple(float(v) for v in _combined_border_lab(lab))
    kind = "foil" if _band_l_std(lab) > _FOIL_L_STD else "plain"
    return PristineRef(canon, frame_frac, kind, border_lab, CORNER_RADIUS_MM)


def load_pristine(path: Path) -> PristineRef:
    """Load a pristine asset (webp/png/jpg) from ``path`` and analyse it."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read pristine asset: {path}")
    return from_image(img)
