"""Stage 4 regions: static card regions, per-region quality and gradability.

The card is cut into nine regions at native resolution: four corners, four edges and
the central surface. Each region is warped *straight from the source photo* with one
perspective transform into a canvas the size of the region, so nothing is ever
upscaled (the region canvas is at most as large as the region's footprint in the
native warp).

The region boxes live in the same 4 %-margin native-warp coordinate system that
``measure_photo`` builds (``warp_matrix(quad, (native_w, native_h),
margin_px=round(0.04 * native_h))``), so a tile's ``native_box`` lines up exactly with
``Measurement.whitening_mask`` and ``Measurement.outline_dev``.

* ``sharpness`` — Laplacian variance of the grey tile after downscaling so its long
  side is at most 256 (replaces the old uncalibrated global blur threshold).
* ``glare_frac`` — share of in-card pixels with LAB ``L > 250`` and a local (5 x 5)
  chroma standard deviation below 4.
* ``whitening_frac`` — mean of ``meas.whitening_mask`` over the tile's in-card pixels,
  ``None`` for ``surface_art`` or when the measurement has no whitening mask.
* ``outline_dev_mm`` — the largest signed outline deviation (in mm) whose point falls
  inside the tile, ``None`` for ``surface_art``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.geometry import warp_matrix
from cardlab.measure import Measurement
from cardlab.pristine import BACK_BAND_FRAC
from cardlab.register import Registration

REGION_NAMES = [
    "corner_tl", "corner_tr", "corner_bl", "corner_br",
    "edge_t", "edge_l", "edge_r", "edge_b",
    "surface_art",
]

_MARGIN_FRAC = 0.04          # same margin convention as measure._native_warp
_CORNER_FRAC = 0.14          # corner square side, as a fraction of the card height
_EDGE_BAND_FRAC = 0.06       # edge band width, as a fraction of the card height
_SURFACE_FRAC = 0.6          # surface_art is the central 60 % x 60 %
_CORNER_RADIUS_MM = 3.0

_MAX_SHARP_SIDE = 256
_GLARE_L_MIN = 250.0
_GLARE_CHROMA_STD_MAX = 4.0
_CARD_TILE_MIN_ROWS = 10


@dataclass
class RegionTile:
    name: str
    canonical_box: tuple[float, float, float, float]
    native_box: tuple[int, int, int, int]
    px: int
    image: np.ndarray
    mask: np.ndarray


def _rounded_rect_mask(
    x0: int, y0: int, x1: int, y1: int,
    cx: float, cy: float, hw: float, hh: float, r: float,
) -> np.ndarray:
    """Boolean mask of the rounded-rectangle card over the box ``(x0, y0, x1, y1)``.

    Coordinates are continuous native-warp pixels (the pixel centre of column ``j``,
    row ``i`` of the box is ``(x0 + j + 0.5, y0 + i + 0.5)``); the signed-distance
    formula matches ``measure._rounded_rect_signed_distance``.
    """
    w = x1 - x0
    h = y1 - y0
    xs = x0 + np.arange(w, dtype=np.float64) + 0.5
    ys = y0 + np.arange(h, dtype=np.float64) + 0.5
    px = xs[None, :]
    py = ys[:, None]
    dx = np.abs(px - cx) - (hw - r)
    dy = np.abs(py - cy) - (hh - r)
    outside = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2) - r
    inside = np.maximum(dx, dy)
    dist = np.where((dx > 0.0) | (dy > 0.0), outside, inside)
    return dist <= 0.0


def _warp_box(
    img: np.ndarray, box: tuple[int, int, int, int], inv_warp: np.ndarray
) -> np.ndarray:
    """Warp ``box`` (native-warp px) straight from ``img`` into a box-sized canvas."""
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    corners = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32
    ).reshape(-1, 1, 2)
    src = cv2.perspectiveTransform(corners, inv_warp).reshape(-1, 2).astype(np.float32)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, m, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def cut_regions(img: np.ndarray, reg: Registration, settings: Settings) -> list[RegionTile]:
    """Cut the nine card regions from ``img`` at native resolution.

    Boxes are in the 4 %-margin native-warp coordinate system, so ``native_box`` and
    the tile mask line up with ``measure_photo``'s ``whitening_mask``/``outline_dev``.
    """
    if reg.quad is None or reg.native_w is None or reg.native_h is None:
        return []

    native_w, native_h = reg.native_w, reg.native_h
    m = int(round(_MARGIN_FRAC * native_h))
    wm = warp_matrix(reg.quad, (native_w, native_h), margin_px=m)
    inv = np.linalg.inv(wm)

    left, top = m, m
    right, bottom = m + native_w, m + native_h
    cx = left + native_w / 2.0
    cy = top + native_h / 2.0
    hw = native_w / 2.0
    hh = native_h / 2.0
    radius = _CORNER_RADIUS_MM * (native_h / 88.0)

    corner_side = int(round(_CORNER_FRAC * native_h))
    band = int(round(_EDGE_BAND_FRAC * native_h))
    band_half = band / 2.0
    surf_w = int(round(_SURFACE_FRAC * native_w))
    surf_h = int(round(_SURFACE_FRAC * native_h))

    specs: list[tuple[str, tuple[int, int, int, int]]] = []

    # Corners: a square of side 0.14 * native_h centred on the corner.
    corner_centres = {
        "corner_tl": (left, top),
        "corner_tr": (right, top),
        "corner_bl": (left, bottom),
        "corner_br": (right, bottom),
    }
    for name in REGION_NAMES[:4]:
        ccx, ccy = corner_centres[name]
        x0 = int(round(ccx - corner_side / 2.0))
        y0 = int(round(ccy - corner_side / 2.0))
        specs.append((name, (x0, y0, x0 + corner_side, y0 + corner_side)))

    # Edges: the full side x a band 0.06 * native_h wide centred on the edge.
    specs.append(("edge_t", (left, int(round(top - band_half)), right, int(round(top - band_half)) + band)))
    specs.append(("edge_l", (int(round(left - band_half)), top, int(round(left - band_half)) + band, bottom)))
    specs.append(("edge_r", (int(round(right - band_half)), top, int(round(right - band_half)) + band, bottom)))
    specs.append(("edge_b", (left, int(round(bottom - band_half)), right, int(round(bottom - band_half)) + band)))

    # Surface art: the central 60 % x 60 %.
    sx0 = int(round(left + 0.2 * native_w))
    sy0 = int(round(top + 0.2 * native_h))
    specs.append(("surface_art", (sx0, sy0, sx0 + surf_w, sy0 + surf_h)))

    tiles: list[RegionTile] = []
    for name, (x0, y0, x1, y1) in specs:
        image = _warp_box(img, (x0, y0, x1, y1), inv)
        mask = _rounded_rect_mask(x0, y0, x1, y1, cx, cy, hw, hh, radius)
        canonical = (
            float((x0 - m) / native_w),
            float((y0 - m) / native_h),
            float((x1 - m) / native_w),
            float((y1 - m) / native_h),
        )
        px = int(min(x1 - x0, y1 - y0))
        tiles.append(RegionTile(name, canonical, (x0, y0, x1, y1), px, image, mask))
    return tiles


def _sharpness(image: np.ndarray) -> float:
    """Laplacian variance of the grey tile, downscaled so its long side is <= 256."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    long_side = max(h, w)
    if long_side > _MAX_SHARP_SIDE:
        scale = _MAX_SHARP_SIDE / long_side
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        grey = cv2.resize(grey, (nw, nh), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def _glare_frac(image: np.ndarray, mask: np.ndarray) -> float:
    """Share of in-card pixels that are bright (LAB L > 250) and low-chroma-locally."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    chroma = np.sqrt((lab[..., 1] - 128.0) ** 2 + (lab[..., 2] - 128.0) ** 2)
    mean_c = cv2.blur(chroma, (5, 5))
    mean_c2 = cv2.blur(chroma * chroma, (5, 5))
    var_c = mean_c2 - mean_c * mean_c
    std_c = np.sqrt(np.maximum(var_c, 0.0))
    glare = (L > _GLARE_L_MIN) & (std_c < _GLARE_CHROMA_STD_MAX)
    card = mask.astype(bool)
    if not card.any():
        return 0.0
    return float(glare[card].mean())


def _card_frame(tile: RegionTile) -> tuple[int, int, int]:
    """Recover ``(margin, native_w, native_h)`` from a tile's native/canonical boxes.

    ``cut_regions`` writes ``canonical_box = ((x - margin) / native_w, ...)``, so the
    box is invertible without widening ``tile_row``'s inputs: ``native_w =
    (x1 - x0) / (cx1 - cx0)`` and ``margin = x0 - cx0 * native_w`` (and the same for
    y / native_h). Both axes agree on the margin, so the average is taken.
    """
    x0, y0, x1, y1 = tile.native_box
    cx0, cy0, cx1, cy1 = tile.canonical_box
    nw = (x1 - x0) / (cx1 - cx0)
    nh = (y1 - y0) / (cy1 - cy0)
    m = ((x0 - cx0 * nw) + (y0 - cy0 * nh)) / 2.0
    return int(round(m)), int(round(nw)), int(round(nh))


def _frame_band_px(meas: Measurement, nw: int, nh: int) -> tuple[int, int, int, int] | None:
    """Border band widths ``(fl, fr, ft, fb)`` in native px, matching measure.py.

    Prefers ``meas.whitening_band`` (the nominal band ``measure_photo`` actually used
    to build ``whitening_mask``). Falls back to the measured ``borders_mm`` (converted
    at ``native_h / 88`` px per mm) or, for a back, the outer 2.5 % band. ``None``
    when the band cannot be determined.
    """
    if meas.whitening_band is not None:
        return meas.whitening_band
    if meas.borders_mm is not None:
        ppm = nh / 88.0
        l, r, t, b = meas.borders_mm
        return (int(round(l * ppm)), int(round(r * ppm)), int(round(t * ppm)), int(round(b * ppm)))
    if meas.centering_reason == "is_back":
        bl = max(1, int(round(BACK_BAND_FRAC * nw)))
        bt = max(1, int(round(BACK_BAND_FRAC * nh)))
        return (bl, bl, bt, bt)
    return None


def _border_band_mask(
    tile: RegionTile, m: int, nw: int, nh: int,
    fl: int, fr: int, ft: int, fb: int,
) -> np.ndarray:
    """Boolean mask (tile-shaped) of the four border bands from measure._band_slices."""
    x0, y0, x1, y1 = tile.native_box
    w = x1 - x0
    h = y1 - y0
    xs = x0 + np.arange(w, dtype=np.float64) + 0.5
    ys = y0 + np.arange(h, dtype=np.float64) + 0.5
    px = xs[None, :]
    py = ys[:, None]
    band = np.zeros((h, w), dtype=bool)
    band |= (px >= m) & (px < m + fl) & (py >= m) & (py < m + nh)
    band |= (px >= m + nw - fr) & (px < m + nw) & (py >= m) & (py < m + nh)
    band |= (py >= m) & (py < m + ft) & (px >= m) & (px < m + nw)
    band |= (py >= m + nh - fb) & (py < m + nh) & (px >= m) & (px < m + nw)
    return band


def _whitening_frac(tile: RegionTile, meas: Measurement) -> float | None:
    """Mean of ``meas.whitening_mask`` over the tile's border-band, in-card pixels."""
    if tile.name == "surface_art":
        return None
    wm = meas.whitening_mask
    if wm is None:
        return None

    m, nw, nh = _card_frame(tile)
    band_px = _frame_band_px(meas, nw, nh)
    if band_px is None:
        return None
    fl, fr, ft, fb = band_px
    band = _border_band_mask(tile, m, nw, nh, fl, fr, ft, fb)
    region = band & tile.mask.astype(bool)

    x0, y0, x1, y1 = tile.native_box
    mh, mw = wm.shape
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(mw, x1), min(mh, y1)
    if bx1 <= bx0 or by1 <= by0:
        return 0.0

    crop = wm[by0:by1, bx0:bx1]
    region_crop = region[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
    if not region_crop.any():
        return 0.0
    return float(crop[region_crop].mean())


def _outline_dev_mm(tile: RegionTile, meas: Measurement) -> float | None:
    """Largest |deviation| (mm) of an outline point inside the tile; None for surface."""
    if tile.name == "surface_art":
        return None
    od = meas.outline_dev
    if od is None or od.shape[0] == 0:
        return 0.0
    x0, y0, x1, y1 = tile.native_box
    inside = (od[:, 0] >= x0) & (od[:, 0] < x1) & (od[:, 1] >= y0) & (od[:, 1] < y1)
    if not inside.any():
        return 0.0
    return float(np.max(np.abs(od[inside, 2])))


def tile_row(tile: RegionTile, meas: Measurement) -> dict:
    """One row of the stage-4 tile table for ``tile``."""
    return {
        "tile_name": tile.name,
        "canonical_box": tile.canonical_box,
        "native_box": tile.native_box,
        "px": tile.px,
        "sharpness": _sharpness(tile.image),
        "glare_frac": _glare_frac(tile.image, tile.mask),
        "whitening_frac": _whitening_frac(tile, meas),
        "outline_dev_mm": _outline_dev_mm(tile, meas),
    }


class SharpnessRefs:
    """Reference sharpness per (card_id, tile) and per tile, with a JSON round trip."""

    def __init__(self, version: str, by_card_tile: dict[str, float], by_tile: dict[str, float]):
        self.version = version
        self.by_card_tile = {str(k): float(v) for k, v in by_card_tile.items()}
        self.by_tile = {str(k): float(v) for k, v in by_tile.items()}

    def lookup(self, card_id: str | None, tile_name: str) -> float:
        if card_id is not None:
            key = f"{card_id}|{tile_name}"
            if key in self.by_card_tile:
                return float(self.by_card_tile[key])
        return float(self.by_tile.get(tile_name, 0.0))

    def to_json(self) -> str:
        return json.dumps({
            "version": self.version,
            "by_card_tile": self.by_card_tile,
            "by_tile": self.by_tile,
        })

    @classmethod
    def from_json(cls, s: str) -> "SharpnessRefs":
        d = json.loads(s)
        return cls(d["version"], d["by_card_tile"], d["by_tile"])


def build_sharpness_refs(tiles: pd.DataFrame, version: str) -> SharpnessRefs:
    """Per-tile medians of ``sharpness``; (card_id, tile) pairs need >= 10 rows."""
    by_tile: dict[str, float] = {}
    for name, grp in tiles.groupby("tile_name", sort=False):
        by_tile[str(name)] = float(grp["sharpness"].median())

    by_card_tile: dict[str, float] = {}
    if "card_id" in tiles.columns:
        for (card_id, name), grp in tiles.groupby(["card_id", "tile_name"], sort=False, dropna=False):
            if card_id is None or (isinstance(card_id, float) and np.isnan(card_id)):
                continue
            if len(grp) >= _CARD_TILE_MIN_ROWS:
                by_card_tile[f"{card_id}|{name}"] = float(grp["sharpness"].median())

    return SharpnessRefs(version, by_card_tile, by_tile)


def region_gradable(
    row: dict,
    register_quality: float,
    px_per_mm: float,
    card_id: str | None,
    refs: SharpnessRefs,
    settings: Settings,
) -> tuple[bool, str | None]:
    """Whether a region tile can be judged, and the first failing reason if not.

    Reasons are checked in this fixed order (Task 16 builds "can't tell" text from
    these words): ``"register"``, ``"resolution"``, ``"region_px"``, ``"blur"``,
    ``"glare <n>%"``.
    """
    if register_quality < settings.register_quality_min:
        return False, "register"
    if px_per_mm < settings.px_per_mm_min:
        return False, "resolution"
    if row["px"] < settings.min_region_px:
        return False, "region_px"
    if row["sharpness"] < settings.sharpness_min_rel * refs.lookup(card_id, row["tile_name"]):
        return False, "blur"
    glare_frac = row["glare_frac"]
    if glare_frac > settings.glare_max:
        return False, f"glare {round(100 * glare_frac)}%"
    return True, None
