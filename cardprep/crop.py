"""Trim background pixels down to a tight box around the image content.

Background is found by flood-filling inward from the image border on a smoothed,
downscaled copy. Edges act as walls so the fill stops at card/slab outlines, and a
fixed color range (relative to each border seed) keeps it from drifting into content.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CropResult:
    image: np.ndarray                 # BGR crop
    box: tuple[int, int, int, int]    # x0, y0, x1, y1 in source pixels
    area_ratio: float                 # crop area / source area
    status: str                       # "cropped" | "full_frame" (nothing to trim) | "fallback" (mask failed)
    background_bgr: tuple[int, int, int]


def estimate_background(img: np.ndarray, border_frac: float) -> np.ndarray:
    """Median color of a thin strip around the image edges (BGR)."""
    h, w = img.shape[:2]
    b = max(1, int(round(min(h, w) * border_frac)))
    strip = np.concatenate(
        [img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3), img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)]
    )
    return np.median(strip, axis=0).astype(np.uint8)


def foreground_mask(
    img: np.ndarray,
    work_size: int = 512,
    color_tol: int = 18,
    min_component_frac: float = 0.01,
) -> tuple[np.ndarray, float]:
    """Boolean foreground mask at working resolution, plus the scale factor from source."""
    h, w = img.shape[:2]
    s = min(1.0, work_size / max(h, w))
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    smooth = cv2.bilateralFilter(cv2.medianBlur(small, 5), 9, 40, 9)  # suppress wood/carpet texture
    sh, sw = smooth.shape[:2]

    edges = cv2.Canny(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), 40, 120)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))

    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    step = max(4, min(sh, sw) // 40)
    seeds = (
        [(x, 0) for x in range(0, sw, step)] + [(x, sh - 1) for x in range(0, sw, step)]
        + [(0, y) for y in range(0, sh, step)] + [(sw - 1, y) for y in range(0, sh, step)]
    )
    # Fixed range (relative to each seed) rather than floating: a floating fill creeps
    # through soft, blurry card edges and cuts off part of the card.
    bg = _fill_from_border(lab, edges, seeds, color_tol)

    fg = (~bg).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component_frac * sh * sw
    return keep[labels], s


def _fill_from_border(lab: np.ndarray, edges: np.ndarray, seeds, tol: int) -> np.ndarray:
    """Flood-fill from border seeds; edge pixels act as walls. Returns filled (background) pixels."""
    h, w = edges.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    ff[1:-1, 1:-1] = edges > 0  # floodFill won't cross nonzero mask pixels
    flags = 4 | (2 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    lo_up = (tol,) * 3
    for x, y in seeds:
        if ff[y + 1, x + 1] == 0:
            cv2.floodFill(lab, ff, (x, y), 0, lo_up, lo_up, flags)
    return ff[1:-1, 1:-1] == 2


def crop_content(
    img: np.ndarray,
    border_frac: float = 0.03,
    color_tol: int = 18,
    min_component_frac: float = 0.01,
    margin_frac: float = 0.02,
    full_frame_area: float = 0.95,
    fallback_min_area: float = 0.02,
) -> CropResult:
    h, w = img.shape[:2]
    bg_tuple = tuple(int(c) for c in estimate_background(img, border_frac))
    mask, s = foreground_mask(img, color_tol=color_tol, min_component_frac=min_component_frac)

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return CropResult(img, (0, 0, w, h), 1.0, "fallback", bg_tuple)

    x0, x1 = int(xs.min() / s), int(np.ceil((xs.max() + 1) / s))
    y0, y1 = int(ys.min() / s), int(np.ceil((ys.max() + 1) / s))
    m = int(round(max(h, w) * margin_frac))
    x0, y0 = max(0, x0 - m), max(0, y0 - m)
    x1, y1 = min(w, x1 + m), min(h, y1 + m)

    area_ratio = float((x1 - x0) * (y1 - y0) / (h * w))
    if area_ratio > full_frame_area:
        return CropResult(img, (0, 0, w, h), 1.0, "full_frame", bg_tuple)
    if area_ratio < fallback_min_area:
        return CropResult(img, (0, 0, w, h), 1.0, "fallback", bg_tuple)
    return CropResult(img[y0:y1, x0:x1].copy(), (x0, y0, x1, y1), area_ratio, "cropped", bg_tuple)
