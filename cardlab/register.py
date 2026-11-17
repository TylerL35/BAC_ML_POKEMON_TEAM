"""Find a seller photo's card quad by fitting lines to its four edge profiles.

The pipeline is deliberately self-contained: a coarse foreground mask gives a
starting rectangle, then per-side gradient profiles are fit with RANSAC lines
whose intersections are the sub-pixel corners. ``find_card_quad`` refuses with a
reason rather than guessing when the scene is ambiguous or the quad fails the
geometry gate.
"""
from __future__ import annotations

import cv2
import numpy as np

from cardlab.config import Settings
from cardlab.geometry import CARD_ASPECT, QuadMetrics, order_quad, quad_metrics
from cardprep.crop import foreground_mask

#: fraction of the largest component's area another card-sized component needs to
#: reach before the scene is declared multi-card.
_MULTI_AREA_FRAC = 0.4
#: a component is card-shaped if its bounding aspect is within this relative
#: tolerance of the card aspect (either orientation).
_CARD_SHAPE_TOL = 0.25
#: edge band half-width, as a fraction of the card's long side.
_BAND_FRAC = 0.02
#: number of gradient normals sampled along each side.
_NORMALS_PER_SIDE = 200
#: RANSAC inlier tolerance in source pixels.
_RANSAC_TOL = 1.0
_RANSAC_ITERS = 200


def quality(line_residual_px: float, m: QuadMetrics, mask_iou: float) -> float:
    """Combine residual, aspect error, angle error and mask IoU into [0, 1]."""
    score = 1.0 - (
        0.4 * float(line_residual_px) / 3.0
        + 0.3 * float(m.aspect_error) / 0.08
        + 0.2 * float(m.max_angle_err_deg) / 8.0
        + 0.1 * (1.0 - float(mask_iou))
    )
    return float(np.clip(score, 0.0, 1.0))


def _gradient_magnitude(img: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of the grey image, as float32."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _is_card_shaped(w: int, h: int) -> bool:
    """Bounding box aspect within 25 % of the card aspect, either way round."""
    if w <= 0 or h <= 0:
        return False
    ratio = w / h
    for target in (CARD_ASPECT, 1.0 / CARD_ASPECT):
        if abs(ratio - target) <= _CARD_SHAPE_TOL * target:
            return True
    return False


def _fit_line_ransac(
    points: np.ndarray,
    tol: float = _RANSAC_TOL,
    n_iter: int = _RANSAC_ITERS,
) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    """Fit a line to ``points``; returns ((point, unit_dir), mean_inlier_residual)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return (np.array([0.0, 0.0]), np.array([1.0, 0.0])), float("inf")

    rng = np.random.default_rng(0)
    best_mask = np.ones(n, dtype=bool)
    best_count = -1
    for _ in range(n_iter):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        p, q = pts[i], pts[j]
        d = q - p
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            continue
        d = d / norm
        cross = np.abs((pts[:, 0] - p[0]) * d[1] - (pts[:, 1] - p[1]) * d[0])
        mask = cross < tol
        cnt = int(mask.sum())
        if cnt > best_count:
            best_count = cnt
            best_mask = mask

    inl = pts[best_mask]
    if len(inl) < 2:
        inl = pts
    center = inl.mean(axis=0)
    cov = np.cov(inl, rowvar=False)
    if cov.ndim < 2:
        d = np.array([1.0, 0.0])
    else:
        # eigh returns ascending eigenvalues, so the principal direction is last.
        _, eigvecs = np.linalg.eigh(cov)
        d = eigvecs[:, -1]
    d = d / np.linalg.norm(d)
    cross = np.abs((inl[:, 0] - center[0]) * d[1] - (inl[:, 1] - center[1]) * d[0])
    residual = float(cross.mean()) if len(cross) else float("inf")
    return (center, d), residual


def _sample_band_peaks(
    mag: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    normal: np.ndarray,
    half: float,
    n_samples: int = _NORMALS_PER_SIDE,
) -> np.ndarray:
    """Strongest gradient step along each of ``n_samples`` normals, sub-pixel."""
    ts = (np.arange(n_samples) + 0.5) / n_samples
    centers = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]

    n_off = max(2, int(np.floor(2.0 * half)) + 1)
    offsets = np.linspace(-half, half, n_off)
    spacing = float(offsets[1] - offsets[0])

    samples = centers[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    map_x = samples[..., 0].astype(np.float32)
    map_y = samples[..., 1].astype(np.float32)
    vals = cv2.remap(
        mag, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )

    k = np.argmax(vals, axis=1)
    rows = np.arange(n_samples)
    g = vals[rows, k]
    gl = vals[rows, np.clip(k - 1, 0, n_off - 1)]
    gr = vals[rows, np.clip(k + 1, 0, n_off - 1)]
    denom = gl - 2.0 * g + gr
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = 0.5 * (gl - gr) / denom
    delta = np.where(np.abs(denom) > 1e-9, delta, 0.0)
    delta = np.clip(delta, -0.5, 0.5)

    pos = offsets[k] + delta * spacing
    return centers + pos[:, None] * normal[None, :]


def _line_intersection(
    l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]
) -> np.ndarray | None:
    (p1, d1), (p2, d2) = l1, l2
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-9:
        return None
    dp = p2 - p1
    t = (dp[0] * d2[1] - dp[1] * d2[0]) / denom
    return p1 + t * d1


def _refine_sides(
    mag: np.ndarray, quad: np.ndarray, half: float
) -> tuple[list[tuple[np.ndarray, np.ndarray]] | None, list[float] | None]:
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    sides = [(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])]
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    residuals: list[float] = []
    for p0, p1 in sides:
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return None, None
        d = d / length
        normal = np.array([-d[1], d[0]], dtype=np.float64)
        pts = _sample_band_peaks(mag, p0, p1, normal, half)
        line, residual = _fit_line_ransac(pts)
        lines.append(line)
        residuals.append(residual)
    return lines, residuals


def _mask_iou(quad: np.ndarray, component: np.ndarray, scale: float) -> float:
    """IoU of the filled quad and the foreground component, at mask resolution."""
    sh, sw = component.shape
    pts = np.round(quad * scale).astype(np.int32).reshape(-1, 1, 2)
    fill = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillPoly(fill, [pts], 1)
    comp = component.astype(np.uint8)
    inter = int(np.logical_and(fill, comp).sum())
    union = int(np.logical_or(fill, comp).sum())
    return inter / union if union else 0.0


def find_card_quad(
    img: np.ndarray, settings: Settings
) -> tuple[np.ndarray | None, float, float, str | None]:
    """Locate the card's four corners; ``(quad, residual, iou, reason)``.

    ``quad`` is ordered TL, TR, BR, BL in source pixels. ``reason`` is ``None`` on
    success, else the first failing gate: ``no_foreground``, ``multi_card``,
    ``not_convex``, ``angle``, ``area`` or ``aspect``.
    """
    mask, scale = foreground_mask(img)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return None, 0.0, 0.0, "no_foreground"

    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    order = np.argsort(-areas)
    largest_idx = int(order[0]) + 1
    largest_area = int(areas[order[0]])
    largest_mask = labels == largest_idx

    # Multi-card: another card-shaped component at least 40 % of the largest's area.
    for rank in order[1:]:
        cidx = int(rank) + 1
        if int(areas[rank]) < _MULTI_AREA_FRAC * largest_area:
            break
        w = int(stats[cidx, cv2.CC_STAT_WIDTH])
        h = int(stats[cidx, cv2.CC_STAT_HEIGHT])
        if _is_card_shaped(w, h):
            return None, 0.0, 0.0, "multi_card"

    # Coarse rectangle from the largest component, scaled back to source pixels.
    ys, xs = np.nonzero(largest_mask)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    quad_coarse = order_quad(box / scale)
    long_side = float(max(rect[1]) / scale)
    half = _BAND_FRAC * long_side

    mag = _gradient_magnitude(img)
    lines, residuals = _refine_sides(mag, quad_coarse, half)
    if lines is None:
        return None, 0.0, 0.0, "not_convex"

    tr = _line_intersection(lines[0], lines[1])
    br = _line_intersection(lines[1], lines[2])
    bl = _line_intersection(lines[2], lines[3])
    tl = _line_intersection(lines[3], lines[0])
    if any(c is None for c in (tl, tr, br, bl)):
        return None, 0.0, 0.0, "not_convex"
    quad = order_quad(np.stack([tl, tr, br, bl]).astype(np.float32))

    residual = float(np.mean(residuals)) if residuals else 0.0
    m = quad_metrics(quad, img.shape[:2])
    iou = _mask_iou(quad, largest_mask, scale)

    if not m.convex:
        return None, residual, iou, "not_convex"
    if m.max_angle_err_deg > settings.angle_tol_deg:
        return None, residual, iou, "angle"
    if not (settings.area_ratio_min <= m.area_ratio <= settings.area_ratio_max):
        return None, residual, iou, "area"
    if m.aspect_error > settings.aspect_tol:
        return None, residual, iou, "aspect"
    return quad, residual, iou, None
