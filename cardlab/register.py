"""Find a seller photo's card quad by fitting lines to its four edge profiles.

The pipeline is deliberately self-contained: a coarse foreground mask gives a
starting rectangle, then per-side gradient profiles are fit with RANSAC lines
whose intersections are the sub-pixel corners. ``find_card_quad`` refuses with a
reason rather than guessing when the scene is ambiguous or the quad fails the
geometry gate.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from cardlab.config import Settings
from cardlab.geometry import (
    CARD_ASPECT,
    QuadMetrics,
    order_quad,
    px_per_mm,
    quad_metrics,
    true_aspect_error,
    warp,
    warp_matrix,
)
from cardlab.pristine import BACK_BAND_FRAC, CANON_H, CANON_W, PristineRef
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


def _coarse_quad_from_contour(
    component_mask: np.ndarray, scale: float
) -> tuple[np.ndarray, float] | None:
    """Four-point convex quad from a component's own silhouette (v2 only).

    A tilted card projects to a trapezoid, which ``cv2.minAreaRect`` collapses to
    an axis-aligned box. Instead the component's outer contour is hulled and
    approximated with an epsilon sweep until exactly four convex points remain;
    those corners only supply the side directions/ordering: one line is then fit
    per side to the contour's own points between 15 % and 85 % along that side and
    within ~4 % of the side's length from it, and neighbouring lines are
    intersected (the same side fit :func:`find_card_direct` uses). That keeps a
    corner nick from pulling a corner inward the way ``approxPolyDP`` does. The
    quad seeds the existing band refine. Returns ``(quad, long_side)`` in source
    pixels, or ``None`` when the silhouette is too degenerate to seed one.
    """
    contours, _ = cv2.findContours(
        component_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 4:
        return None
    hull = cv2.convexHull(contour)
    if hull is None or len(hull) < 4:
        return None
    _, _, bw, bh = cv2.boundingRect(hull)
    long_side_mask = float(max(bw, bh))
    if long_side_mask < 4.0:
        return None
    # The rounded 3 mm corners collapse into single vertices around 2-3 % of the
    # long side; sweep upward from below that and take the first exact four-point
    # convex polygon as the seed for the per-side line fit.
    for frac in np.arange(0.005, 0.30, 0.005):
        ap = cv2.approxPolyDP(hull, frac * long_side_mask, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            seed = order_quad(ap.reshape(4, 2).astype(np.float32))
            fitted = _direct_sidefit(contour, seed)
            # Degenerate (too few inlier points or near-parallel neighbouring
            # lines): keep the approxPolyDP corner positions, the pre-fix answer.
            quad_mask = seed if fitted is None else fitted
            quad = order_quad(quad_mask.astype(np.float32) / scale)
            top = float(np.linalg.norm(quad[1] - quad[0]))
            bottom = float(np.linalg.norm(quad[2] - quad[3]))
            left = float(np.linalg.norm(quad[3] - quad[0]))
            right = float(np.linalg.norm(quad[2] - quad[1]))
            long_side = max((top + bottom) / 2.0, (left + right) / 2.0)
            if long_side <= 0.0:
                return None
            return quad, long_side
    return None


def find_outer_quad(
    img: np.ndarray, settings: Settings
) -> tuple[np.ndarray | None, float, float, str | None, str]:
    """Locate the outer card/holder quad; ``(quad, residual, iou, reason, shape)``.

    The pipeline is ``find_card_quad``'s, plus ``shape`` in
    ``{"card", "slab", "toploader"}``. Under rules v2 an outline whose true shape
    fails the card gate but matches ``settings.slab_aspect`` or
    ``settings.toploader_aspect`` is admitted as a holder outline with
    ``reason=None`` (a well-formed holder outline, not a registered card). Rules
    v1 keep the slice 1 behaviour: ``shape`` is always ``"card"``.
    """
    mask, scale = foreground_mask(img)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return None, 0.0, 0.0, "no_foreground", "card"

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
            return None, 0.0, 0.0, "multi_card", "card"

    # Coarse rectangle from the largest component, scaled back to source pixels.
    # v1 keeps the minAreaRect path byte-for-byte; v2 seeds from the component's
    # own silhouette contour so a tilted (trapezoidal) card is not collapsed to
    # its axis-aligned bounding box.
    if settings.registration_rules == "v2":
        coarse = _coarse_quad_from_contour(largest_mask, scale)
        if coarse is None:
            return None, 0.0, 0.0, "not_convex", "card"
        quad_coarse, long_side = coarse
    else:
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
        return None, 0.0, 0.0, "not_convex", "card"

    tr = _line_intersection(lines[0], lines[1])
    br = _line_intersection(lines[1], lines[2])
    bl = _line_intersection(lines[2], lines[3])
    tl = _line_intersection(lines[3], lines[0])
    if any(c is None for c in (tl, tr, br, bl)):
        return None, 0.0, 0.0, "not_convex", "card"
    quad = order_quad(np.stack([tl, tr, br, bl]).astype(np.float32))

    residual = float(np.mean(residuals)) if residuals else 0.0
    m = quad_metrics(quad, img.shape[:2])
    iou = _mask_iou(quad, largest_mask, scale)

    if not m.convex:
        return None, residual, iou, "not_convex", "card"
    if settings.registration_rules == "v2":
        margin = float(settings.edge_margin_px)
        h_img, w_img = img.shape[:2]
        if (
            float(quad[:, 0].min()) < margin
            or float(quad[:, 0].max()) > w_img - 1.0 - margin
            or float(quad[:, 1].min()) < margin
            or float(quad[:, 1].max()) > h_img - 1.0 - margin
        ):
            return None, residual, iou, "cut_off", "card"
        if m.max_angle_err_deg > settings.raw_angle_tol_deg:
            return None, residual, iou, "angle", "card"
        if not (settings.area_ratio_min <= m.area_ratio <= settings.area_ratio_max_v2):
            return None, residual, iou, "area", "card"
        shape = img.shape[:2]
        if (
            true_aspect_error(
                quad, shape, settings.card_aspect, settings.focal_range
            )
            <= settings.aspect_tol
        ):
            return quad, residual, iou, None, "card"
        if (
            true_aspect_error(
                quad, shape, settings.slab_aspect, settings.focal_range
            )
            <= settings.aspect_tol
        ):
            return quad, residual, iou, None, "slab"
        if (
            true_aspect_error(
                quad, shape, settings.toploader_aspect, settings.focal_range
            )
            <= settings.aspect_tol
        ):
            return quad, residual, iou, None, "toploader"
        return None, residual, iou, "aspect", "card"
    if m.max_angle_err_deg > settings.angle_tol_deg:
        return None, residual, iou, "angle", "card"
    if not (settings.area_ratio_min <= m.area_ratio <= settings.area_ratio_max):
        return None, residual, iou, "area", "card"
    if m.aspect_error > settings.aspect_tol:
        return None, residual, iou, "aspect", "card"
    return quad, residual, iou, None, "card"


def find_card_quad(
    img: np.ndarray, settings: Settings
) -> tuple[np.ndarray | None, float, float, str | None]:
    """Locate the card's four corners; ``(quad, residual, iou, reason)``.

    ``quad`` is ordered TL, TR, BR, BL in source pixels. ``reason`` is ``None`` on
    success, else the first failing gate: ``no_foreground``, ``multi_card``,
    ``not_convex``, ``angle``, ``area`` or ``aspect``. Delegates to
    :func:`find_outer_quad`; a well-formed holder outline (shape ``"slab"`` or
    ``"toploader"``) is reported as ``"aspect"`` so slice 1 and Task 4 behaviour
    are unchanged.
    """
    quad, residual, iou, reason, shape = find_outer_quad(img, settings)
    if shape != "card":
        return None, residual, iou, "aspect"
    return quad, residual, iou, reason


# ---------------------------------------------------------------------------
# Task 5b: direct whole-photo card search inside slabs (rev 3).
# ---------------------------------------------------------------------------

#: working resolution's long side, in pixels.
_DIRECT_LONG_SIDE = 900.0
#: bilateral filter parameters on the grey working image.
_DIRECT_BILATERAL_D = 7
_DIRECT_BILATERAL_SIGMA_COLOR = 40.0
_DIRECT_BILATERAL_SIGMA_SPACE = 7.0
#: glare mask: Lab L above this is glare, dilated by this square kernel.
_DIRECT_GLARE_L = 250.0
_DIRECT_GLARE_KERNEL = 11
#: Canny threshold pairs tried in order.
_DIRECT_CANNY_PAIRS = ((30, 90), (50, 150), (80, 200))
#: edge dilation before findContours.
_DIRECT_DILATE = 3
#: hulls must cover this fraction of the working image (open interval).
_DIRECT_AREA_MIN_FRAC = 0.03
_DIRECT_AREA_MAX_FRAC = 0.92
#: approxPolyDP epsilon sweep, as a fraction of the hull perimeter.
_DIRECT_EPSILONS = (0.01, 0.02, 0.03, 0.05)
#: per-side line fit uses hull points between these fractions along the side
#: and within this fraction of the side's length from it (keeps rounded corners
#: from pulling the quad in).
_DIRECT_SIDE_T_MIN = 0.15
_DIRECT_SIDE_T_MAX = 0.85
_DIRECT_SIDE_DIST_FRAC = 0.04
_DIRECT_SIDE_MIN_POINTS = 10
#: opposite sides may differ in length by at most this ratio.
_DIRECT_OPPOSITE_MAX_RATIO = 1.35
#: at least this share of the 240 sampled side points must see an edge nearby.
_DIRECT_SUPPORT_MIN = 0.70
_DIRECT_SUPPORT_PER_SIDE = 60
_DIRECT_SUPPORT_RADIUS = 3
#: lot (multi-card) gate: a second non-overlapping quad needs this share of the
#: largest kept quad's area, with intersection under this share of the smaller.
_DIRECT_MULTI_AREA_FRAC = 0.4
_DIRECT_MULTI_OVERLAP_FRAC = 0.05
#: choose step: move to a smaller inner quad whose per-side insets (in mm from
#: the outer quad's width / 63) all fall in this open interval.
_DIRECT_INSET_MIN_MM = 0.4
_DIRECT_INSET_MAX_MM = 2.2
#: final refinement band half-width, as a fraction of the card's long side.
#: Tuned down from the brief's starting 0.015: at 0.015 the ±band plus the coarse
#: seed's ~4 px offset reaches the slab well's 1.5 mm gap on tilted cards and the
#: equally strong well edge wins the gradient peak, pulling corners ~15 px out.
#: 0.012 keeps the band inside the well gap while still correcting the seed.
_DIRECT_REFINE_BAND_FRAC = 0.012


def _direct_sidefit(hull: np.ndarray, q: np.ndarray) -> np.ndarray | None:
    """Fit a line to each side's hull boundary and intersect neighbours.

    ``hull`` is the convex hull boundary (N x 2) and ``q`` the ordered (TL, TR,
    BR, BL) seed quad. The hull is densified to ~1 px spacing first. Returns the
    intersected quad or ``None``.
    """
    hull = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    if len(hull) < 4:
        return None
    dense_parts: list[np.ndarray] = []
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        n = max(2, int(np.linalg.norm(b - a)))
        dense_parts.append(a + np.linspace(0, 1, n, endpoint=False)[:, None] * (b - a))
    dense = np.concatenate(dense_parts)

    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            return None
        u = (b - a) / length
        nrm = np.array([-u[1], u[0]], dtype=np.float64)
        rel = dense.astype(np.float64) - a
        t = rel @ u
        dist = np.abs(rel @ nrm)
        sel = (
            (t > _DIRECT_SIDE_T_MIN * length)
            & (t < _DIRECT_SIDE_T_MAX * length)
            & (dist < _DIRECT_SIDE_DIST_FRAC * length)
        )
        if int(sel.sum()) < _DIRECT_SIDE_MIN_POINTS:
            return None
        vx, vy, x0, y0 = cv2.fitLine(
            dense[sel], cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        lines.append((np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)))

    out: list[np.ndarray] = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        a_mat = np.array([d1, -d2]).T
        det = float(np.linalg.det(a_mat))
        if abs(det) < 1e-6:
            return None
        s = np.linalg.solve(a_mat, p2 - p1)
        out.append(p1 + s[0] * d1)
    return np.array(out, dtype=np.float32)


def _direct_edge_support(e: np.ndarray, q: np.ndarray) -> float:
    """Share of 240 side sample points with an edge pixel within 3 px."""
    h_img, w_img = e.shape
    hits = 0
    total = 0
    for i in range(4):
        p, p2 = q[i], q[(i + 1) % 4]
        for t in np.linspace(0.05, 0.95, _DIRECT_SUPPORT_PER_SIDE):
            x, y = (p + t * (p2 - p)).astype(int)
            total += 1
            window = e[
                max(0, y - _DIRECT_SUPPORT_RADIUS):min(h_img, y + _DIRECT_SUPPORT_RADIUS + 1),
                max(0, x - _DIRECT_SUPPORT_RADIUS):min(w_img, x + _DIRECT_SUPPORT_RADIUS + 1),
            ]
            if window.any():
                hits += 1
    return hits / total if total else 0.0


def _direct_overlap_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection area of two convex quads, as a share of the smaller."""
    pa = np.asarray(a, dtype=np.float32).reshape(4, 1, 2)
    pb = np.asarray(b, dtype=np.float32).reshape(4, 1, 2)
    area, inter = cv2.intersectConvexConvex(pa, pb)
    if area <= 0.0 or inter is None or len(inter) < 3:
        return 0.0
    smaller = min(
        float(cv2.contourArea(pa)), float(cv2.contourArea(pb))
    )
    return float(area) / smaller if smaller > 0.0 else 0.0


def find_card_direct(
    img: np.ndarray, settings: Settings
) -> tuple[np.ndarray | None, str | None]:
    """Search the whole photo for the card itself; ``(quad, reason)``.

    Searches for the largest card-shaped quadrilateral at a 900 px long side and
    steps inward from the slab's well to the card, then refines with the slice 1
    side fitter. ``reason`` is ``None``, ``"multi_card"`` or ``"no_card_quad"``.
    """
    h_img, w_img = img.shape[:2]
    scale = _DIRECT_LONG_SIDE / float(max(h_img, w_img))
    sw, sh = int(round(w_img * scale)), int(round(h_img * scale))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(
        gray, _DIRECT_BILATERAL_D, _DIRECT_BILATERAL_SIGMA_COLOR,
        _DIRECT_BILATERAL_SIGMA_SPACE,
    )
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    glare = cv2.dilate(
        (lab[:, :, 0] > _DIRECT_GLARE_L).astype(np.uint8),
        np.ones((_DIRECT_GLARE_KERNEL, _DIRECT_GLARE_KERNEL), np.uint8),
    ) > 0

    kept: list[np.ndarray] = []
    for lo, hi in _DIRECT_CANNY_PAIRS:
        edges = cv2.Canny(gray, lo, hi)
        edges[glare] = 0
        edges = cv2.dilate(edges, np.ones((_DIRECT_DILATE, _DIRECT_DILATE), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            hull = cv2.convexHull(contour)
            area = float(cv2.contourArea(hull))
            frac = area / float(sh * sw)
            if not (_DIRECT_AREA_MIN_FRAC < frac < _DIRECT_AREA_MAX_FRAC):
                continue
            peri = cv2.arcLength(hull, True)
            seed = None
            for eps in _DIRECT_EPSILONS:
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4:
                    seed = ap.reshape(4, 2).astype(np.float32)
                    break
            if seed is None:
                continue
            seed = order_quad(seed)
            coarse = _direct_sidefit(hull.reshape(-1, 2).astype(np.float32), seed)
            if coarse is None:
                continue
            coarse = order_quad(coarse)
            if _direct_edge_support(edges, coarse) < _DIRECT_SUPPORT_MIN:
                continue

            # Scale back to source pixels and apply the geometry gates.
            qs = order_quad(coarse / scale)
            if (
                true_aspect_error(
                    qs, img.shape[:2], settings.card_aspect, settings.focal_range
                )
                > settings.aspect_tol
            ):
                continue
            top, bottom, left, right = _side_lengths(qs)
            if min(top, bottom, left, right) <= 0.0:
                continue
            if max(top, bottom) / min(top, bottom) > _DIRECT_OPPOSITE_MAX_RATIO:
                continue
            if max(left, right) / min(left, right) > _DIRECT_OPPOSITE_MAX_RATIO:
                continue
            margin = float(settings.edge_margin_px)
            if (
                float(qs[:, 0].min()) < margin
                or float(qs[:, 0].max()) > w_img - 1.0 - margin
                or float(qs[:, 1].min()) < margin
                or float(qs[:, 1].max()) > h_img - 1.0 - margin
            ):
                continue
            kept.append(qs)

    if not kept:
        return None, "no_card_quad"

    # Lot check: two non-overlapping quads each at least 40 % of the largest.
    areas = [float(cv2.contourArea(q.reshape(4, 1, 2).astype(np.float32))) for q in kept]
    largest = max(areas)
    big = [i for i, a in enumerate(areas) if a >= _DIRECT_MULTI_AREA_FRAC * largest]
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            if (
                _direct_overlap_fraction(kept[big[i]], kept[big[j]])
                < _DIRECT_MULTI_OVERLAP_FRAC
            ):
                return None, "multi_card"

    # Choose: largest kept quad, stepping inward across 0.4-2.2 mm side insets.
    ordered = sorted(kept, key=lambda q: float(cv2.contourArea(q.reshape(4, 1, 2).astype(np.float32))), reverse=True)
    best = ordered[0]
    while True:
        q = order_quad(best)
        w_px = float(np.linalg.norm(q[1] - q[0]))
        if w_px <= 0.0:
            break
        ppm = w_px / 63.0
        best_area = float(cv2.contourArea(best.reshape(4, 1, 2).astype(np.float32)))
        inner: np.ndarray | None = None
        inner_area = 0.0
        for cand in ordered:
            cand_area = float(cv2.contourArea(cand.reshape(4, 1, 2).astype(np.float32)))
            if cand_area >= best_area * 0.999:
                continue
            insets = _side_insets_mm(q, order_quad(cand), ppm)
            if all(_DIRECT_INSET_MIN_MM < i < _DIRECT_INSET_MAX_MM for i in insets):
                if inner is None or cand_area > inner_area:
                    inner = cand
                    inner_area = cand_area
        if inner is None:
            break
        best = inner

    # Refine with the slice 1 side fitter in a band of ±1.5 % of the long side.
    q = order_quad(best)
    top, bottom, left, right = _side_lengths(q)
    long_side = max((top + bottom) / 2.0, (left + right) / 2.0)
    half = _DIRECT_REFINE_BAND_FRAC * long_side
    mag = _gradient_magnitude(img)
    lines, _ = _refine_sides(mag, q, half)
    if lines is None:
        return None, "no_card_quad"
    tl = _line_intersection(lines[3], lines[0])
    tr = _line_intersection(lines[0], lines[1])
    br = _line_intersection(lines[1], lines[2])
    bl = _line_intersection(lines[2], lines[3])
    if any(c is None for c in (tl, tr, br, bl)):
        return None, "no_card_quad"
    quad = order_quad(np.stack([tl, tr, br, bl]).astype(np.float32))
    return quad, None


# ---------------------------------------------------------------------------
# Task 8: holders, orientation, back detection and identity.
# ---------------------------------------------------------------------------

#: nominal holder dimensions; the card is 63 x 88 mm (aspect CARD_ASPECT).
_CARD_W_MM = 63.0
_HOLDER_DIMS_MM = {
    "sleeve": (66.0, 91.0),
    "toploader": (76.0, 101.0),
    "slab": (81.0, 135.0),
}
#: outer quads closer to the card aspect than this are treated as a bare card.
_OUTER_HOLDER_ASPECT_TOL = 0.03
#: the card's outer edge must sit this far inside the outer quad to be a holder.
_INNER_MIN_INSET_MM = 0.5
_INNER_MAX_INSET_MM = 40.0
#: the inner quad must be this close to the card aspect.
_INNER_ASPECT_TOL = 0.04
#: the inner quad's width (mm) must bracket the true card width, which also
#: rejects the border->art loop inside a bare card (63 - 2 x 3 mm = 57 mm).
_INNER_CARD_W_MIN_MM = 58.0
_INNER_CARD_W_MAX_MM = 68.0
#: gradient magnitude separating a card edge from holder fill and art texture.
_EDGE_GRAD_THRESH = 200.0
#: orientation/identity SSIM comparison size.
_SSIM_W, _SSIM_H = 64, 90
#: "undecided" orientation is reported when the SSIM margin is below this.
_ORIENT_MARGIN_MIN = 0.05
#: minimum foreground extension (mm) beyond the card to call it a holder.
_HOLDER_OUTSIDE_MIN_MM = 2.0


@dataclass
class Registration:
    quad: np.ndarray | None
    native_w: int | None
    native_h: int | None
    warp: np.ndarray | None
    orientation: int | None
    holder: str
    is_back: bool | None
    identity_score: float | None
    aspect_error: float | None
    register_quality: float
    register_reason: str | None
    register_method: str = "rules"


def _stored_float(value: object) -> float | None:
    """A stored scalar as a float, or ``None`` when it is absent (None/NaN/pd.NA)."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _stored_array(value: object, n: int) -> np.ndarray | None:
    """A stored flat list of exactly ``n`` finite floats as an array, else ``None``."""
    if value is None:
        return None
    try:
        values = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if values.shape != (n,) or not np.isfinite(values).all():
        return None
    return values


def _stored_text(value: object) -> str | None:
    """A stored non-empty string, else ``None`` (NaN, ``""`` and non-strings)."""
    return value if isinstance(value, str) and value != "" else None


def from_row(row: Mapping) -> Registration:
    """Rebuild a :class:`Registration` from a stored photo row (``measured.parquet``).

    ``quad_xy`` (8 floats) and ``warp_matrix`` (9 floats) come back as arrays, so a
    stored row can be cut into regions again without re-registering the photo. A row
    without ``register_method`` (or with a missing one) is a ``"rules"`` row.
    """
    quad = _stored_array(row.get("quad_xy"), 8)
    warp = _stored_array(row.get("warp_matrix"), 9)
    orientation = _stored_float(row.get("orientation"))
    native_w = _stored_float(row.get("native_w"))
    native_h = _stored_float(row.get("native_h"))
    is_back = row.get("is_back")
    return Registration(
        quad=None if quad is None else quad.astype(np.float32).reshape(4, 2),
        native_w=None if native_w is None else int(round(native_w)),
        native_h=None if native_h is None else int(round(native_h)),
        warp=None if warp is None else warp.reshape(3, 3),
        orientation=None if orientation is None else int(round(orientation)),
        holder=_stored_text(row.get("holder")) or "unknown",
        is_back=bool(is_back) if isinstance(is_back, (bool, np.bool_)) else None,
        identity_score=_stored_float(row.get("identity_score")),
        aspect_error=_stored_float(row.get("aspect_error")),
        register_quality=_stored_float(row.get("register_quality")) or 0.0,
        register_reason=_stored_text(row.get("register_reason")),
        register_method=_stored_text(row.get("register_method")) or "rules",
    )


def _side_lengths(quad: np.ndarray) -> tuple[float, float, float, float]:
    """(top, bottom, left, right) of a TL, TR, BR, BL quad."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    top = float(np.linalg.norm(q[1] - q[0]))
    bottom = float(np.linalg.norm(q[2] - q[3]))
    left = float(np.linalg.norm(q[3] - q[0]))
    right = float(np.linalg.norm(q[2] - q[1]))
    return top, bottom, left, right


def _rot90_cw(img: np.ndarray) -> np.ndarray:
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def _map_rot90_cw_back(pts: np.ndarray, src_shape: tuple) -> np.ndarray:
    """Map points found in the 90-deg-CW rotated image back to source pixels."""
    h = src_shape[0]
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return np.stack([p[:, 1], h - 1 - p[:, 0]], axis=1).astype(np.float32)


def _outer_ppm(outer: np.ndarray) -> float:
    """px-per-mm of ``outer``, assuming it is the nominal holder/card for its aspect."""
    top, bottom, left, right = _side_lengths(outer)
    w = (top + bottom) / 2.0
    h = (left + right) / 2.0
    if w <= 0 or h <= 0:
        return 0.0
    aspect = w / h
    best_w = _CARD_W_MM
    best_err = abs(aspect - CARD_ASPECT)
    for hw, hh in _HOLDER_DIMS_MM.values():
        err = abs(aspect - hw / hh)
        if err < best_err:
            best_err = err
            best_w = hw
    return w / best_w


def _outer_aspect_error(outer: np.ndarray) -> float:
    """Card-aspect error of ``outer``, accepting portrait or landscape orientation."""
    top, bottom, left, right = _side_lengths(outer)
    w = (top + bottom) / 2.0
    h = (left + right) / 2.0
    if h <= 0 or w <= 0:
        return float("inf")
    aspect = w / h
    err_portrait = abs(aspect - CARD_ASPECT) / CARD_ASPECT
    landscape = 1.0 / CARD_ASPECT
    err_landscape = abs(aspect - landscape) / landscape
    return min(err_portrait, err_landscape)


def _outer_is_holder(outer: np.ndarray) -> bool:
    return _outer_aspect_error(outer) > _OUTER_HOLDER_ASPECT_TOL


def _sample_inward_first_edge(
    mag: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    normal: np.ndarray,
    start_px: float,
    end_px: float,
    n_samples: int,
    thresh: float,
) -> np.ndarray:
    """First inward gradient step above ``thresh`` along each side normal."""
    ts = (np.arange(n_samples) + 0.5) / n_samples
    centers = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]

    n_off = max(2, int(np.ceil(end_px - start_px)) + 1)
    n_off = min(n_off, 800)
    offsets = np.linspace(start_px, end_px, n_off)
    samples = centers[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    map_x = samples[..., 0].astype(np.float32)
    map_y = samples[..., 1].astype(np.float32)
    vals = cv2.remap(
        mag, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )

    above = vals > thresh
    idx = np.argmax(above, axis=1)
    found = above[np.arange(n_samples), idx]

    g = vals[np.arange(n_samples), idx]
    gl = vals[np.arange(n_samples), np.clip(idx - 1, 0, n_off - 1)]
    gr = vals[np.arange(n_samples), np.clip(idx + 1, 0, n_off - 1)]
    denom = gl - 2.0 * g + gr
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = 0.5 * (gl - gr) / denom
    delta = np.where(np.abs(denom) > 1e-9, delta, 0.0)
    delta = np.clip(delta, -0.5, 0.5)
    spacing = float(offsets[1] - offsets[0])
    pos = offsets[idx] + delta * spacing
    pts = centers + pos[:, None] * normal[None, :]
    return pts[found]


def _side_insets_mm(outer: np.ndarray, inner: np.ndarray, ppm: float) -> list[float]:
    """Per-side (top, right, bottom, left) insets of ``inner`` inside ``outer`` in mm."""
    o = np.asarray(outer, dtype=np.float64).reshape(4, 2)
    i = np.asarray(inner, dtype=np.float64).reshape(4, 2)
    centroid = o.mean(axis=0)
    insets: list[float] = []
    for k in range(4):
        a0, a1 = o[k], o[(k + 1) % 4]
        b0, b1 = i[k], i[(k + 1) % 4]
        mid_o = (a0 + a1) / 2.0
        mid_i = (b0 + b1) / 2.0
        d = a1 - a0
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return [float("inf")] * 4
        d = d / length
        n = np.array([-d[1], d[0]], dtype=np.float64)
        if np.dot(n, centroid - mid_o) < 0:
            n = -n
        insets.append(float(np.dot(mid_i - mid_o, n)) / ppm)
    return insets


def _classify_insets(insets: list[float]) -> str:
    top, right, bottom, left = insets
    mean = (top + right + bottom + left) / 4.0
    if top > 2.0 * bottom or mean > 10.0:
        return "slab"
    if mean > 3.0:
        return "toploader"
    return "sleeve"


def find_inner_quad(
    img: np.ndarray, outer: np.ndarray, settings: Settings
) -> tuple[np.ndarray | None, str]:
    """Locate the card inside ``outer``; ``(inner_quad, holder)``.

    ``holder`` is ``"sleeve"``/``"toploader"``/``"slab"`` when an inner card is
    found, ``"none"`` when no inner exists and ``outer`` is card-shaped, else
    ``"unknown"`` (the caller turns that into ``"holder_no_inner_quad"``).
    """
    q = order_quad(outer).astype(np.float64)
    top, bottom, left, right = _side_lengths(q)
    if (top + bottom) > (left + right):
        q = np.roll(q, 1, axis=0)  # normalise a landscape quad to portrait
    ppm = _outer_ppm(q)
    if ppm <= 0:
        return None, "none" if not _outer_is_holder(q) else "unknown"

    mag = _gradient_magnitude(img)
    centroid = q.mean(axis=0)
    sides = [(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])]
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for p0, p1 in sides:
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return None, "none" if not _outer_is_holder(q) else "unknown"
        d = d / length
        normal = np.array([-d[1], d[0]], dtype=np.float64)
        if np.dot(normal, centroid - (p0 + p1) / 2.0) < 0:
            normal = -normal
        pts = _sample_inward_first_edge(
            mag, p0, p1, normal,
            _INNER_MIN_INSET_MM * ppm, _INNER_MAX_INSET_MM * ppm,
            _NORMALS_PER_SIDE, _EDGE_GRAD_THRESH,
        )
        if len(pts) < 10:
            return None, "none" if not _outer_is_holder(q) else "unknown"
        line, _ = _fit_line_ransac(pts)
        lines.append(line)

    tl = _line_intersection(lines[3], lines[0])
    tr = _line_intersection(lines[0], lines[1])
    br = _line_intersection(lines[1], lines[2])
    bl = _line_intersection(lines[2], lines[3])
    if any(c is None for c in (tl, tr, br, bl)):
        return None, "none" if not _outer_is_holder(q) else "unknown"
    inner = order_quad(np.stack([tl, tr, br, bl]).astype(np.float32))

    m = quad_metrics(inner, img.shape[:2])
    if m.aspect_error > _INNER_ASPECT_TOL:
        return None, "none" if not _outer_is_holder(q) else "unknown"

    insets_mm = _side_insets_mm(q, inner, ppm)
    if any(i < _INNER_MIN_INSET_MM or i > _INNER_MAX_INSET_MM for i in insets_mm):
        return None, "none" if not _outer_is_holder(q) else "unknown"

    w_mm = (float(np.linalg.norm(inner[1] - inner[0])) + float(np.linalg.norm(inner[2] - inner[3]))) / 2.0 / ppm
    if not (_INNER_CARD_W_MIN_MM <= w_mm <= _INNER_CARD_W_MAX_MM):
        return None, "none" if not _outer_is_holder(q) else "unknown"

    return inner, _classify_insets(insets_mm)


def _holder_outside(img: np.ndarray, card_quad: np.ndarray, settings: Settings) -> str | None:
    """Classify a holder that surrounds an already-found card (the slab case)."""
    mask, s = foreground_mask(img)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    fg_x0 = float(xs.min()) / s
    fg_x1 = float(xs.max() + 1) / s
    fg_y0 = float(ys.min()) / s
    fg_y1 = float(ys.max() + 1) / s

    c = np.asarray(order_quad(card_quad), dtype=np.float64)
    cx0, cx1 = float(c[:, 0].min()), float(c[:, 0].max())
    cy0, cy1 = float(c[:, 1].min()), float(c[:, 1].max())
    ppm = px_per_mm(card_quad)
    if ppm <= 0:
        return None
    insets = [
        (cy0 - fg_y0) / ppm,   # top
        (fg_x1 - cx1) / ppm,   # right
        (fg_y1 - cy1) / ppm,   # bottom
        (cx0 - fg_x0) / ppm,   # left
    ]
    if max(insets) < _HOLDER_OUTSIDE_MIN_MM:
        return None
    return _classify_insets(insets)


def detect_back(canon_bgr: np.ndarray) -> bool | None:
    """``True`` when the card's outer 2.5 % band is blue/chromatic on all four sides."""
    lab = cv2.cvtColor(canon_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    bt = max(1, int(round(BACK_BAND_FRAC * h)))
    bl = max(1, int(round(BACK_BAND_FRAC * w)))
    bands = [lab[:bt], lab[h - bt:], lab[:, :bl], lab[:, w - bl:]]
    hits = 0
    for band in bands:
        med = np.median(band.reshape(-1, 3), axis=0)
        chroma = float(np.sqrt((med[1] - 128.0) ** 2 + (med[2] - 128.0) ** 2))
        if med[2] <= 108.0 and chroma >= 25.0:
            hits += 1
    if hits == 4:
        return True
    if hits == 0:
        return False
    return None


def _grey_64x90(bgr: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, (_SSIM_W, _SSIM_H), interpolation=cv2.INTER_AREA)


def orient(canon_bgr: np.ndarray, pristine: PristineRef | None) -> tuple[int | None, float]:
    """Best of 0/180 deg vs the pristine; ``(None, margin)`` when undecided."""
    if pristine is None:
        return None, 0.0
    g = _grey_64x90(canon_bgr)
    g180 = np.rot90(g, 2)
    pg = _grey_64x90(pristine.canon_bgr)
    s0 = float(structural_similarity(g, pg))
    s180 = float(structural_similarity(g180, pg))
    margin = abs(s0 - s180)
    if margin < _ORIENT_MARGIN_MIN:
        return None, margin
    return (0 if s0 > s180 else 180), margin


def identity_score(canon_bgr: np.ndarray, pristine: PristineRef) -> float:
    """Mean of grey SSIM (0-1) and 1 - normalised LAB-histogram distance."""
    s = float(structural_similarity(_grey_64x90(canon_bgr), _grey_64x90(pristine.canon_bgr)))
    ssim_01 = (s + 1.0) / 2.0

    lab1 = cv2.cvtColor(canon_bgr, cv2.COLOR_BGR2LAB)
    lab2 = cv2.cvtColor(pristine.canon_bgr, cv2.COLOR_BGR2LAB)
    bc = 0.0
    for c in range(3):
        h1 = np.histogram(lab1[..., c], bins=8, range=(0, 256))[0].astype(np.float64)
        h2 = np.histogram(lab2[..., c], bins=8, range=(0, 256))[0].astype(np.float64)
        h1 /= h1.sum()
        h2 /= h2.sum()
        bc += float(np.sum(np.sqrt(h1 * h2)))
    bc /= 3.0
    hist_dist = float(np.sqrt(max(0.0, 1.0 - bc)))
    return float(np.clip(0.5 * ssim_01 + 0.5 * (1.0 - hist_dist), 0.0, 1.0))


def _portrait_quad(quad: np.ndarray) -> np.ndarray:
    """Rotate a (possibly landscape) quad so its long side is vertical."""
    q = order_quad(quad).astype(np.float32)
    top, bottom, left, right = _side_lengths(q)
    if (top + bottom) > (left + right):
        return np.roll(q, 1, axis=0)
    return q


def _measure_quad(img: np.ndarray, quad: np.ndarray) -> tuple[float, float]:
    """Recompute the line-fit residual and mask IoU for an arbitrary quad."""
    q = order_quad(quad).astype(np.float64)
    top, bottom, left, right = _side_lengths(q)
    long_side = max((top + bottom) / 2.0, (left + right) / 2.0)
    half = _BAND_FRAC * long_side
    mag = _gradient_magnitude(img)
    _, residuals = _refine_sides(mag, q, half)
    residual = float(np.mean(residuals)) if residuals else 0.0

    mask, s = foreground_mask(img)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n <= 1:
        iou = 0.0
    else:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(np.argmax(areas)) + 1
        iou = _mask_iou(q, labels == largest, s)
    return residual, iou


def _failed(reason: str, holder_hint: str) -> Registration:
    holder = holder_hint if holder_hint in _HOLDER_DIMS_MM else "unknown"
    return Registration(None, None, None, None, None, holder, None, None, None, 0.0, reason)


#: Task 6 refinement band half-width, as a fraction of the card's long side.
_SEGMENT_REFINE_BAND_FRAC = 0.015


def _refine_segment_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Refine a segmenter quad with the slice 1 line fit in a ±1.5 % band."""
    q = order_quad(quad).astype(np.float64)
    top, bottom, left, right = _side_lengths(q)
    long_side = max((top + bottom) / 2.0, (left + right) / 2.0)
    if long_side <= 0.0:
        return order_quad(q)
    half = _SEGMENT_REFINE_BAND_FRAC * long_side
    mag = _gradient_magnitude(img)
    lines, _ = _refine_sides(mag, q, half)
    if lines is None:
        return order_quad(q)
    tl = _line_intersection(lines[3], lines[0])
    tr = _line_intersection(lines[0], lines[1])
    br = _line_intersection(lines[1], lines[2])
    bl = _line_intersection(lines[2], lines[3])
    if any(c is None for c in (tl, tr, br, bl)):
        return order_quad(q)
    return order_quad(np.stack([tl, tr, br, bl]).astype(np.float32))


def _finalize_registration(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder: str,
    card: np.ndarray,
    register_method: str = "rules",
) -> Registration:
    """Warp, orient, back-detect and score an already-found card quad."""
    portrait = _portrait_quad(card)
    canon = warp(img, warp_matrix(portrait, (CANON_W, CANON_H)), (CANON_W, CANON_H))
    is_back = detect_back(canon)
    orientation, _ = orient(canon, pristine)

    final_quad = np.roll(portrait, 2, axis=0) if orientation == 180 else portrait

    # The card is rendered at an integer pixel size; the sub-pixel edge fit lands
    # within ~0.05 px of it, so round to recover the exact native size rather than
    # flooring it away (which would also resample the native warp down by a pixel).
    top, bottom, left, right = _side_lengths(final_quad)
    long_side = max((left + right) / 2.0, (top + bottom) / 2.0)
    nh = int(round(long_side))
    nw = int(round(nh * CARD_ASPECT))
    wm = warp_matrix(final_quad, (nw, nh))
    m = quad_metrics(final_quad, img.shape[:2])
    resid, miou = _measure_quad(img, final_quad)
    q = quality(resid, m, miou)

    ident = None if (is_back or pristine is None) else identity_score(canon, pristine)

    return Registration(
        quad=final_quad.astype(np.float32),
        native_w=nw,
        native_h=nh,
        warp=wm,
        orientation=orientation,
        holder=holder,
        is_back=is_back,
        identity_score=ident,
        aspect_error=float(m.aspect_error),
        register_quality=q,
        register_reason=None,
        register_method=register_method,
    )


def _register_rules_v1(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder_hint: str,
    settings: Settings,
    register_method: str = "rules",
) -> Registration:
    """The slice-1 registration path, byte-for-byte.

    Uses v1 gates regardless of ``settings.registration_rules`` so the v2
    rejection fallback can call it unchanged.
    """
    v1 = settings
    if settings.registration_rules == "v2":
        v1 = settings.model_copy(update={"registration_rules": "v1"})

    quad, _, _, reason = find_card_quad(img, v1)

    # A landscape card fails the portrait-only aspect gate; retry after a 90-deg turn.
    if reason == "aspect":
        quad_r, _, _, reason_r = find_card_quad(_rot90_cw(img), v1)
        if reason_r is None:
            quad = order_quad(_map_rot90_cw_back(quad_r, img.shape))
            reason = None

    if reason is not None:
        return _failed(reason, holder_hint)

    outer = quad
    inner, holder = find_inner_quad(img, outer, v1)
    outer_is_holder = _outer_is_holder(outer)
    if inner is not None:
        card = inner
    else:
        outside = _holder_outside(img, outer, v1)
        if outside is not None:
            card = outer
            holder = outside
        elif outer_is_holder or holder_hint in _HOLDER_DIMS_MM:
            return _failed("holder_no_inner_quad", holder_hint)
        else:
            card = outer
            holder = "none"
    return _finalize_registration(
        img, pristine, holder, card, register_method=register_method
    )


def _v1_fallback(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder_hint: str,
    settings: Settings,
    v2_reason: str,
) -> Registration:
    """Retry a v2 rejection through the slice-1 path, keeping v2's own reason."""
    reg = _register_rules_v1(
        img, pristine, holder_hint, settings, register_method="rules_v1"
    )
    if reg.register_reason is None:
        return reg
    return _failed(v2_reason, holder_hint)


def _register_rules_v2(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder_hint: str,
    settings: Settings,
    grader_hint: str | None,
) -> Registration:
    """Rules v2: search for the card directly when the scene is slab-like."""
    outer, _, _, reason, shape = find_outer_quad(img, settings)
    slabby = (
        grader_hint is not None
        or holder_hint == "slab"
        or shape in ("slab", "toploader")
    )
    if slabby and reason not in ("multi_card", "no_foreground"):
        quad, why = find_card_direct(img, settings)
        if quad is not None:
            if grader_hint is not None or holder_hint == "slab" or shape == "slab":
                holder = "slab"
            elif shape == "toploader":
                holder = "toploader"
            else:
                holder = _holder_outside(img, quad, settings) or "none"
            return _finalize_registration(
                img, pristine, holder, quad, register_method="direct"
            )
        if why == "multi_card":
            return _v1_fallback(img, pristine, holder_hint, settings, "multi_card")
        if reason is None and shape != "card":
            inner, holder = find_inner_quad(img, outer, settings)
            if inner is not None:
                return _finalize_registration(img, pristine, holder, inner)
            outer_is_holder = (
                true_aspect_error(
                    outer, img.shape[:2], settings.card_aspect, settings.focal_range
                )
                > _OUTER_HOLDER_ASPECT_TOL
            )
            outside = _holder_outside(img, outer, settings)
            if outside is not None:
                return _finalize_registration(img, pristine, outside, outer)
            if outer_is_holder or holder_hint in _HOLDER_DIMS_MM:
                return _v1_fallback(img, pristine, holder_hint, settings, "holder_no_inner_quad")
            return _finalize_registration(img, pristine, "none", outer)
        # The direct search found no card and the outer shape is card-like (or
        # otherwise unusable here): fall through to the Task 4 outline path below
        # rather than rejecting the photo outright.

    # Rules v2 fallback: the Task 4 outline path, unchanged.
    quad, _, _, reason = find_card_quad(img, settings)

    if reason == "aspect":
        quad_r, _, _, reason_r = find_card_quad(_rot90_cw(img), settings)
        if reason_r is None:
            quad = order_quad(_map_rot90_cw_back(quad_r, img.shape))
            reason = None

    if reason is not None:
        return _v1_fallback(img, pristine, holder_hint, settings, reason)

    outer = quad
    inner, holder = find_inner_quad(img, outer, settings)
    # v2 measures the outer shape's true (perspective-corrected) proportions, so a
    # tilted bare card is not mistaken for a holder.
    outer_is_holder = (
        true_aspect_error(
            outer, img.shape[:2], settings.card_aspect, settings.focal_range
        )
        > _OUTER_HOLDER_ASPECT_TOL
    )
    if inner is not None:
        card = inner
    else:
        outside = _holder_outside(img, outer, settings)
        if outside is not None:
            card = outer
            holder = outside
        elif outer_is_holder or holder_hint in _HOLDER_DIMS_MM:
            return _v1_fallback(img, pristine, holder_hint, settings, "holder_no_inner_quad")
        else:
            card = outer
            holder = "none"
    return _finalize_registration(img, pristine, holder, card)


def register_photo(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder_hint: str,
    settings: Settings,
    grader_hint: str | None = None,
    segmenter=None,
    corner_finder=None,
) -> Registration:
    """Register the card inside a photo, resolving holder, orientation, back and identity.

    Rules v2 search for the card directly when the scene is slab-like (a slab, a
    toploader outline, or a grader hint) and only fall back to the Task 4 outline
    path otherwise; rules v1 keep the slice 1 path untouched. ``segmenter`` runs
    only when the rules reject the photo, as a last-resort fallback. When a
    ``corner_finder`` is given, ``settings.corner_net`` decides where it sits:
    ``off`` never calls it, ``fallback`` calls it only for rescuable rules
    failures, and ``first`` calls it before the rules; every network quad goes
    through the same gates and ``_finalize_registration`` as a rules quad.
    """
    # Normalise the pipeline's hints before any branch: ungraded photos arrive as
    # float NaN (not None) or an empty string, and a non-string holder hint is unknown.
    if not isinstance(grader_hint, str) or grader_hint == "":
        grader_hint = None
    if not isinstance(holder_hint, str):
        holder_hint = "unknown"

    # Rules v1: the slice 1 path, byte-for-byte.
    if settings.registration_rules != "v2":
        return _register_rules_v1(img, pristine, holder_hint, settings)

    mode = str(settings.corner_net or "off")
    use_net = corner_finder is not None and mode in ("fallback", "first")

    def _segment(result: Registration) -> Registration:
        if (
            segmenter is not None
            and result.register_reason is not None
            and result.register_reason not in ("multi_card", "cut_off", "no_foreground")
        ):
            from cardlab.segment import card_from_masks

            quad, holder, _ = card_from_masks(
                segmenter.masks(img), img.shape[:2], settings
            )
            if quad is not None:
                quad = _refine_segment_quad(img, quad)
                return _finalize_registration(
                    img, pristine, holder, quad, register_method="sam"
                )
        return result

    if use_net and mode == "first":
        from cardlab.cornerfind import net_registration

        net_result, net_reason = net_registration(
            img, pristine, holder_hint, settings, corner_finder
        )
        if net_result is not None:
            return net_result
        # A network that sees two cards or a cut-off card is a hard stop: the rules
        # must not overrule it with a quad from one of the two cards.
        if net_reason in ("multi_card", "cut_off"):
            return _failed(net_reason, holder_hint)
        result = _register_rules_v2(img, pristine, holder_hint, settings, grader_hint)
        if result.register_reason is None:
            return result
        return _segment(result)

    result = _register_rules_v2(img, pristine, holder_hint, settings, grader_hint)
    if result.register_reason is None:
        return result

    if use_net and mode == "fallback":
        if result.register_reason in ("multi_card", "cut_off", "no_foreground"):
            return result
        from cardlab.cornerfind import net_registration

        net_result, _ = net_registration(
            img, pristine, holder_hint, settings, corner_finder
        )
        if net_result is not None:
            return net_result
        # The network's quad did not pass; keep the rules' own reason.
        return _segment(result)

    return _segment(result)
