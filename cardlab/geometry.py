"""Measured-geometry vocabulary shared by every vision stage.

Conventions fixed here are permanent; tasks 7-11 are written against them.

* ``order_quad`` returns corners in image order TL, TR, BR, BL (x right, y down),
  which is the order ``cv2.getPerspectiveTransform`` expects for a source quad.
* ``warp_matrix`` returns the *source -> warp* 3 x 3 transform; ``warp`` applies it.
* ``native_size`` floors the long side so native warps never resample upward.
* ``px_per_mm`` is ``sqrt(area_px) / sqrt(63 * 88)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CARD_W_MM = 63.0
CARD_H_MM = 88.0
CARD_ASPECT = 0.715882  # 63 x 88 mm, verbatim from the spec


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL by image position (x right, y down)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts[:, 0] + pts[:, 1]  # x + y: smallest is TL, largest is BR
    d = pts[:, 1] - pts[:, 0]  # y - x: smallest is TR, largest is BL
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.stack([tl, tr, br, bl]).astype(np.float32)


def _side_lengths(quad: np.ndarray) -> tuple[float, float, float, float]:
    """(top, bottom, left, right) lengths of a TL, TR, BR, BL quad."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    top = float(np.linalg.norm(q[1] - q[0]))
    bottom = float(np.linalg.norm(q[2] - q[3]))
    left = float(np.linalg.norm(q[3] - q[0]))
    right = float(np.linalg.norm(q[2] - q[1]))
    return top, bottom, left, right


def native_size(quad: np.ndarray) -> tuple[int, int]:
    """``(w, h)`` at native scale: ``h = floor(mean of the two long sides + 0.01)``.

    The two long sides are the longer opposite pair (the vertical pair on a
    portrait-ordered quad); ``w = round(h * 0.715882)``.
    """
    top, bottom, left, right = _side_lengths(quad)
    vertical = (left + right) / 2.0
    horizontal = (top + bottom) / 2.0
    h = int(np.floor(max(vertical, horizontal) + 0.01))
    w = int(round(h * CARD_ASPECT))
    return (w, h)


def _quad_area(quad: np.ndarray) -> float:
    """Shoelace area of a 4 x 2 quad."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    x = q[:, 0]
    y = q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@dataclass
class QuadMetrics:
    aspect_error: float
    max_angle_err_deg: float
    area_ratio: float
    convex: bool


def quad_metrics(quad: np.ndarray, image_shape: tuple) -> QuadMetrics:
    """Measure a TL, TR, BR, BL quad against the card-aspect and its image."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    top, bottom, left, right = _side_lengths(q)
    w = (top + bottom) / 2.0
    h = (left + right) / 2.0
    # A degenerate quad (two opposite corners coincide) has a zero side mean and
    # therefore no aspect ratio; report it as infinitely far from the card aspect
    # rather than dividing by zero so every caller's aspect gate rejects it.
    if w == 0.0 or h == 0.0:
        aspect_error = float("inf")
    else:
        aspect_error = abs(w / h - CARD_ASPECT) / CARD_ASPECT

    angles: list[float] = []
    for i in range(4):
        a = q[i]
        v1 = q[(i - 1) % 4] - a
        v2 = q[(i + 1) % 4] - a
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 == 0.0 or n2 == 0.0:
            angles.append(90.0)
            continue
        cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cosang))))
    max_angle_err_deg = float(max(abs(a - 90.0) for a in angles))

    area_ratio = _quad_area(q) / (float(image_shape[0]) * float(image_shape[1]))
    convex = bool(cv2.isContourConvex(q.reshape(4, 1, 2).astype(np.float32)))
    return QuadMetrics(aspect_error, max_angle_err_deg, area_ratio, convex)


def warp_matrix(quad: np.ndarray, size: tuple[int, int], margin_px: int = 0) -> np.ndarray:
    """3 x 3 source -> warp transform mapping ``quad`` onto a ``size`` rect.

    With ``margin_px = m`` the card quad maps to the inner rect offset by ``m``
    inside a canvas of ``(w + 2m, h + 2m)``; pass that enlarged size to ``warp``.
    """
    w, h = size
    m = int(margin_px)
    src = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [[m, m], [w + m, m], [w + m, h + m], [m, h + m]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(src, dst)


def warp(img: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Apply ``m`` and return an image of shape ``(size[1], size[0])``."""
    w, h = size
    return cv2.warpPerspective(img, m, (int(w), int(h)), flags=cv2.INTER_LINEAR)


def px_per_mm(quad: np.ndarray) -> float:
    """``sqrt(area_px) / sqrt(63 * 88)``."""
    return float(np.sqrt(_quad_area(quad)) / np.sqrt(CARD_W_MM * CARD_H_MM))


def true_aspect_error(
    quad: np.ndarray,
    image_shape: tuple,
    target: float = CARD_ASPECT,
    focal_range: tuple[float, float] = (0.6, 2.0),
) -> float:
    """Relative error ``|w/h - target| / target`` of a quad's true proportions.

    Perspective-corrected (Zhang & He, whiteboard scanning) estimate of the real
    width/height ratio of the rectangle whose image is ``quad`` (TL, TR, BR, BL),
    with the principal point at the image centre ``(u0, v0)``. A landscape outline
    is compared against ``target`` and its mirror ``1 / target`` via
    ``min(err(w/h), err(h/w))``.

    Degenerate input (zero-area or self-intersecting quad, or vanishing points at
    infinity that leave no focal-length solution) never raises: it returns
    ``float("inf")`` so every caller's aspect gate rejects it.
    """
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if _quad_area(q) <= 0.0:
        return float("inf")

    h_img, w_img = int(image_shape[0]), int(image_shape[1])
    u0 = w_img / 2.0
    v0 = h_img / 2.0
    long_side = float(max(h_img, w_img))

    def _hom(pt: np.ndarray) -> np.ndarray:
        return np.array([pt[0], pt[1], 1.0], dtype=np.float64)

    # m1, m2, m3, m4 = homogeneous TL, TR, BL, BR (note: m3 is BL, m4 is BR).
    m1, m2, m3, m4 = (_hom(q[i]) for i in (0, 1, 3, 2))

    c14 = np.cross(m1, m4)
    c24 = np.cross(m2, m4)
    c34 = np.cross(m3, m4)

    den_k2 = float(np.dot(c24, m3))
    den_k3 = float(np.dot(c34, m2))
    if abs(den_k2) < 1e-12 or abs(den_k3) < 1e-12:
        return float("inf")

    k2 = float(np.dot(c14, m3)) / den_k2
    k3 = float(np.dot(c14, m2)) / den_k3
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1

    # A vanishing point whose third homogeneous coordinate is negligible next to
    # its largest component lies effectively at infinity (its two edges are
    # parallel). Snap it to exactly zero: a fitted quad's near-parallel edges
    # otherwise leave a noise-level ``n[2]`` that the focal-length branch turns
    # into a wildly wrong focal length. The focal search below then handles the
    # one-vanishing-point case.
    for n in (n2, n3):
        if abs(n[2]) <= 1e-6 * max(abs(n[0]), abs(n[1]), 1.0):
            n[2] = 0.0

    def _ratio_error(ratio: float) -> float:
        if not np.isfinite(ratio) or ratio <= 0.0:
            return float("inf")
        err_w_h = abs(ratio - target) / target
        err_h_w = abs(1.0 / ratio - target) / target
        return min(err_w_h, err_h_w)

    def _error_for_f(f: float) -> float:
        a = np.array([[f, 0.0, u0], [0.0, f, v0], [0.0, 0.0, 1.0]], dtype=np.float64)
        a_inv = np.linalg.inv(a)
        b = a_inv.T @ a_inv
        num = float(n2 @ b @ n2)
        den = float(n3 @ b @ n3)
        if den <= 0.0 or num < 0.0:
            return float("inf")
        return _ratio_error(float(np.sqrt(num / den)))

    if abs(n2[2]) > 1e-9 and abs(n3[2]) > 1e-9:
        n2x, n2y, n2z = n2
        n3x, n3y, n3z = n3
        f_sq = -(
            (n2x * n3x - (n2x * n3z + n2z * n3x) * u0 + n2z * n3z * u0 * u0)
            + (n2y * n3y - (n2y * n3z + n2z * n3y) * v0 + n2z * n3z * v0 * v0)
        ) / (n2z * n3z)
        if f_sq > 0.0:
            return _error_for_f(float(np.sqrt(f_sq)))

    # No usable focal length: search 15 focal values across the plausible range.
    focal_px = np.linspace(
        focal_range[0] * long_side, focal_range[1] * long_side, 15
    )
    return float(min(_error_for_f(float(f)) for f in focal_px))
