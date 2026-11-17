"""Segmentation fallback: SAM 2.1 automatic masks and mask-to-card selection.

The heavy imports (``torch``, ``sam2``) live inside ``Sam2Segmenter.masks`` so
importing this module never loads torch. ``card_from_masks`` turns a list of
boolean masks into the card's quad, holder and a failure reason.
"""
from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from cardlab.config import Settings
from cardlab.geometry import order_quad, quad_metrics, true_aspect_error
from cardlab.register import _classify_insets, _outer_ppm, _side_insets_mm

#: long side the image is downscaled to before segmenting.
_LONG_SIDE = 1024
#: a mask/quad must cover this fraction of the image (open interval).
_AREA_MIN_FRAC = 0.05
_AREA_MAX_FRAC = 0.995
#: a mask must fill at least this share of its fitted quad.
_MASK_FILL_MIN = 0.90
#: lot (multi-card) gate: another non-overlapping card mask needs this share of
#: the largest card mask's area.
_MULTI_AREA_FRAC = 0.4
#: two masks count as non-overlapping when their intersection is under this
#: share of the smaller.
_MULTI_OVERLAP_FRAC = 0.05
#: a card mask must sit this far inside a larger kept mask to be "nested".
_CONTAINMENT_FRAC = 0.95
#: per-side line fit uses contour points between these fractions along the side
#: and within this fraction of the side's length from it (keeps rounded corners
#: from pulling the quad in).
_SIDE_T_MIN = 0.15
_SIDE_T_MAX = 0.85
_SIDE_DIST_FRAC = 0.05
_SIDE_MIN_POINTS = 10


class Segmenter(Protocol):
    name: str

    def masks(self, img: np.ndarray) -> list[np.ndarray]: ...


def _line_intersection(
    l1: tuple[np.ndarray, np.ndarray], l2: tuple[np.ndarray, np.ndarray]
) -> np.ndarray | None:
    """Intersect two (point, unit_dir) lines."""
    (p1, d1), (p2, d2) = l1, l2
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-9:
        return None
    dp = p2 - p1
    t = (dp[0] * d2[1] - dp[1] * d2[0]) / denom
    return p1 + t * d1


def _sidefit(points: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
    """Fit one line per side to the contour points and intersect neighbours.

    ``points`` is the mask's largest external contour (N x 2); ``seed`` an
    ordered (TL, TR, BR, BL) coarse quad. Only the middle 70 % of each side is
    used, so the rounded corners cannot pull the fitted lines inward.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4:
        return None
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(4):
        a, b = seed[i], seed[(i + 1) % 4]
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            return None
        u = (b - a) / length
        n = np.array([-u[1], u[0]], dtype=np.float64)
        rel = pts - a
        t = rel @ u
        dist = np.abs(rel @ n)
        sel = (
            (t > _SIDE_T_MIN * length)
            & (t < _SIDE_T_MAX * length)
            & (dist < _SIDE_DIST_FRAC * length)
        )
        if int(sel.sum()) < _SIDE_MIN_POINTS:
            return None
        vx, vy, x0, y0 = cv2.fitLine(
            pts[sel], cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        lines.append(
            (np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64))
        )

    out: list[np.ndarray] = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        a_mat = np.array([d1, -d2]).T
        det = float(np.linalg.det(a_mat))
        if abs(det) < 1e-6:
            return None
        s = np.linalg.solve(a_mat, p2 - p1)
        out.append(p1 + s[0] * d1)
    return order_quad(np.array(out, dtype=np.float32))


def _mask_quad(mask: np.ndarray) -> np.ndarray | None:
    """Four corners of the largest external contour, sub-pixel, or ``None``."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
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
    long_side = float(max(bw, bh))
    if long_side < 4.0:
        return None

    seed = None
    for frac in np.arange(0.005, 0.30, 0.005):
        ap = cv2.approxPolyDP(hull, frac * long_side, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            seed = ap.reshape(4, 2).astype(np.float32)
            break
    if seed is None:
        return None
    return _sidefit(contour, order_quad(seed))


def _overlap_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection area of two boolean masks, as a share of the smaller."""
    inter = float(np.logical_and(a, b).sum())
    smaller = min(float(a.sum()), float(b.sum()))
    return inter / smaller if smaller > 0.0 else 0.0


def _contained_in(inner: np.ndarray, outer: np.ndarray) -> bool:
    """Whether at least 95 % of ``inner`` lies inside ``outer``."""
    area = float(inner.sum())
    if area <= 0.0:
        return False
    return float(np.logical_and(inner, outer).sum()) / area >= _CONTAINMENT_FRAC


class _KeptMask:
    __slots__ = ("quad", "mask", "area", "is_card")

    def __init__(self, quad: np.ndarray, mask: np.ndarray, area: float, is_card: bool):
        self.quad = quad
        self.mask = mask
        self.area = area
        self.is_card = is_card


def card_from_masks(
    masks: list[np.ndarray], image_shape: tuple, settings: Settings
) -> tuple[np.ndarray | None, str, str | None]:
    """Choose the card from SAM masks; ``(quad, holder, reason)``.

    ``quad`` is TL, TR, BR, BL in image pixels; ``holder`` is ``"none"`` for a
    bare card or a holder kind; ``reason`` is ``None`` on success, else
    ``"multi_card"`` or ``"no_card_mask"``.
    """
    h_img, w_img = int(image_shape[0]), int(image_shape[1])
    image_area = float(h_img * w_img)
    margin = float(settings.edge_margin_px)

    kept: list[_KeptMask] = []
    for mask in masks:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape[:2] != (h_img, w_img):
            continue
        quad = _mask_quad(mask)
        if quad is None:
            continue
        area = float(mask.sum())
        coverage = area / image_area
        if not (_AREA_MIN_FRAC <= coverage <= _AREA_MAX_FRAC):
            continue
        if (
            float(quad[:, 0].min()) < margin
            or float(quad[:, 0].max()) > w_img - 1.0 - margin
            or float(quad[:, 1].min()) < margin
            or float(quad[:, 1].max()) > h_img - 1.0 - margin
        ):
            continue
        card_err = true_aspect_error(
            quad, image_shape, settings.card_aspect, settings.focal_range
        )
        slab_err = true_aspect_error(
            quad, image_shape, settings.slab_aspect, settings.focal_range
        )
        top_err = true_aspect_error(
            quad, image_shape, settings.toploader_aspect, settings.focal_range
        )
        if not (
            card_err <= settings.aspect_tol
            or slab_err <= settings.aspect_tol
            or top_err <= settings.aspect_tol
        ):
            continue
        quad_area = float(cv2.contourArea(quad.reshape(4, 1, 2).astype(np.float32)))
        if quad_area <= 0.0 or area / quad_area < _MASK_FILL_MIN:
            continue
        kept.append(_KeptMask(quad, mask, area, card_err <= settings.aspect_tol))

    card_shaped = [k for k in kept if k.is_card]
    if not card_shaped:
        return None, "unknown", "no_card_mask"

    largest = max(k.area for k in card_shaped)
    big = [k for k in card_shaped if k.area >= _MULTI_AREA_FRAC * largest]
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            if _overlap_fraction(big[i].mask, big[j].mask) < _MULTI_OVERLAP_FRAC:
                return None, "unknown", "multi_card"

    nested = [
        c for c in card_shaped
        if any(a.area > c.area and _contained_in(c.mask, a.mask) for a in kept)
    ]
    if nested:
        chosen = min(nested, key=lambda k: k.area)
        parent = max(
            (a for a in kept if a.area > chosen.area and _contained_in(chosen.mask, a.mask)),
            key=lambda a: a.area,
        )
        ppm = _outer_ppm(parent.quad)
        insets = _side_insets_mm(parent.quad, chosen.quad, ppm)
        return chosen.quad, _classify_insets(insets), None

    chosen = max(card_shaped, key=lambda k: k.area)
    return chosen.quad, "none", None


class Sam2Segmenter:
    """Lazy SAM 2.1 automatic mask generator behind the ``Segmenter`` protocol."""

    def __init__(self, checkpoint: str, device: str | None = None, points_per_side: int = 16):
        self.checkpoint = checkpoint
        self.device = device
        self.points_per_side = points_per_side
        self.name = "sam2"
        self._amg = None

    def masks(self, img: np.ndarray) -> list[np.ndarray]:
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2_hf

        if self._amg is None:
            device = self.device
            if device is None:
                device = "mps" if torch.backends.mps.is_available() else "cpu"
            model = build_sam2_hf(self.checkpoint, device=device)
            self._amg = SAM2AutomaticMaskGenerator(
                model, points_per_side=self.points_per_side
            )

        h_img, w_img = img.shape[:2]
        scale = min(1.0, _LONG_SIDE / float(max(h_img, w_img)))
        if scale < 1.0:
            sw, sh = int(round(w_img * scale)), int(round(h_img * scale))
            small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small = img

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        anns = self._amg.generate(rgb)

        masks: list[np.ndarray] = []
        for ann in anns:
            m = np.asarray(ann["segmentation"], dtype=bool)
            if m.shape[:2] != (h_img, w_img):
                m = cv2.resize(
                    m.astype(np.uint8), (w_img, h_img), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            masks.append(m)
        return masks
