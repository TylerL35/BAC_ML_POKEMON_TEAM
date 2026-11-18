"""Centering by artwork alignment (stage 3, piece 1).

The alignment core: warp a registered photo's card to the 1024 x 1430 canon grid,
align its artwork to the card's reference image with phase correlation then ECC
(affine), and read the four borders (in mm) off the resulting transform using the
reference's frame. ``frame_mm`` is the reference's actual frame position (the frame
where it really sits on the canon); it is used exactly as given — centering never
measures or corrects a reference's own frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cardlab import geometry
from cardlab.pristine import CANON_H, CANON_W

__all__ = [
    "Alignment",
    "align_to_reference",
    "borders_from_alignment",
    "canon_warp",
    "psa_ratio",
]


@dataclass
class Alignment:
    """A reference-canon -> photo-canon alignment at full resolution."""

    affine: np.ndarray  # 2 x 3 float64, reference-canon px -> photo-canon px
    confidence: float   # ECC correlation, 0.0 when ECC fails
    scale: float        # sqrt(|det(affine[:, :2])|)


def canon_warp(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp the card in ``img`` (given its ``quad``) onto the canon grid.

    The card's edges land on the image edges: ``(CANON_H, CANON_W, 3)``.
    """
    m = geometry.warp_matrix(quad, (CANON_W, CANON_H), margin_px=0)
    return geometry.warp(img, m, (CANON_W, CANON_H))


def psa_ratio(frac: float) -> str:
    """PSA-style centering ratio: larger side first, whole percent."""
    a = int(round(100.0 * float(frac)))
    a = max(0, min(100, a))
    b = 100 - a
    if a >= b:
        return f"{a}/{b}"
    return f"{b}/{a}"


def align_to_reference(
    photo_canon: np.ndarray,
    ref_canon: np.ndarray,
    frame_mm: tuple[float, float, float, float],
) -> Alignment:
    """Align ``photo_canon``'s artwork to ``ref_canon``'s artwork.

    ``frame_mm`` is the reference's (L, R, T, B) frame position in mm; it defines
    the art window that is matched and the frame edges later read off the
    alignment. It is used exactly as given — no reference-frame measurement or
    correction is applied. Returns ``Alignment(identity, 0.0, 1.0)`` when ECC does
    not converge.
    """
    left, right, top, bottom = (float(v) for v in frame_mm)
    w_h = CANON_W // 2
    h_h = CANON_H // 2

    # Both canons -> grey float32 at half resolution, slightly blurred.
    ref_grey = cv2.cvtColor(ref_canon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ref_grey = cv2.resize(ref_grey, (w_h, h_h), interpolation=cv2.INTER_AREA)
    ref_grey = cv2.GaussianBlur(ref_grey, (0, 0), 1.0)

    photo_grey = cv2.cvtColor(photo_canon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    photo_grey = cv2.resize(photo_grey, (w_h, h_h), interpolation=cv2.INTER_AREA)
    photo_grey = cv2.GaussianBlur(photo_grey, (0, 0), 1.0)

    # Occlusion mask for the ECC input: bright glare (LAB L > 245) and dark
    # coverings such as a finger or sticker (LAB L < 30) are dilated so their
    # blurred edges are ignored, and their grey values are replaced with the
    # median of the rest so they cannot bias the match.
    photo_half_bgr = cv2.resize(photo_canon, (w_h, h_h), interpolation=cv2.INTER_AREA)
    lab_l = cv2.cvtColor(photo_half_bgr, cv2.COLOR_BGR2LAB)[..., 0]
    occluded = (lab_l > 245) | (lab_l < 30)
    occluded = cv2.dilate(occluded.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if occluded.any() and not occluded.all():
        photo_grey[occluded] = float(np.median(photo_grey[~occluded]))
    ecc_mask = np.where(~occluded, 255, 0).astype(np.uint8)

    # Art window on the reference (half res): inside the frame plus 2 % of each
    # dimension.
    x0 = (left / 63.0 + 0.02) * w_h
    x1 = (1.0 - right / 63.0 - 0.02) * w_h
    y0 = (top / 88.0 + 0.02) * h_h
    y1 = (1.0 - bottom / 88.0 - 0.02) * h_h
    x0i, x1i = int(round(x0)), int(round(x1))
    y0i, y1i = int(round(y0)), int(round(y1))

    ref_window = ref_grey[y0i:y1i, x0i:x1i]
    photo_window = photo_grey[y0i:y1i, x0i:x1i]

    # Coarse translational estimate from phase correlation.
    win_h, win_w = ref_window.shape
    hanning = np.outer(np.hanning(win_h), np.hanning(win_w)).astype(np.float32)
    shift, _ = cv2.phaseCorrelate(ref_window, photo_window, hanning)
    sx, sy = float(shift[0]), float(shift[1])

    # Fine affine refinement. The warp maps the reference-window's coordinates
    # (window-local, anchored at (x0i, y0i) in the half-res reference) onto the
    # half-res photo.
    warp = np.array(
        [[1.0, 0.0, x0i + sx], [0.0, 1.0, y0i + sy]], dtype=np.float32
    )
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        ret = cv2.findTransformECC(
            ref_window, photo_grey, warp, cv2.MOTION_AFFINE, criteria, ecc_mask, 5
        )
    except cv2.error:
        return Alignment(np.eye(2, 3, dtype=np.float64), 0.0, 1.0)

    # cv2.findTransformECC returns (correlation, warp_matrix).
    correlation = float(ret[0])
    a = np.asarray(ret[1], dtype=np.float64)
    m = a[:, :2]
    t = a[:, 2]

    # Fold into the full-res reference -> photo affine:
    #   p -> 2 * A * (p / 2 - (x0i, y0i))
    anchor = np.array([x0i, y0i], dtype=np.float64)
    affine = np.empty((2, 3), dtype=np.float64)
    affine[:, :2] = m
    affine[:, 2] = 2.0 * (t - m @ anchor)
    scale = float(np.sqrt(abs(np.linalg.det(affine[:, :2]))))
    return Alignment(affine, correlation, scale)


def borders_from_alignment(
    alignment: Alignment,
    frame_mm: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Read the photo's (L, R, T, B) borders in mm off an alignment.

    The four frame-edge midpoints of the reference are mapped through the affine;
    their photo-canon positions are converted back to mm with the 63 x 88 mm card
    size.
    """
    left, right, top, bottom = (float(v) for v in frame_mm)
    w = float(CANON_W)
    h = float(CANON_H)

    pts = np.array(
        [
            [left * w / 63.0, h / 2.0],
            [w - right * w / 63.0, h / 2.0],
            [w / 2.0, top * h / 88.0],
            [w / 2.0, h - bottom * h / 88.0],
        ],
        dtype=np.float64,
    )
    affine = np.asarray(alignment.affine, dtype=np.float64)
    mapped = affine @ np.vstack([pts.T, np.ones(4)])
    x_left = float(mapped[0, 0])
    x_right = float(mapped[0, 1])
    y_top = float(mapped[1, 2])
    y_bottom = float(mapped[1, 3])

    return (
        x_left * 63.0 / w,
        (w - x_right) * 63.0 / w,
        y_top * 88.0 / h,
        (h - y_bottom) * 88.0 / h,
    )
