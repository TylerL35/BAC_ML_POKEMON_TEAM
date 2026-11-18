"""Centering by artwork alignment (stage 3, piece 1).

The alignment core: warp a registered photo's card to the 1024 x 1430 canon grid,
align its artwork to the card's reference image with phase correlation then ECC
(affine), and read the four borders (in mm) off the resulting transform using the
reference's nominal frame. ``synth.render_miscut`` provides synthetic ground truth
for the tests; the reference frame itself and the fallback line search arrive in
later tasks.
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


def _measure_frame_edges(
    ref_canon: np.ndarray,
    frame_mm: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Measure the reference's actual (L, R, T, B) frame edges in canon px.

    The printed frame is the steepest border->art step near the nominal frame
    position, read off the mean grey profile over the middle 60 % of each side.
    The reference may land a few tenths of a millimetre away from the nominal
    frame after its own resize chain; ``borders_from_alignment`` needs that
    difference so the affine can carry the nominal frame onto the photo's real
    frame.
    """
    h, w = ref_canon.shape[:2]
    grey = cv2.cvtColor(ref_canon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r0, r1 = int(0.2 * h), int(0.8 * h)
    c0, c1 = int(0.2 * w), int(0.8 * w)
    col_profile = grey[r0:r1, :].mean(axis=0)
    row_profile = grey[:, c0:c1].mean(axis=1)

    nom_l = float(frame_mm[0]) / 63.0 * w
    nom_r = float(frame_mm[1]) / 63.0 * w
    nom_t = float(frame_mm[2]) / 88.0 * h
    nom_b = float(frame_mm[3]) / 88.0 * h

    def find(profile: np.ndarray, nominal: float, dim: int) -> float:
        search = max(4, int(0.04 * dim))
        lo = max(1, int(round(nominal)) - search)
        hi = min(len(profile) - 2, int(round(nominal)) + search)
        if hi - lo < 2:
            return float(nominal)
        grad = np.abs(np.diff(profile))
        return float(lo + int(np.argmax(grad[lo:hi + 1])) + 0.5)

    return (
        find(col_profile, nom_l, w),
        find(col_profile[::-1], nom_r, w),
        find(row_profile, nom_t, h),
        find(row_profile[::-1], nom_b, h),
    )


def _correct_frame(
    raw_affine: np.ndarray,
    ref_canon: np.ndarray,
    frame_mm: tuple[float, float, float, float],
) -> tuple[np.ndarray, float]:
    """Compose the reference's nominal-frame -> measured-frame map into an affine.

    ``borders_from_alignment`` maps the *nominal* frame midpoints through the
    affine, so the affine must carry the reference's nominal frame onto the photo's
    real frame. The correction is a small per-axis scale (symmetric frames only);
    when the measured frame deviates from nominal by more than 1 mm the nominal
    frame is trusted as-is.
    """
    l_meas, r_meas, t_meas, b_meas = _measure_frame_edges(ref_canon, frame_mm)
    w = float(CANON_W)
    h = float(CANON_H)
    nom_l = float(frame_mm[0]) / 63.0 * w
    nom_r = float(frame_mm[1]) / 63.0 * w
    nom_t = float(frame_mm[2]) / 88.0 * h
    nom_b = float(frame_mm[3]) / 88.0 * h

    def axis_correction(
        nom_lo: float,
        nom_hi: float,
        meas_lo: float,
        meas_hi: float,
        dim: float,
        mm: float,
    ) -> tuple[float, float]:
        dev_lo = abs(meas_lo - nom_lo) * mm / dim
        dev_hi = abs(meas_hi - nom_hi) * mm / dim
        if dev_lo > 1.0 or dev_hi > 1.0:
            return 1.0, 0.0
        denom = (dim - nom_hi) - nom_lo
        src = (dim - meas_hi) - meas_lo
        if denom < 1.0:
            return 1.0, 0.0
        s = src / denom
        o = meas_lo - s * nom_lo
        return s, o

    sx, ox = axis_correction(nom_l, nom_r, l_meas, r_meas, w, 63.0)
    sy, oy = axis_correction(nom_t, nom_b, t_meas, b_meas, h, 88.0)

    m = raw_affine[:, :2]
    t = raw_affine[:, 2]
    s_lin = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float64)
    s_off = np.array([ox, oy], dtype=np.float64)
    affine = np.empty((2, 3), dtype=np.float64)
    affine[:, :2] = m @ s_lin
    affine[:, 2] = t + m @ s_off
    det = float(np.linalg.det(affine[:, :2]))
    scale = float(np.sqrt(abs(det)))
    return affine, scale


def align_to_reference(
    photo_canon: np.ndarray,
    ref_canon: np.ndarray,
    frame_mm: tuple[float, float, float, float],
) -> Alignment:
    """Align ``photo_canon``'s artwork to ``ref_canon``'s artwork.

    ``frame_mm`` is the reference's nominal (L, R, T, B) borders in mm; it defines
    the art window that is matched and the frame edges that are later read off the
    alignment. Returns ``Alignment(identity, 0.0, 1.0)`` when ECC does not converge.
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
    # coverings such as a finger or sticker (LAB L < 30, review focus 3) are
    # dilated so their blurred edges are ignored, and their grey values are
    # replaced with the median of the rest so they cannot bias the match.
    photo_half_bgr = cv2.resize(photo_canon, (w_h, h_h), interpolation=cv2.INTER_AREA)
    lab_l = cv2.cvtColor(photo_half_bgr, cv2.COLOR_BGR2LAB)[..., 0]
    occluded = (lab_l > 245) | (lab_l < 30)
    occluded = cv2.dilate(occluded.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if occluded.any() and not occluded.all():
        photo_grey[occluded] = float(np.median(photo_grey[~occluded]))
    ecc_mask = np.where(~occluded, 255, 0).astype(np.uint8)

    # Art window on the reference (half res): inside the nominal frame plus 2 % of
    # each dimension.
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
    raw = np.empty((2, 3), dtype=np.float64)
    raw[:, :2] = m
    raw[:, 2] = 2.0 * (t - m @ anchor)

    affine, scale = _correct_frame(raw, ref_canon, frame_mm)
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
