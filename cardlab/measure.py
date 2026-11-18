"""Stage 3 measurement: centering, silhouette, whitening and colour cast.

Everything here is deterministic geometry on the *native warp* — the card quad
warped to its native size plus a 4 % margin so the outline can dip outward or
inward without clipping. The numbers produced here are what the scorer learns
from, so the centering edge search is sub-pixel:

* Centering (spec 8.1) — for each side a search band centred on the pristine
  frame position (+/- 100 % of the nominal border width); along up to 400
  scanlines the strongest LAB step is located with parabolic subpixel
  refinement, glare scanlines (L > 250) are rejected, and a degree-2 polynomial
  is RANSAC-fitted over the side; its mean offset from the card edge is the
  border width. ``centering_lr = L / (L + R)``.
* Silhouette (spec 8.2) — the foreground outline inside the margin warp against
  an ideal rounded rectangle with the pristine corner radius; the deviation is
  the signed distance, passed through a 5-sample median filter along the contour
  so single-pixel noise is ignored while a corner nick survives.
* Whitening (spec 8.3) — per side, the band between the card edge and the frame
  (outer 2.5 % on a back); the fraction of band pixels lighter than the band
  median by more than 3 MAD and no more saturated than the band median.
* Colour cast (spec 8.4) — LAB distance between the band's median and the
  pristine border colour, on plain borders only.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import median_filter

from cardlab.config import Settings
from cardlab.geometry import px_per_mm, warp, warp_matrix
from cardlab.pristine import BACK_BAND_FRAC, PristineRef
from cardlab.register import Registration

_MARGIN_FRAC = 0.04
_MAX_SCANLINES = 400
_BAND_FRAC = 1.0       # search band = nominal frame position +/- 100 % of the nominal border
_BAND_LO_MIN = 2.0     # never sample closer than this to the card edge (warp blend artifact)
_RANSAC_TOL = 2.0      # inlier tolerance in native px for the frame-edge polynomial
_RANSAC_ITERS = 200
_INLIER_FRAC_MIN = 0.4
_GLARE_L_MIN = 250.0   # a scanline whose band profile reaches this L is glare, rejected
_WHITEN_K = 3.0
_SILHOUETTE_MEDIAN = 5
_FG_DE = 12.0          # foreground mask: delta-E vs the sampled background


@dataclass
class Measurement:
    px_per_mm: float
    centering_lr: float | None
    centering_tb: float | None
    centering_measurable: bool
    centering_reason: str | None
    borders_mm: tuple[float, float, float, float] | None
    silhouette_dev_mm: float
    border_kind: str
    whitening: dict[str, float] | None
    color_cast: float | None
    whitening_mask: np.ndarray | None
    whitening_band: tuple[int, int, int, int] | None
    outline_dev: np.ndarray


# ---------------------------------------------------------------------------
# Native warp
# ---------------------------------------------------------------------------

def _native_warp(img: np.ndarray, reg: Registration) -> tuple[np.ndarray, int]:
    margin = int(round(_MARGIN_FRAC * reg.native_h))
    wm = warp_matrix(reg.quad, (reg.native_w, reg.native_h), margin_px=margin)
    w = warp(img, wm, (reg.native_w + 2 * margin, reg.native_h + 2 * margin))
    return w, margin


def _frame_px(pristine: PristineRef, native_w: int, native_h: int) -> tuple[float, float, float, float]:
    ff = pristine.frame_frac
    return ff[0] * native_w, ff[1] * native_w, ff[2] * native_h, ff[3] * native_h


def _frame_px_from_mm(
    frame_mm: tuple[float, float, float, float], native_w: int, native_h: int
) -> tuple[float, float, float, float]:
    """A (L, R, T, B) frame in mm as native pixels."""
    return (
        frame_mm[0] / 63.0 * native_w,
        frame_mm[1] / 63.0 * native_w,
        frame_mm[2] / 88.0 * native_h,
        frame_mm[3] / 88.0 * native_h,
    )


def _search_band(fp: float) -> tuple[float, float]:
    """The scan band for a nominal frame position ``fp`` (native px from the edge).

    +/- 100 % of the nominal border, but never closer than ``_BAND_LO_MIN`` to the
    card edge: the native warp blends the card's edge with the background over a
    pixel or two, and that blend would otherwise read as a stronger step than the
    printed frame edge.
    """
    return max(_BAND_LO_MIN, fp - _BAND_FRAC * fp), fp + _BAND_FRAC * fp


# ---------------------------------------------------------------------------
# Centering
# ---------------------------------------------------------------------------

def _band_profile(
    lab: np.ndarray,
    side: str,
    scan: float,
    band_lo: float,
    band_hi: float,
    margin: int,
    native_w: int,
    native_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """LAB samples ``(ds, prof)`` along one inward scanline.

    ``ds`` is the distance from the card edge in native pixels and ``prof`` the
    corresponding LAB values (N x 3). For ``r`` and ``b`` the profile is sampled
    from the right/bottom edge inward.
    """
    h, w = lab.shape[:2]
    d0 = int(np.floor(band_lo))
    d1 = int(np.ceil(band_hi)) + 1
    ds = np.arange(d0, d1, dtype=np.float64)

    if side in ("l", "r"):
        y = int(np.clip(int(round(scan)), 0, h - 1))
        if side == "l":
            xs = margin + ds
        else:
            xs = margin + native_w - 1 - ds
        xs = np.clip(xs, 0, w - 1).astype(np.int64)
        prof = lab[y, xs]
    else:
        x = int(np.clip(int(round(scan)), 0, w - 1))
        if side == "t":
            ys = margin + ds
        else:
            ys = margin + native_h - 1 - ds
        ys = np.clip(ys, 0, h - 1).astype(np.int64)
        prof = lab[ys, x]

    return ds, prof


def _step_profile(
    lab: np.ndarray,
    side: str,
    scan: float,
    band_lo: float,
    band_hi: float,
    margin: int,
    native_w: int,
    native_h: int,
    glare_l: float = _GLARE_L_MIN,
) -> tuple[float, float, bool]:
    """Subpixel position of the strongest LAB step along one inward scanline.

    Returns ``(position, strength, glare)``: the position is the distance from the
    card edge in native pixels (the step sits at the midpoint between the two
    sampled pixels it separates), the strength is the LAB delta-E step at that
    position (near zero when the scanline saw no frame edge inside the band), and
    ``glare`` is True when the scanline's band profile reaches LAB ``L > glare_l``
    (a glare streak the fit must reject). For ``r`` and ``b`` the profile is
    sampled from the right/bottom edge inward so the returned value is a distance
    from that same edge.
    """
    ds, prof = _band_profile(
        lab, side, scan, band_lo, band_hi, margin, native_w, native_h
    )

    if prof.shape[0] < 3:
        return float(band_lo), 0.0, False

    glare = bool(np.any(prof[:, 0] > glare_l))
    d = np.sqrt(np.sum((prof[1:] - prof[:-1]).astype(np.float64) ** 2, axis=1))
    k = int(np.argmax(d))
    lo = max(0, k - 1)
    hi = min(len(d) - 1, k + 1)
    g0, g1, g2 = float(d[lo]), float(d[k]), float(d[hi])
    denom = g0 - 2.0 * g1 + g2
    delta = 0.5 * (g0 - g2) / denom if abs(denom) > 1e-9 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    # For ``r``/``b`` the profile is sampled from the right/bottom-most *pixel*
    # (column ``native_w - 1`` / row ``native_h - 1``) inward, so the distance to
    # the card edge is one pixel larger than the sample index.
    edge_shift = 1.0 if side in ("r", "b") else 0.0
    return float(ds[k] + 0.5 + delta + edge_shift), float(g1), glare


def _ransac_poly2(
    t: np.ndarray, y: np.ndarray, tol: float = _RANSAC_TOL, iters: int = _RANSAC_ITERS
) -> tuple[np.ndarray, np.ndarray]:
    """Degree-2 fit of ``y`` over ``t``; returns ``(coeffs, inlier_mask)``."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(t)
    if n < 3:
        c = np.array([0.0, 0.0, float(np.mean(y))]) if n else np.array([0.0, 0.0, 0.0])
        return c, np.ones(n, dtype=bool)

    rng = np.random.default_rng(0)
    best_mask = None
    best_count = -1
    for _ in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        try:
            c = np.polyfit(t[idx], y[idx], 2)
        except (np.linalg.LinAlgError, ValueError):
            continue
        resid = np.abs(np.polyval(c, t) - y)
        mask = resid < tol
        if int(mask.sum()) > best_count:
            best_count = int(mask.sum())
            best_mask = mask

    if best_mask is None or int(best_mask.sum()) < 3:
        best_mask = np.ones(n, dtype=bool)
    c = np.polyfit(t[best_mask], y[best_mask], 2)
    return c, best_mask


def _measure_side(
    lab: np.ndarray,
    side: str,
    scanlines: np.ndarray,
    band_lo: float,
    band_hi: float,
    margin: int,
    native_w: int,
    native_h: int,
    glare_l: float = _GLARE_L_MIN,
) -> tuple[float, float]:
    """Mean frame-edge offset (native px) and inlier fraction for one side."""
    steps = [
        _step_profile(
            lab, side, float(s), band_lo, band_hi, margin, native_w, native_h, glare_l
        )
        for s in scanlines
    ]
    offsets = np.array(
        [pos for pos, _, glare in steps if not glare], dtype=np.float64
    )
    if offsets.size < 3:
        return float(band_lo), 0.0
    t = np.linspace(-1.0, 1.0, offsets.size)
    coeffs, mask = _ransac_poly2(t, offsets)
    mean_off = float(np.mean(np.polyval(coeffs, t)))
    return mean_off, float(mask.mean())


def _measure_centering_line_search(
    lab: np.ndarray,
    margin: int,
    native_w: int,
    native_h: int,
    frame_px: tuple[float, float, float, float],
    glare_ls: dict[str, float],
) -> tuple[tuple[float, float, float, float] | None, float]:
    """The shared centering line search: ``(borders_mm, min_inlier_frac)``.

    ``frame_px`` is the nominal (L, R, T, B) frame position in native pixels and
    ``glare_ls`` the per-side glare L threshold. ``borders_mm`` is ``None`` when
    the frame is degenerate or any side's inlier fraction is too low.
    """
    fl, fr, ft, fb = frame_px

    # A side with no nominal border makes its search band degenerate.
    if min(fl, fr, ft, fb) <= 0.0:
        return None, 0.0

    results: dict[str, tuple[float, float]] = {}
    for side, fp, span in (
        ("l", fl, (margin + ft, margin + native_h - fb)),
        ("r", fr, (margin + ft, margin + native_h - fb)),
        ("t", ft, (margin + fl, margin + native_w - fr)),
        ("b", fb, (margin + fl, margin + native_w - fr)),
    ):
        lo, hi = span
        n = min(_MAX_SCANLINES, max(10, int(hi - lo)))
        scanlines = np.linspace(lo, hi, n)
        band_lo, band_hi = _search_band(fp)
        results[side] = _measure_side(
            lab,
            side,
            scanlines,
            band_lo,
            band_hi,
            margin,
            native_w,
            native_h,
            glare_l=glare_ls[side],
        )

    min_frac = min(frac for _, frac in results.values())
    if min_frac < _INLIER_FRAC_MIN:
        return None, min_frac

    l, r = results["l"][0], results["r"][0]
    t, b = results["t"][0], results["b"][0]
    ppm = native_h / 88.0
    borders_mm = (l / ppm, r / ppm, t / ppm, b / ppm)
    return borders_mm, min_frac


def _measure_centering(
    lab: np.ndarray,
    margin: int,
    native_w: int,
    native_h: int,
    pristine: PristineRef,
) -> tuple[tuple[float, float, float, float] | None, bool, str | None]:
    """``(borders_mm, measurable, reason)``; borders are (L, R, T, B) in mm."""
    frame_px = _frame_px(pristine, native_w, native_h)
    glare_ls = {
        "l": _GLARE_L_MIN,
        "r": _GLARE_L_MIN,
        "t": _GLARE_L_MIN,
        "b": _GLARE_L_MIN,
    }
    borders_mm, _ = _measure_centering_line_search(
        lab, margin, native_w, native_h, frame_px, glare_ls
    )
    if borders_mm is None:
        return None, False, "frame_occluded"
    return borders_mm, True, None


def _side_border_l(
    lab: np.ndarray,
    side: str,
    scanlines: np.ndarray,
    band_lo: float,
    border_hi: float,
    margin: int,
    native_w: int,
    native_h: int,
) -> float:
    """Median LAB L of the border samples across one side's scanlines.

    Samples are the profile values at distances ``[band_lo, border_hi]`` from the
    card edge (``border_hi`` is half the nominal border, so they stay inside the
    printed frame rather than on its art edge).
    """
    samples: list[np.ndarray] = []
    for s in scanlines:
        ds, prof = _band_profile(
            lab, side, float(s), band_lo, border_hi, margin, native_w, native_h
        )
        mask = (ds >= band_lo) & (ds <= border_hi)
        if mask.any():
            samples.append(prof[mask, 0])
    if not samples:
        return 0.0
    return float(np.median(np.concatenate(samples)))


def centering_edge_detail(
    img: np.ndarray,
    reg: Registration,
    frame_mm: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float] | None, str | None, float]:
    """The existing centering line search, with a supplied frame and repaired glare.

    Returns ``(borders_mm, reason, min_inlier_frac)``. The frame position comes
    from ``frame_mm`` (not a pristine reference), and each side's glare threshold
    is ``max(250, side border L + 20)`` so a bright printed border is not mistaken
    for glare.
    """
    if reg.quad is None or reg.native_w is None or reg.native_h is None:
        return None, "frame_occluded", 0.0

    warped, margin = _native_warp(img, reg)
    native_w, native_h = reg.native_w, reg.native_h
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)

    frame_px = _frame_px_from_mm(frame_mm, native_w, native_h)
    fl, fr, ft, fb = frame_px

    glare_ls: dict[str, float] = {}
    for side, fp, span in (
        ("l", fl, (margin + ft, margin + native_h - fb)),
        ("r", fr, (margin + ft, margin + native_h - fb)),
        ("t", ft, (margin + fl, margin + native_w - fr)),
        ("b", fb, (margin + fl, margin + native_w - fr)),
    ):
        lo, hi = span
        n = min(_MAX_SCANLINES, max(10, int(hi - lo)))
        scanlines = np.linspace(lo, hi, n)
        band_lo, _ = _search_band(fp)
        border_l = _side_border_l(
            lab, side, scanlines, band_lo, 0.5 * fp, margin, native_w, native_h
        )
        glare_ls[side] = max(_GLARE_L_MIN, border_l + 20.0)

    borders_mm, min_frac = _measure_centering_line_search(
        lab, margin, native_w, native_h, frame_px, glare_ls
    )
    if borders_mm is None:
        return None, "frame_occluded", min_frac
    return borders_mm, None, min_frac


def centering_scanline_diagnostics(
    lab: np.ndarray,
    margin: int,
    native_w: int,
    native_h: int,
    pristine: PristineRef,
) -> dict[str, dict]:
    """Per-scanline centering diagnostics for the audit page.

    One entry per side (``l``, ``r``, ``t``, ``b``) with the search band, the
    nominal frame position, the scanline positions (native-warp coordinates) and,
    for each scanline, the chosen step's distance from the card edge (native px)
    and its gradient strength. This mirrors ``_measure_centering`` exactly but
    keeps the per-scanline evidence instead of folding it into a RANSAC fit.
    """
    fl, fr, ft, fb = _frame_px(pristine, native_w, native_h)
    out: dict[str, dict] = {}
    for side, fp, span in (
        ("l", fl, (margin + ft, margin + native_h - fb)),
        ("r", fr, (margin + ft, margin + native_h - fb)),
        ("t", ft, (margin + fl, margin + native_w - fr)),
        ("b", fb, (margin + fl, margin + native_w - fr)),
    ):
        lo, hi = span
        n = min(_MAX_SCANLINES, max(10, int(hi - lo)))
        scanlines = np.linspace(lo, hi, n)
        band_lo, band_hi = _search_band(fp)
        steps = [
            _step_profile(lab, side, float(s), band_lo, band_hi, margin, native_w, native_h)
            for s in scanlines
        ]
        offsets = np.array([pos for pos, _, _ in steps], dtype=np.float64)
        strengths = np.array([strength for _, strength, _ in steps], dtype=np.float64)
        glare = np.array([g for _, _, g in steps], dtype=bool)
        out[side] = {
            "frame_px": float(fp),
            "band_lo": float(band_lo),
            "band_hi": float(band_hi),
            "scanlines": scanlines,
            "offsets": offsets,
            "strengths": strengths,
            "glare": glare,
        }
    return out


# ---------------------------------------------------------------------------
# Silhouette
# ---------------------------------------------------------------------------

def _rounded_rect_signed_distance(
    pts: np.ndarray, cx: float, cy: float, hw: float, hh: float, r: float
) -> np.ndarray:
    """Signed distance (negative inside) from points to a rounded rectangle."""
    dx = np.abs(pts[:, 0] - cx) - (hw - r)
    dy = np.abs(pts[:, 1] - cy) - (hh - r)
    outside = np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2) - r
    inside = np.maximum(dx, dy)
    return np.where((dx > 0.0) | (dy > 0.0), outside, inside)


def _outline_dev(
    warped: np.ndarray,
    margin: int,
    native_w: int,
    native_h: int,
    corner_radius_px: float,
) -> tuple[np.ndarray, float]:
    """``(outline_dev N x 3, silhouette_dev_px)``; coordinates in native-warp px."""
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]

    ring = max(2, int(round(0.5 * margin)))
    bg = np.median(
        np.concatenate(
            [
                lab[:ring].reshape(-1, 3),
                lab[h - ring:].reshape(-1, 3),
                lab[:, :ring].reshape(-1, 3),
                lab[:, w - ring:].reshape(-1, 3),
            ],
            axis=0,
        ),
        axis=0,
    )

    de = np.sqrt(np.sum((lab - bg) ** 2, axis=2))
    mask = (de > _FG_DE).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 3), np.float32), 0.0

    cnt = max(contours, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(np.float32)

    cx = margin + native_w / 2.0
    cy = margin + native_h / 2.0
    dist = _rounded_rect_signed_distance(
        pts, cx, cy, native_w / 2.0, native_h / 2.0, corner_radius_px
    )
    smoothed = median_filter(dist, size=_SILHOUETTE_MEDIAN, mode="nearest")
    dev_px = float(np.max(np.abs(smoothed))) if smoothed.size else 0.0

    outline = np.column_stack([pts[:, 0], pts[:, 1], dist.astype(np.float32)])
    return outline, dev_px


# ---------------------------------------------------------------------------
# Whitening and colour cast
# ---------------------------------------------------------------------------

def _band_slices(
    margin: int,
    native_w: int,
    native_h: int,
    fl: float,
    fr: float,
    ft: float,
    fb: float,
    is_back: bool,
) -> dict[str, tuple[slice, slice]]:
    """``(rows, cols)`` slices of the border band for each side in the native warp."""
    if is_back:
        bl = max(1, int(round(BACK_BAND_FRAC * native_w)))
        bt = max(1, int(round(BACK_BAND_FRAC * native_h)))
        fl = fr = bl
        ft = fb = bt
    e = margin
    return {
        "l": (slice(e, e + native_h), slice(e, e + int(round(fl)))),
        "r": (slice(e, e + native_h), slice(e + native_w - int(round(fr)), e + native_w)),
        "t": (slice(e, e + int(round(ft))), slice(e, e + native_w)),
        "b": (slice(e + native_h - int(round(fb)), e + native_h), slice(e, e + native_w)),
    }


def _whiten_frac(band_lab: np.ndarray) -> tuple[float, np.ndarray]:
    """Fraction of band pixels lighter and no more saturated than the band median."""
    if band_lab.shape[0] == 0:
        return 0.0, np.zeros(0, dtype=bool)
    band_lab = band_lab.reshape(-1, 3).astype(np.float32)
    L = band_lab[:, 0]
    chroma = np.sqrt((band_lab[:, 1] - 128.0) ** 2 + (band_lab[:, 2] - 128.0) ** 2)

    med_l = float(np.median(L))
    mad_l = float(np.median(np.abs(L - med_l)))
    med_c = float(np.median(chroma))
    mad_c = float(np.median(np.abs(chroma - med_c)))

    light = L > med_l + _WHITEN_K * mad_l
    # ``<=`` keeps the chroma guard vacuous for an achromatic band (MAD == 0):
    # on a neutral grey border every pixel is already at minimum chroma, so
    # lightness alone distinguishes a white mark (the synthetic whitening case).
    desat = chroma <= med_c - _WHITEN_K * mad_c
    return float(np.mean(light & desat)), (light & desat)


def _measure_whitening(
    lab: np.ndarray,
    margin: int,
    native_w: int,
    native_h: int,
    pristine: PristineRef | None,
    is_back: bool,
) -> tuple[dict[str, float] | None, np.ndarray | None, float | None, tuple[int, int, int, int] | None]:
    border_kind = pristine.border_kind if pristine is not None else "none"
    mask = np.zeros((lab.shape[0], lab.shape[1]), dtype=bool)

    if border_kind != "plain":
        return None, None, None, None

    if pristine is None or pristine.frame_frac is None:
        return None, None, None, None

    fl, fr, ft, fb = _frame_px(pristine, native_w, native_h)
    slices = _band_slices(margin, native_w, native_h, fl, fr, ft, fb, is_back)

    # The exact band widths ``_band_slices`` used (a back overrides them with the
    # outer 2.5 % band), so the whitening mask and its band stay in lockstep.
    if is_back:
        bl = max(1, int(round(BACK_BAND_FRAC * native_w)))
        bt = max(1, int(round(BACK_BAND_FRAC * native_h)))
        band = (bl, bl, bt, bt)
    else:
        band = (int(round(fl)), int(round(fr)), int(round(ft)), int(round(fb)))

    whitening: dict[str, float] = {}
    combined_lab: list[np.ndarray] = []
    for side, (rs, cs) in slices.items():
        band_lab = lab[rs, cs]
        frac, wmask = _whiten_frac(band_lab)
        whitening[side] = frac
        mask[rs, cs] = wmask.reshape(band_lab.shape[0], band_lab.shape[1])
        combined_lab.append(band_lab.reshape(-1, 3))

    combined = np.concatenate(combined_lab, axis=0)
    if combined.shape[0] == 0:
        color_cast = None
    elif pristine.border_lab is None:
        color_cast = None
    else:
        med = np.median(combined, axis=0)
        color_cast = float(np.sqrt(np.sum((med - np.array(pristine.border_lab)) ** 2)))

    return whitening, mask, color_cast, band


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def measure_photo(
    img: np.ndarray,
    reg: Registration,
    pristine: PristineRef | None,
    settings: Settings,
) -> Measurement:
    border_kind = pristine.border_kind if pristine is not None else "none"
    corner_radius_mm = pristine.corner_radius_mm if pristine is not None else 3.0

    if reg.quad is None or reg.native_w is None or reg.native_h is None:
        return Measurement(
            0.0, None, None, False, None, None, 0.0, border_kind,
            None, None, None, None, np.zeros((0, 3), np.float32),
        )

    ppm = px_per_mm(reg.quad)
    warped, margin = _native_warp(img, reg)
    native_w, native_h = reg.native_w, reg.native_h
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Centering
    borders_mm, measurable, reason = None, False, None
    centering_lr = centering_tb = None
    if reg.is_back is True:
        reason = "is_back"
    elif ppm < settings.px_per_mm_min:
        reason = "low_resolution"
    elif pristine is None or pristine.frame_frac is None:
        reason = "no_frame"
    else:
        borders_mm, measurable, reason = _measure_centering(
            lab, margin, native_w, native_h, pristine
        )
        if measurable and borders_mm is not None:
            l, r, t, b = borders_mm
            centering_lr = l / (l + r)
            centering_tb = t / (t + b)

    # Silhouette
    outline, dev_px = _outline_dev(
        warped, margin, native_w, native_h, corner_radius_mm * ppm
    )
    outline_dev = np.column_stack(
        [outline[:, 0], outline[:, 1], outline[:, 2] / ppm]
    ).astype(np.float32)
    silhouette_dev_mm = dev_px / ppm

    # Whitening and colour cast (plain borders only)
    whitening, whitening_mask, color_cast, whitening_band = _measure_whitening(
        lab, margin, native_w, native_h, pristine, reg.is_back is True
    )

    return Measurement(
        px_per_mm=ppm,
        centering_lr=centering_lr,
        centering_tb=centering_tb,
        centering_measurable=measurable,
        centering_reason=reason,
        borders_mm=borders_mm,
        silhouette_dev_mm=silhouette_dev_mm,
        border_kind=border_kind,
        whitening=whitening,
        color_cast=color_cast,
        whitening_mask=whitening_mask,
        whitening_band=whitening_band,
        outline_dev=outline_dev,
    )


def precision_check(n: int = 50, seed: int = 0) -> dict:
    """Synthetic centering check: render ``n`` scenes and compare ``centering_lr``.

    Borders 1.5-4.5 mm, angle +/- 12 deg, tilt 0-0.04, exactly the synthetic
    distribution the brief's tests use, through the same ``place`` /
    ``register_photo`` / ``measure_photo`` path the real pipeline takes.
    """
    from cardlab.pristine import from_image
    from cardlab.register import register_photo
    from cardlab.synth import place, render_card, to_asset

    s = Settings(_env_file=None)
    rng = np.random.default_rng(seed)
    errors: list[float] = []
    for _ in range(n):
        l = float(rng.uniform(1.5, 4.5))
        r = float(rng.uniform(1.5, 4.5))
        t = float(rng.uniform(1.5, 4.5))
        b = float(rng.uniform(1.5, 4.5))
        angle = float(rng.uniform(-12.0, 12.0))
        tilt = float(rng.uniform(0.0, 0.04))

        card = render_card(borders_mm=(l, r, t, b))
        ref = from_image(to_asset(card))
        scene = place(card, angle_deg=angle, tilt=tilt)
        reg = register_photo(scene.image, ref, "unknown", s)
        m = measure_photo(scene.image, reg, ref, s)
        if m.centering_measurable and m.centering_lr is not None:
            errors.append(abs(m.centering_lr - l / (l + r)))

    if errors:
        err = np.array(errors)
        return {
            "n": n,
            "mean_abs_err": float(err.mean()),
            "p95_abs_err": float(np.percentile(err, 95)),
        }
    return {"n": n, "mean_abs_err": float("inf"), "p95_abs_err": float("inf")}
