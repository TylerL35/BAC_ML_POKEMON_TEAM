"""Centering by artwork alignment (stage 3, piece 1).

The alignment core: warp a registered photo's card to the 1024 x 1430 canon grid,
align its artwork to the card's reference image with phase correlation then ECC
(affine), and read the four borders (in mm) off the resulting transform using the
reference's frame. ``frame_mm`` is the reference's actual frame position (the frame
where it really sits on the canon); it is used exactly as given — centering never
measures or corrects a reference's own frame.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from cardlab import geometry, measure
from cardlab.pristine import CANON_H, CANON_W

__all__ = [
    "Alignment",
    "CTR_COLUMNS",
    "CenteringRefs",
    "CenteringResult",
    "align_to_reference",
    "borders_from_alignment",
    "canon_warp",
    "draw_centering_overlay",
    "measure_centering",
    "precision_check_align",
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

    # Glare occlusion mask for the first ECC input: bright glare (LAB L > 245)
    # is dilated so its blurred edges are ignored, and its grey values are
    # replaced with the median of the rest so they cannot bias the match.
    photo_half_bgr = cv2.resize(photo_canon, (w_h, h_h), interpolation=cv2.INTER_AREA)
    lab_l = cv2.cvtColor(photo_half_bgr, cv2.COLOR_BGR2LAB)[..., 0]
    glare = cv2.dilate(
        (lab_l > 245).astype(np.uint8), np.ones((7, 7), np.uint8)
    ).astype(bool)
    photo_work = photo_grey.copy()
    if glare.any() and not glare.all():
        photo_work[glare] = float(np.median(photo_grey[~glare]))
    ecc_mask = np.where(~glare, 255, 0).astype(np.uint8)

    # Art window on the reference (half res): inside the frame plus 2 % of each
    # dimension.
    x0 = (left / 63.0 + 0.02) * w_h
    x1 = (1.0 - right / 63.0 - 0.02) * w_h
    y0 = (top / 88.0 + 0.02) * h_h
    y1 = (1.0 - bottom / 88.0 - 0.02) * h_h
    x0i, x1i = int(round(x0)), int(round(x1))
    y0i, y1i = int(round(y0)), int(round(y1))

    ref_window = ref_grey[y0i:y1i, x0i:x1i]
    photo_window = photo_work[y0i:y1i, x0i:x1i]

    # Coarse translational estimate from phase correlation.
    win_h, win_w = ref_window.shape
    hanning = np.outer(np.hanning(win_h), np.hanning(win_w)).astype(np.float32)
    shift, _ = cv2.phaseCorrelate(ref_window, photo_window, hanning)
    sx, sy = float(shift[0]), float(shift[1])

    # First fine affine refinement. The warp maps the reference-window's
    # coordinates (window-local, anchored at (x0i, y0i) in the half-res
    # reference) onto the half-res photo.
    warp = np.array(
        [[1.0, 0.0, x0i + sx], [0.0, 1.0, y0i + sy]], dtype=np.float32
    )
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        ret = cv2.findTransformECC(
            ref_window, photo_work, warp, cv2.MOTION_AFFINE, criteria, ecc_mask, 5
        )
    except cv2.error:
        return Alignment(np.eye(2, 3, dtype=np.float64), 0.0, 1.0)

    # cv2.findTransformECC returns (correlation, warp_matrix).
    correlation = float(ret[0])  # confidence is the first pass's ECC value
    first = np.asarray(ret[1], dtype=np.float64)
    final = first

    # Residual second pass: mask whatever the first alignment cannot explain,
    # then refine the affine again with those pixels excluded. The first affine
    # maps window-local -> photo coordinates, so WARP_INVERSE_MAP brings the
    # photo back into the window's frame.
    outlier_frac = 0.0
    photo_frame = photo_grey  # original grey values, before any masking
    warped_photo = cv2.warpAffine(
        photo_frame,
        first.astype(np.float32),
        (win_w, win_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    z_photo = (warped_photo - warped_photo.mean()) / (warped_photo.std() + 1e-6)
    z_ref = (ref_window - ref_window.mean()) / (ref_window.std() + 1e-6)
    residual = np.abs(z_photo - z_ref)
    mad = float(np.median(np.abs(residual - np.median(residual))))
    outlier = residual > (float(np.median(residual)) + 4.0 * 1.4826 * mad)
    outlier_frac = float(outlier.mean())

    if outlier_frac <= 0.30:
        # Warp the outlier mask forward onto the photo's coordinate frame and
        # combine it with the glare mask; masked pixels are set to the median of
        # the rest before the second ECC refinement.
        outlier_photo = cv2.warpAffine(
            outlier.astype(np.uint8),
            first.astype(np.float32),
            (w_h, h_h),
            flags=cv2.INTER_NEAREST,
        ).astype(bool)
        outlier_photo = cv2.dilate(
            outlier_photo.astype(np.uint8), np.ones((7, 7), np.uint8)
        ).astype(bool)
        occluded = glare | outlier_photo
        photo_work2 = photo_grey.copy()
        if occluded.any() and not occluded.all():
            photo_work2[occluded] = float(np.median(photo_grey[~occluded]))
        ecc_mask2 = np.where(~occluded, 255, 0).astype(np.uint8)
        second_warp = first.copy()
        try:
            ret2 = cv2.findTransformECC(
                ref_window,
                photo_work2,
                second_warp.astype(np.float32),
                cv2.MOTION_AFFINE,
                criteria,
                ecc_mask2,
                5,
            )
            final = np.asarray(ret2[1], dtype=np.float64)
        except cv2.error:
            pass  # keep the first affine

    # Fold into the full-res reference -> photo affine:
    #   p -> 2 * A * (p / 2 - (x0i, y0i))
    anchor = np.array([x0i, y0i], dtype=np.float64)
    m = final[:, :2]
    t = final[:, 2]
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


# ---------------------------------------------------------------------------
# Stage 3 piece 3: measure_centering, reasons, fallback and overlay.
# ---------------------------------------------------------------------------

CTR_COLUMNS = [
    "ctr_side",
    "ctr_lr",
    "ctr_tb",
    "ctr_borders_mm",
    "ctr_method",
    "ctr_confidence",
    "ctr_reason",
    "ctr_affine",
    "ctr_rot180",
    "ctr_ms",
]


@dataclass
class CenteringResult:
    """One photo's centering measurement (``ctr_*`` columns).

    ``side`` is ``"front"``, ``"back"``, or ``None`` when the photo is not
    registered; ``lr``/``tb`` are the (L/(L+R), T/(T+B)) fractions; ``reason`` is
    ``None`` only when measured.
    """

    side: str | None
    lr: float | None
    tb: float | None
    borders_mm: tuple[float, float, float, float] | None
    method: str | None
    confidence: float | None
    reason: str | None
    affine: np.ndarray | None
    rot180: bool
    ms: float

    def columns(self) -> dict:
        return {
            "ctr_side": self.side,
            "ctr_lr": self.lr,
            "ctr_tb": self.tb,
            "ctr_borders_mm": None
            if self.borders_mm is None
            else [float(v) for v in self.borders_mm],
            "ctr_method": self.method,
            "ctr_confidence": self.confidence,
            "ctr_reason": self.reason,
            "ctr_affine": None
            if self.affine is None
            else [float(v) for v in np.asarray(self.affine, dtype=np.float64).reshape(-1)],
            "ctr_rot180": self.rot180,
            "ctr_ms": self.ms,
        }


def _plausible_borders(
    borders_mm: tuple[float, float, float, float],
    frame_mm: tuple[float, float, float, float],
    settings,
) -> bool:
    """The measurement plausibility checks the align and edge paths share.

    Every border is a real distance (> 0.1 mm), every border sits within
    ``settings.centering_max_shift_mm`` of the reference's frame, and both ratios
    are fractions in [0, 1].
    """
    if len(borders_mm) != 4 or any(not np.isfinite(b) or b <= 0.1 for b in borders_mm):
        return False
    if any(
        abs(b - n) > settings.centering_max_shift_mm
        for b, n in zip(borders_mm, frame_mm)
    ):
        return False
    lr = borders_mm[0] / (borders_mm[0] + borders_mm[1])
    tb = borders_mm[2] / (borders_mm[2] + borders_mm[3])
    return 0.0 <= lr <= 1.0 and 0.0 <= tb <= 1.0


def _back_alignments(
    photo_canon: np.ndarray,
    ref_canon: np.ndarray,
    frame_mm: tuple[float, float, float, float],
) -> tuple[Alignment, Alignment]:
    """Align ``photo_canon`` to a back reference as-is and rotated 180 degrees.

    A back photo can arrive upside down, so both orientations are tried. The pair
    is ``(as_is, flipped)``; the caller picks the better one.
    """
    as_is = align_to_reference(photo_canon, ref_canon, frame_mm)
    flipped_img = cv2.rotate(photo_canon, cv2.ROTATE_180)
    return as_is, align_to_reference(flipped_img, ref_canon, frame_mm)


def _photo_is_a_back(photo_canon: np.ndarray, refs, align_min: float) -> bool:
    """True when the back reference explains ``photo_canon`` at ``align_min`` or better.

    The edge fallback's last guard: a card back registered as a front still has
    plausible printed borders, but the back reference matches it confidently in
    either orientation -- as-is or rotated 180 degrees, exactly as the back path of
    :func:`measure_centering` does.
    """
    if refs.back_canon is None or refs.back_frame_mm is None:
        return False
    as_is, flipped = _back_alignments(photo_canon, refs.back_canon, refs.back_frame_mm)
    return as_is.confidence >= align_min or flipped.confidence >= align_min


def measure_centering(
    img: np.ndarray,
    reg,
    card_ref,
    refs,
    settings,
) -> CenteringResult:
    """Measure one photo's centering, in the order the brief's steps 1-8 specify.

    ``reg`` is a :class:`~cardlab.register.Registration`, ``card_ref`` a
    :class:`~cardlab.pristine.PristineRef` (fronts only) and ``refs`` the
    :class:`~cardlab.centering_refs.CenteringRefs` (front frame plus back image).
    """
    t0 = time.perf_counter()

    def result(
        side=None,
        lr=None,
        tb=None,
        borders_mm=None,
        method=None,
        confidence=None,
        reason=None,
        affine=None,
        rot180=False,
    ) -> CenteringResult:
        return CenteringResult(
            side=side,
            lr=lr,
            tb=tb,
            borders_mm=borders_mm,
            method=method,
            confidence=confidence,
            reason=reason,
            affine=affine,
            rot180=rot180,
            ms=(time.perf_counter() - t0) * 1000.0,
        )

    # 1. Not registered at all.
    if reg.quad is None:
        return result(reason="not_registered")

    # 2. Too few pixels per mm for a reliable number.
    if geometry.px_per_mm(reg.quad) < settings.px_per_mm_min:
        return result(reason="low_resolution")

    # 3. Which side are we looking at?
    side = "back" if reg.is_back is True else "front"

    # 4. Do we have the reference material this side needs?
    if (
        refs is None
        or (side == "front" and card_ref is None)
        or (side == "back" and refs.back_canon is None)
    ):
        return result(side=side, reason="no_reference")

    # 5. Align the canon's artwork to the side's reference.
    photo_canon = canon_warp(img, reg.quad)
    if side == "front":
        ref_canon = card_ref.canon_bgr
        frame_mm = refs.front_frame_mm
        alignment = align_to_reference(photo_canon, ref_canon, frame_mm)
        rot180 = False
    else:
        ref_canon = refs.back_canon
        frame_mm = refs.back_frame_mm
        as_is, flipped = _back_alignments(photo_canon, ref_canon, frame_mm)
        if flipped.confidence > as_is.confidence:
            alignment, rot180 = flipped, True
        else:
            alignment, rot180 = as_is, False

    confidence = alignment.confidence
    align_min = settings.centering_align_min_by_holder.get(
        reg.holder, settings.centering_align_min
    )

    # 6-7. The alignment must be confident, plausible and inside the card.
    reason = None
    borders_mm = None
    if confidence < align_min:
        reason = "low_alignment"
    else:
        borders_mm = borders_from_alignment(alignment, frame_mm)
        if (
            abs(alignment.scale - 1.0) > settings.centering_max_scale_dev
            or not _plausible_borders(borders_mm, frame_mm, settings)
        ):
            reason = "implausible_shift"

    if reason is None and borders_mm is not None:
        lr = borders_mm[0] / (borders_mm[0] + borders_mm[1])
        tb = borders_mm[2] / (borders_mm[2] + borders_mm[3])
        return result(
            side=side,
            lr=lr,
            tb=tb,
            borders_mm=borders_mm,
            method="align",
            confidence=confidence,
            reason=None,
            affine=alignment.affine,
            rot180=rot180,
        )

    # 8. Fallback: the edge line search, only for a definite front photo. Its result
    # must clear the same plausibility checks as the align path, and the photo must
    # not be one the back reference explains confidently (a back labelled a front).
    if (
        reason in ("low_alignment", "implausible_shift")
        and settings.centering_fallback
        and reg.is_back is False
    ):
        edge_borders, _, min_inlier_frac = measure.centering_edge_detail(
            img, reg, refs.front_frame_mm
        )
        if edge_borders is not None:
            plausible = _plausible_borders(edge_borders, refs.front_frame_mm, settings)
            if plausible and not _photo_is_a_back(photo_canon, refs, align_min):
                lr = edge_borders[0] / (edge_borders[0] + edge_borders[1])
                tb = edge_borders[2] / (edge_borders[2] + edge_borders[3])
                return result(
                    side=side,
                    lr=lr,
                    tb=tb,
                    borders_mm=edge_borders,
                    method="edge",
                    confidence=min_inlier_frac,
                    reason=None,
                    affine=None,
                    rot180=False,
                )
            return result(
                side=side,
                reason="implausible_edge",
                confidence=min_inlier_frac,
                rot180=False,
            )

    return result(
        side=side,
        reason=reason,
        confidence=confidence,
        affine=None,
        rot180=rot180,
    )


def draw_centering_overlay(img: np.ndarray, reg, result: CenteringResult) -> np.ndarray:
    """Draw the card outline and the measured frame on the photo's canon.

    The canon is rotated 180 degrees when ``result.rot180`` is set, the frame lines
    are green for an alignment measurement and orange for an edge measurement, and
    the reason is drawn in red when the photo was not measured.
    """
    if reg.quad is None:
        canon = np.zeros((CANON_H, CANON_W, 3), np.uint8)
    else:
        canon = canon_warp(img, reg.quad)
    if result.rot180:
        canon = cv2.rotate(canon, cv2.ROTATE_180)
    canon = canon.copy()

    cv2.rectangle(canon, (0, 0), (CANON_W - 1, CANON_H - 1), (255, 255, 255), 2)

    if (
        result.borders_mm is not None
        and result.lr is not None
        and result.tb is not None
    ):
        left, right, top, bottom = (float(v) for v in result.borders_mm)
        x_left = int(round(left * CANON_W / 63.0))
        x_right = int(round(CANON_W - right * CANON_W / 63.0))
        y_top = int(round(top * CANON_H / 88.0))
        y_bottom = int(round(CANON_H - bottom * CANON_H / 88.0))
        color = (0, 255, 0) if result.method == "align" else (0, 165, 255)
        cv2.line(canon, (x_left, 0), (x_left, CANON_H - 1), color, 2)
        cv2.line(canon, (x_right, 0), (x_right, CANON_H - 1), color, 2)
        cv2.line(canon, (0, y_top), (CANON_W - 1, y_top), color, 2)
        cv2.line(canon, (0, y_bottom), (CANON_W - 1, y_bottom), color, 2)
        text = (
            f"L/R {psa_ratio(result.lr)}  T/B {psa_ratio(result.tb)}  "
            f"conf {result.confidence:.2f}"
        )
        cv2.putText(
            canon, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA
        )
    else:
        text = result.reason or "not_measured"
        cv2.putText(
            canon, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 0, 255), 2, cv2.LINE_AA,
        )

    return canon


def precision_check_align(n: int = 30, seed: int = 0) -> dict:
    """Synthetic end-to-end check of :func:`measure_centering`'s alignment path.

    Random art shifts within +/- 1.5 mm, angle +/- 12 degrees, tilt 0-0.04, glare on
    every second scene and a back on every third, through the same reference
    construction ``REFS_SYN`` uses. The error is the larger of the lr and tb errors.
    """
    from cardlab.centering_refs import CenteringRefs
    from cardlab.config import Settings
    from cardlab.pristine import from_image
    from cardlab.register import register_photo
    from cardlab.synth import add_glare, place, render_card, render_miscut, to_asset

    settings = Settings(_env_file=None)
    front_ref = from_image(to_asset(render_card()))
    f = front_ref.frame_frac
    front_frame = (f[0] * 63.0, f[1] * 63.0, f[2] * 88.0, f[3] * 88.0)
    back_canon = cv2.resize(
        render_card(back=True), (CANON_W, CANON_H), interpolation=cv2.INTER_AREA
    )
    refs = CenteringRefs(
        front_frame_mm=front_frame,
        front_frame_raw_mm=front_frame,
        back_canon=back_canon,
        back_frame_mm=(4.0, 4.0, 4.0, 4.0),
        back_frame_raw_mm=(4.0, 4.0, 4.0, 4.0),
        report={},
    )

    rng = np.random.default_rng(seed)
    errors: list[float] = []
    n_measured = 0
    for i in range(n):
        dx = float(rng.uniform(-1.5, 1.5))
        dy = float(rng.uniform(-1.5, 1.5))
        angle = float(rng.uniform(-12.0, 12.0))
        tilt = float(rng.uniform(0.0, 0.04))
        back = i % 3 == 2
        card = render_miscut((dx, dy), back=back)
        scene = place(card, angle_deg=angle, tilt=tilt)
        img = scene.image
        if i % 2 == 1:
            x0, y0 = scene.quad[0].astype(int)
            img = add_glare(img, (x0 - 10, y0 + 200, x0 + 60, y0 + 560))
        reg = register_photo(img, front_ref, "unknown", settings)
        r = measure_centering(img, reg, front_ref, refs, settings)
        if r.lr is not None and r.tb is not None:
            n_measured += 1
            truth = scene.borders_mm
            lr_truth = truth[0] / (truth[0] + truth[1])
            tb_truth = truth[2] / (truth[2] + truth[3])
            errors.append(max(abs(r.lr - lr_truth), abs(r.tb - tb_truth)))
        else:
            # An unmeasured scene is a failure, not a skipped sample: counting
            # it as infinite error keeps max/mean/p95 honest.
            errors.append(float("inf"))

    if errors:
        err = np.array(errors, dtype=np.float64)
        # Linear 95th percentile computed by hand: numpy's linear interpolation
        # produces NaN when the upper neighbour is +inf (inf - inf in its
        # numerically-stable branch), so interpolate ourselves instead.
        s = np.sort(err)
        pos = 0.95 * (len(s) - 1)
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo == hi:
            p95 = float(s[lo])
        else:
            t = pos - lo
            p95 = float(s[lo] * (1.0 - t) + s[hi] * t)
        return {
            "n": n,
            "n_measured": n_measured,
            "mean_abs_err": float(err.mean()),
            "p95_abs_err": p95,
            "max_abs_err": float(err.max()),
        }
    return {
        "n": n,
        "n_measured": n_measured,
        "mean_abs_err": float("inf"),
        "p95_abs_err": float("inf"),
        "max_abs_err": float("inf"),
    }


def __getattr__(name: str):
    # Lazily re-export CenteringRefs so cardlab.centering_refs stays importable on
    # its own. centering_refs imports align_to_reference from this module, so a
    # module-level import here would close the centering <-> centering_refs cycle
    # when centering_refs is imported first.
    if name == "CenteringRefs":
        from cardlab.centering_refs import CenteringRefs

        return CenteringRefs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
