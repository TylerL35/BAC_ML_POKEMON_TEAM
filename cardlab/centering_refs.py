"""Centering references (stage 3, piece 2): the set-wide nominal frame and the back image.

A card's border is where its printed frame sits. Measuring it on one reference is
unreliable on real assets (dome shading, blurry frame edges), so the frame used for
every photo is the *set-wide* nominal frame: each reference's four sides are located
with ``strongest_step_mm`` and the per-side median across the set is taken, then made
symmetric (L = R, T = B) because a printed frame is nominally symmetric.

Backs have no pristine asset (the corpus only stores fronts), so a back reference
image is built from the registered back photos themselves: orient them, take their
pixel-wise median, measure the frame on that median, and median the per-photo images
once each is warped onto that frame. The arithmetic median keeps sharp art at the
population's median position.

``strongest_step_mm`` is deliberately *not* part of the alignment path: it exists to
build these two references and is never called from ``align_to_reference``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cardlab.centering import align_to_reference
from cardlab.config import Settings
from cardlab.geometry import CARD_H_MM, CARD_W_MM
from cardlab.pristine import CANON_H, CANON_W

__all__ = [
    "CenteringRefs",
    "build_back_reference",
    "load_centering_refs",
    "nominal_frame",
    "save_centering_refs",
    "strongest_step_mm",
]

Side = str
Frame = tuple[float, float, float, float]

#: fraction of the side kept for the profile: the middle 60 %, away from the corners.
_MIDDLE_FRAC = 0.2
#: alignment confidence below which a back photo is left out of the back reference.
_MIN_BACK_CONFIDENCE = 0.5


def _lab_profile(canon: np.ndarray, side: str) -> tuple[np.ndarray, float]:
    """Mean LAB per inward step along one side's middle 60 %, and mm per step.

    ``profile[d]`` is the mean LAB at distance ``d`` steps from that side's card
    edge: the left side walks left to right, the right side right to left, the top
    side top to bottom and the bottom side bottom to top.
    """
    img = np.asarray(canon)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("canon must be a 3-channel BGR image")
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    r0, r1 = int(round(_MIDDLE_FRAC * h)), int(round((1.0 - _MIDDLE_FRAC) * h))
    c0, c1 = int(round(_MIDDLE_FRAC * w)), int(round((1.0 - _MIDDLE_FRAC) * w))
    if side == "l":
        return lab[r0:r1, :].mean(axis=0), CARD_W_MM / w
    if side == "r":
        return lab[r0:r1, :].mean(axis=0)[::-1], CARD_W_MM / w
    if side == "t":
        return lab[:, c0:c1].mean(axis=1), CARD_H_MM / h
    if side == "b":
        return lab[:, c0:c1].mean(axis=1)[::-1], CARD_H_MM / h
    raise ValueError(f"side must be one of l, r, t, b: {side!r}")


def strongest_step_mm(
    canon: np.ndarray,
    side: str,
    search_mm: tuple[float, float],
) -> tuple[float, float]:
    """The frame edge on one side: ``(position_mm, strength)``.

    The LAB profile's largest delta-E between consecutive inward samples inside
    ``search_mm`` is the border -> art step; its position is the midpoint between
    those two samples, in mm from the card edge. ``strength`` is that delta-E, so a
    side with no frame inside the window reports a low value.
    """
    profile, mm_per_step = _lab_profile(canon, side)
    if len(profile) < 2:
        return (float(search_mm[0]), 0.0)
    delta = np.linalg.norm(np.diff(profile, axis=0), axis=1)

    # Samples sit at their pixel centres: step centre = (index + 0.5) * mm_per_step.
    centres = (np.arange(len(delta), dtype=np.float64) + 1.0) * mm_per_step
    lo, hi = sorted(float(v) for v in search_mm)
    inside = np.flatnonzero((centres >= lo) & (centres <= hi))
    if inside.size == 0:
        return (0.5 * (lo + hi), 0.0)
    best = int(inside[int(np.argmax(delta[inside]))])
    return (float(centres[best]), float(delta[best]))


def _symmetric(frame: Frame) -> Frame:
    """L = R = mean(L, R) and T = B = mean(T, B)."""
    lr = 0.5 * (float(frame[0]) + float(frame[1]))
    tb = 0.5 * (float(frame[2]) + float(frame[3]))
    return (lr, lr, tb, tb)


def nominal_frame(
    canons: list[np.ndarray],
    search_mm: tuple[float, float] = (1.5, 3.5),
) -> tuple[Frame, Frame, list[Frame]]:
    """The set-wide nominal frame: ``(raw_medians, symmetric, per_reference)``.

    Each canon contributes its per-side ``strongest_step_mm`` position; the raw
    frame is the per-side median over the set, and the symmetric frame averages
    opposite raw sides.
    """
    if not canons:
        raise ValueError("nominal_frame needs at least one reference canon")
    per: list[Frame] = []
    for canon in canons:
        per.append(
            tuple(strongest_step_mm(canon, side, search_mm)[0] for side in "lrtb")
        )
    table = np.asarray(per, dtype=np.float64)
    raw: Frame = tuple(float(v) for v in np.median(table, axis=0))
    return raw, _symmetric(raw), per


def _pixel_median(images: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise median of equally sized uint8 images, back as uint8."""
    stack = np.stack([np.asarray(img, dtype=np.float32) for img in images], axis=0)
    return np.clip(np.median(stack, axis=0), 0, 255).astype(np.uint8)


def build_back_reference(
    back_canons: list[np.ndarray],
    search_mm: tuple[float, float] = (2.0, 7.0),
    stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, Frame, Frame]:
    """Build the back reference: ``(back_canon, back_frame_symmetric_mm, back_frame_raw_mm)``.

    ``back_canons`` must have the highest-resolution back first: it is the
    orientation anchor. Each canon is aligned as-is and rotated 180 degrees to the
    anchor and kept in the better orientation; the pixel-wise median of the
    oriented canons is the edge image the frame is measured on; every canon is then
    warped onto that frame and the median of the warped canons is the reference.
    Canons whose alignment confidence is below 0.5 are dropped. When ``stats`` is
    given, it receives ``n_input``, ``n_rotated``, ``n_dropped`` and ``n_used``.
    """
    if not back_canons:
        raise ValueError("build_back_reference needs at least one back canon")
    anchor = np.asarray(back_canons[0])
    anchor_frame: Frame = tuple(
        strongest_step_mm(anchor, side, search_mm)[0] for side in "lrtb"
    )

    oriented: list[np.ndarray] = []
    n_rotated = 0
    for canon in back_canons:
        canon = np.asarray(canon)
        as_is = align_to_reference(canon, anchor, anchor_frame)
        flipped_img = cv2.rotate(canon, cv2.ROTATE_180)
        flipped = align_to_reference(flipped_img, anchor, anchor_frame)
        if flipped.confidence > as_is.confidence:
            oriented.append(flipped_img)
            n_rotated += 1
        else:
            oriented.append(canon)

    edge_median = _pixel_median(oriented)
    raw: Frame = tuple(
        strongest_step_mm(edge_median, side, search_mm)[0] for side in "lrtb"
    )
    symmetric = _symmetric(raw)

    warped: list[np.ndarray] = []
    n_dropped = 0
    for canon in oriented:
        alignment = align_to_reference(canon, edge_median, symmetric)
        if alignment.confidence < _MIN_BACK_CONFIDENCE:
            n_dropped += 1
            continue
        warped.append(
            cv2.warpAffine(
                canon,
                alignment.affine,
                (CANON_W, CANON_H),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    if not warped:
        raise ValueError("no back canon survived alignment")

    if stats is not None:
        stats["n_input"] = len(back_canons)
        stats["n_rotated"] = n_rotated
        stats["n_dropped"] = n_dropped
        stats["n_used"] = len(warped)
    return _pixel_median(warped), symmetric, raw


@dataclass
class CenteringRefs:
    """The centering references: the set-wide front frame and the back image."""

    front_frame_mm: Frame
    front_frame_raw_mm: Frame
    back_canon: np.ndarray | None
    back_frame_mm: Frame | None
    back_frame_raw_mm: Frame | None
    report: dict = field(default_factory=dict)


def _frame_list(frame: Frame | None) -> list[float] | None:
    return None if frame is None else [float(v) for v in frame]


def _json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays and tuples into plain JSON-serialisable values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _read_image(path: Path) -> np.ndarray | None:
    """Read a BGR image without cv2.imread's non-ASCII path failure."""
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def save_centering_refs(refs: CenteringRefs, settings: Settings) -> None:
    """Write the references: ``centering_refs.json`` plus ``back_reference.png``."""
    json_path = settings.guard_write(settings.centering_refs_path)
    png_path = settings.guard_write(settings.back_reference_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    if refs.back_canon is not None:
        # The PNG lands before the JSON, so the JSON's presence means the pair is complete.
        png_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buffer = cv2.imencode(".png", np.asarray(refs.back_canon, dtype=np.uint8))
        if not ok:
            raise ValueError("could not encode the back reference as PNG")
        png_path.write_bytes(buffer.tobytes())

    payload = {
        "front_frame_mm": _frame_list(refs.front_frame_mm),
        "front_frame_raw_mm": _frame_list(refs.front_frame_raw_mm),
        "back_frame_mm": _frame_list(refs.back_frame_mm),
        "back_frame_raw_mm": _frame_list(refs.back_frame_raw_mm),
        "report": _json_safe(refs.report),
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_centering_refs(settings: Settings) -> CenteringRefs | None:
    """Load the saved references, or ``None`` when the JSON is absent."""
    json_path = settings.centering_refs_path
    if not json_path.exists():
        return None
    payload = json.loads(json_path.read_text())

    def frame(key: str) -> Frame | None:
        values = payload.get(key)
        return None if values is None else tuple(float(v) for v in values)

    back_frame = frame("back_frame_mm")
    back_canon = None
    if back_frame is not None:
        back_canon = _read_image(settings.back_reference_path)
        if back_canon is None:
            raise ValueError(f"back reference image is missing: {settings.back_reference_path}")

    front_frame = frame("front_frame_mm")
    front_frame_raw = frame("front_frame_raw_mm")
    if front_frame is None or front_frame_raw is None:
        raise ValueError(f"centering references are incomplete: {json_path}")

    return CenteringRefs(
        front_frame_mm=front_frame,
        front_frame_raw_mm=front_frame_raw,
        back_canon=back_canon,
        back_frame_mm=back_frame,
        back_frame_raw_mm=frame("back_frame_raw_mm"),
        report=dict(payload.get("report") or {}),
    )
