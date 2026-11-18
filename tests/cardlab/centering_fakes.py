"""Synthetic centering fixtures shared by the Task 3 tests.

``FRONT_REF`` is the centred synthetic front reference and ``REFS_SYN`` the
synthetic centering references: the front frame is ``FRONT_REF.frame_frac`` in mm
(about 2.89 mm, not 3 mm, because ``to_asset`` and the 1 px trim move it) and the
back canon is a direct ``cv2.resize`` of the rendered back with a 4 mm frame.
"""
from __future__ import annotations

import cv2

from cardlab.centering_refs import CenteringRefs
from cardlab.geometry import native_size
from cardlab.pristine import CANON_H, CANON_W, from_image
from cardlab.register import Registration
from cardlab.synth import render_card, to_asset


def _frame_mm(ref) -> tuple[float, float, float, float]:
    """A pristine frame fraction as its mm position on the 63 x 88 mm card."""
    f = ref.frame_frac
    return (f[0] * 63.0, f[1] * 63.0, f[2] * 88.0, f[3] * 88.0)


FRONT_REF = from_image(to_asset(render_card()))
_FRONT_FRAME = _frame_mm(FRONT_REF)
_BACK_CANON = cv2.resize(
    render_card(back=True), (CANON_W, CANON_H), interpolation=cv2.INTER_AREA
)

REFS_SYN = CenteringRefs(
    front_frame_mm=_FRONT_FRAME,
    front_frame_raw_mm=_FRONT_FRAME,
    back_canon=_BACK_CANON,
    back_frame_mm=(4.0, 4.0, 4.0, 4.0),
    back_frame_raw_mm=(4.0, 4.0, 4.0, 4.0),
    report={},
)


def reg_from_scene(scene, is_back: bool | None) -> Registration:
    """A registration carrying ``scene``'s quad and its native size."""
    native_w, native_h = native_size(scene.quad)
    return Registration(
        quad=scene.quad,
        native_w=native_w,
        native_h=native_h,
        warp=None,
        orientation=None,
        holder="none",
        is_back=is_back,
        identity_score=None,
        aspect_error=None,
        register_quality=1.0,
        register_reason=None,
        register_method="fake",
    )
