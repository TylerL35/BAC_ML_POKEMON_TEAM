"""Synthetic centering fixtures shared by the Task 3 tests.

``FRONT_REF`` is the centred synthetic front reference and ``REFS_SYN`` the
synthetic centering references: the front frame is ``FRONT_REF.frame_frac`` in mm
(about 2.89 mm, not 3 mm, because ``to_asset`` and the 1 px trim move it) and the
back canon is a direct ``cv2.resize`` of the rendered back with a 4 mm frame.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from cardlab.centering_refs import CenteringRefs, save_centering_refs
from cardlab.config import Settings
from cardlab.geometry import native_size
from cardlab.pristine import CANON_H, CANON_W, from_image
from cardlab.register import Registration
from cardlab.synth import place, render_card, render_miscut, to_asset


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


def write_tiny_corpus(tmp_path) -> Settings:
    """A tiny on-disk data root: one good photo, one ingest failure, one missing file.

    Writes the synthetic pristine reference (``pristine/sv01/001.webp``), ``REFS_SYN``
    through ``save_centering_refs``, the good photo and a 3-row ``measured.parquet``
    that carries its registration geometry (``quad_xy``) the way a real one does not,
    so ``recenter`` can be exercised without a full pipeline run.
    """
    settings = Settings(_env_file=None, data_root=tmp_path)
    (settings.pristine_dir / "sv01").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(settings.pristine_dir / "sv01" / "001.webp"), to_asset(render_card()))
    save_centering_refs(REFS_SYN, settings)

    settings.photos_dir.mkdir(parents=True, exist_ok=True)
    scene = place(render_miscut((1.0, -0.5)))
    good = settings.photos_dir / "good.png"
    cv2.imwrite(str(good), scene.image)
    missing = settings.photos_dir / "gone.png"

    quad = [float(v) for v in np.asarray(scene.quad, dtype=np.float64).reshape(-1)]
    native_w, native_h = native_size(scene.quad)
    common = {
        "card_id": "sv01-001",
        "card_set_id": "sv01",
        "card_local_id": "001",
        "quad_xy": quad,
        "native_w": native_w,
        "native_h": native_h,
        "is_back": False,
        "holder": "unknown",
        "register_quality": 1.0,
    }
    rows = [
        {"photo_id": "x:1:0", "local_path": str(good), "ingest_ok": True, "keep_me": 1},
        {"photo_id": "x:2:0", "local_path": str(good), "ingest_ok": False, "keep_me": 2},
        {"photo_id": "x:3:0", "local_path": str(missing), "ingest_ok": True, "keep_me": 3},
    ]
    settings.measured_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**common, **row} for row in rows]).to_parquet(
        settings.measured_path, index=False
    )
    return settings
