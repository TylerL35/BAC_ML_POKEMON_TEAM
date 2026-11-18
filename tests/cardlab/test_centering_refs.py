import cv2, numpy as np
from cardlab.centering import align_to_reference, borders_from_alignment, canon_warp
from cardlab.centering_refs import (CenteringRefs, build_back_reference, load_centering_refs,
                                    nominal_frame, save_centering_refs, strongest_step_mm)
from cardlab.config import Settings
from cardlab.pristine import CANON_H, CANON_W
from cardlab.synth import place, render_card, render_miscut

def _canon(card): return cv2.resize(card, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)

def test_strongest_step_finds_synthetic_border():
    c = _canon(render_card())
    for side in "lrtb":
        assert abs(strongest_step_mm(c, side, (1.5, 3.5))[0] - 3.0) <= 0.1

def test_nominal_frame_is_median_and_symmetric():
    canons = [_canon(render_card(art_seed=i)) for i in range(3)] + [_canon(render_card(borders_mm=(2.6, 3.4, 3, 3)))]
    raw, sym, per = nominal_frame(canons)
    assert len(per) == 4 and all(abs(v - 3.0) <= 0.1 for v in raw)
    assert sym[0] == sym[1] and sym[2] == sym[3]

def test_back_reference_from_shifted_and_flipped_backs():
    rng = np.random.default_rng(0); canons = []
    for i in range(25):
        scene = place(render_miscut(tuple(rng.uniform(-0.6, 0.6, 2)), back=True), angle_deg=float(rng.uniform(-8, 8)))
        c = canon_warp(scene.image, scene.quad)
        canons.append(cv2.rotate(c, cv2.ROTATE_180) if i % 2 else c)
    back, sym, raw = build_back_reference(canons)
    assert back.shape == (CANON_H, CANON_W, 3) and all(abs(v - 4.0) <= 0.15 for v in raw)
    scene = place(render_miscut((0.8, -0.6), back=True))
    b = borders_from_alignment(align_to_reference(canon_warp(scene.image, scene.quad), back, sym), sym)
    t = scene.borders_mm
    assert abs(b[0] / (b[0] + b[1]) - t[0] / (t[0] + t[1])) <= 0.015

def test_save_load_roundtrip(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    assert load_centering_refs(s) is None
    refs = CenteringRefs((3.0,) * 4, (3.0,) * 4, _canon(render_card(back=True)), (4.0,) * 4, (4.0,) * 4, {"n_backs": 25})
    save_centering_refs(refs, s); got = load_centering_refs(s)
    assert got.front_frame_mm == (3.0,) * 4 and got.back_canon.shape == (CANON_H, CANON_W, 3) and got.report["n_backs"] == 25
