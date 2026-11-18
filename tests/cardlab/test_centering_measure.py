import subprocess, sys
from pathlib import Path

import cv2, numpy as np, pytest
import cardlab.centering as C
from cardlab.centering import CTR_COLUMNS, Alignment, draw_centering_overlay, measure_centering, precision_check_align
from cardlab.config import Settings
from cardlab.register import register_photo
from cardlab.synth import place, render_card, render_miscut
from tests.cardlab.centering_fakes import FRONT_REF, REFS_SYN, reg_from_scene

S = Settings(_env_file=None, registration_rules="v2")
NOFB = Settings(_env_file=None, registration_rules="v2", centering_fallback=False)
def _truth(b): return b[0] / (b[0] + b[1]), b[2] / (b[2] + b[3])

def test_front_end_to_end_through_registration():
    scene = place(render_miscut((1.0, 0.5)), angle_deg=6.0)
    reg = register_photo(scene.image, FRONT_REF, "unknown", S)
    r = measure_centering(scene.image, reg, FRONT_REF, REFS_SYN, S)
    lr, tb = _truth(scene.borders_mm)
    assert (r.side, r.method, r.reason) == ("front", "align", None)
    assert abs(r.lr - lr) <= 0.01 and abs(r.tb - tb) <= 0.01 and r.confidence >= S.centering_align_min

@pytest.mark.parametrize("flip", [False, True])
def test_back_upright_and_upside_down(flip):
    card = render_miscut((0.7, -0.5), back=True)
    t = place(card).borders_mm                                        # the card's own borders
    scene = place(cv2.rotate(card, cv2.ROTATE_180) if flip else card)
    r = measure_centering(scene.image, reg_from_scene(scene, True), None, REFS_SYN, S)
    assert r.side == "back" and r.rot180 is flip and abs(r.lr - t[0] / (t[0] + t[1])) <= 0.01

def test_reasons():
    scene = place(render_miscut((0.5, 0.5)))
    unreg = reg_from_scene(scene, False); unreg.quad = None
    assert measure_centering(scene.image, unreg, FRONT_REF, REFS_SYN, S).reason == "not_registered"
    small = place(render_miscut((0.5, 0.5), height_px=400))
    assert measure_centering(small.image, reg_from_scene(small, False), FRONT_REF, REFS_SYN, S).reason == "low_resolution"
    assert measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, None, S).reason == "no_reference"
    no_back = C.CenteringRefs(REFS_SYN.front_frame_mm, REFS_SYN.front_frame_raw_mm, None, None, None, {})
    assert measure_centering(scene.image, reg_from_scene(scene, True), None, no_back, S).reason == "no_reference"

def test_wrong_card_is_not_measured():
    scene = place(render_card(back=True))
    r = measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, NOFB)
    assert (r.reason, r.lr) == ("low_alignment", None)

def test_unknown_side_back_never_gets_a_front_number():  # Review Focus 2
    scene = place(render_card(back=True))
    r = measure_centering(scene.image, reg_from_scene(scene, None), FRONT_REF, REFS_SYN, S)  # fallback on
    assert (r.reason, r.lr, r.method) == ("low_alignment", None, None)

def test_implausible_shift(monkeypatch):
    big = Alignment(np.array([[1.0, 0, 60.0], [0, 1.0, 0]]), 0.99, 1.0)        # ~3.7 mm
    monkeypatch.setattr(C, "align_to_reference", lambda *a, **k: big)
    scene = place(render_miscut((0.0, 0.0)))
    assert measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, NOFB).reason == "implausible_shift"

def test_fallback_line_search_with_bright_border(monkeypatch):
    monkeypatch.setattr(C, "align_to_reference", lambda *a, **k: Alignment(np.eye(2, 3), 0.1, 1.0))
    scene = place(render_card(borders_mm=(2.5, 3.5, 3.0, 3.0), border_bgr=(252, 252, 252)))
    r = measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, S)
    assert r.method == "edge" and abs(r.lr - 2.5 / 6.0) <= 0.01 and 0.4 <= r.confidence <= 1.0

def test_sparkle_never_gives_a_wrong_number():  # Review Focus 1
    scene = place(render_miscut((0.6, -0.4))); img = scene.image.copy()
    rng = np.random.default_rng(1); ys, xs = np.nonzero(rng.random(img.shape[:2]) < 0.03); img[ys, xs] = 255
    r = measure_centering(img, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, NOFB)
    lr, _ = _truth(scene.borders_mm)
    assert r.reason == "low_alignment" or abs(r.lr - lr) <= 0.01

def test_quad_slightly_too_large_keeps_the_ratio():  # Review Focus 5
    scene = place(render_miscut((0.8, 0.0))); reg = reg_from_scene(scene, False)
    c = reg.quad.mean(axis=0); reg.quad = (c + (reg.quad - c) * 1.003).astype(np.float32)  # ~0.1 mm out
    r = measure_centering(scene.image, reg, FRONT_REF, REFS_SYN, S)
    assert abs(r.lr - _truth(scene.borders_mm)[0]) <= 0.01

def test_columns_and_overlay():
    scene = place(render_miscut((0.5, 0.5))); reg = reg_from_scene(scene, False)
    r = measure_centering(scene.image, reg, FRONT_REF, REFS_SYN, S); cols = r.columns()
    assert list(cols) == CTR_COLUMNS and len(cols["ctr_borders_mm"]) == 4 and len(cols["ctr_affine"]) == 6
    ov = draw_centering_overlay(scene.image, reg, r)
    assert ov.shape == (1430, 1024, 3) and ov.dtype == np.uint8
    none = measure_centering(scene.image, reg, FRONT_REF, None, S)
    assert none.columns()["ctr_borders_mm"] is None and draw_centering_overlay(scene.image, reg, none).shape == (1430, 1024, 3)

def test_synthetic_precision_meets_one_point():  # spec §6.1
    result = precision_check_align(n=30, seed=0)
    assert result["n_measured"] == result["n"]
    assert result["max_abs_err"] <= 0.01


def test_precision_check_counts_unmeasured_as_failure(monkeypatch):
    real = C.measure_centering
    calls = {"n": 0}

    def fake(img, reg, card_ref, refs, settings):
        calls["n"] += 1
        if calls["n"] == 1:
            return C.CenteringResult(
                side="front",
                lr=None,
                tb=None,
                borders_mm=None,
                method=None,
                confidence=None,
                reason="low_alignment",
                affine=None,
                rot180=False,
                ms=0.0,
            )
        return real(img, reg, card_ref, refs, settings)

    monkeypatch.setattr(C, "measure_centering", fake)
    result = precision_check_align(n=3, seed=0)
    assert result["n_measured"] == result["n"] - 1
    assert result["n_measured"] < result["n"]
    assert result["max_abs_err"] == float("inf")


def test_centering_refs_module_is_importable_on_its_own():
    # cardlab.centering_refs is a public module: importing it directly must work
    # without cardlab.centering having been imported first. The lazy CenteringRefs
    # re-export on cardlab.centering must not close the import cycle.
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-c", "import cardlab.centering_refs"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    import cardlab.centering_refs

    assert C.CenteringRefs is cardlab.centering_refs.CenteringRefs
