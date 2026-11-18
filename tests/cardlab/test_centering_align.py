import time
import numpy as np, pytest
from cardlab.centering import align_to_reference, borders_from_alignment, canon_warp, psa_ratio
from cardlab.pristine import from_image
from cardlab.synth import add_glare, place, render_card, render_miscut, to_asset

def _frame_mm(ref):  # the frame where it really sits on the canon (to_asset + 1 px trim move it to ~2.89 mm)
    f = ref.frame_frac; return (f[0] * 63, f[1] * 63, f[2] * 88, f[3] * 88)
_F, _B = from_image(to_asset(render_card())), from_image(to_asset(render_card(back=True)))
FRONT, F_FRAME = _F.canon_bgr, _frame_mm(_F)          # centred reference
BACK, B_FRAME = _B.canon_bgr, _frame_mm(_B)           # centred back

def _lr_tb(b): return b[0] / (b[0] + b[1]), b[2] / (b[2] + b[3])

def _run(card, ref=FRONT, frame=F_FRAME, image_fn=None, **place_kw):
    scene = place(card, **place_kw)
    img = image_fn(scene) if image_fn else scene.image
    a = align_to_reference(canon_warp(img, scene.quad), ref, frame)
    return a, borders_from_alignment(a, frame), scene.borders_mm

def test_render_miscut_records_true_borders():
    b = place(render_miscut((1.0, -0.5))).borders_mm
    assert np.allclose(b, (4.0, 2.0, 2.5, 3.5), atol=0.08)

@pytest.mark.parametrize("shift", [(0.0, 0.0), (1.2, -0.8), (-1.5, 1.5), (2.6, 0.0)])
def test_align_recovers_art_shift(shift):
    a, got, truth = _run(render_miscut(shift), angle_deg=7.0, tilt=0.02)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01
    assert a.confidence >= 0.9 and abs(a.scale - 1.0) <= 0.01

def test_glare_patch_does_not_move_the_result():
    def glare(scene):
        x0, y0 = scene.quad[0].astype(int)
        return add_glare(scene.image, (x0 - 10, y0 + 200, x0 + 60, y0 + 560))
    _, got, truth = _run(render_miscut((0.9, 0.4)), image_fn=glare, angle_deg=5.0)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_covered_art_still_measures():  # Review Focus 3: finger / sticker over ~15 % of the art
    def cover(scene):
        img = scene.image.copy(); x, y = scene.quad[0].astype(int)
        img[y + 500:y + 760, x + 150:x + 560] = (20, 20, 20); return img
    _, got, truth = _run(render_miscut((-0.7, 0.6)), image_fn=cover)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_skin_coloured_cover_still_measures():
    def cover(scene):
        img = scene.image.copy(); x, y = scene.quad[0].astype(int)
        img[y + 500:y + 760, x + 150:x + 560] = (120, 150, 200); return img
    _, got, truth = _run(render_miscut((-0.7, 0.6)), image_fn=cover)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_back_shift():
    _, got, truth = _run(render_miscut((0.8, -0.6), back=True), ref=BACK, frame=B_FRAME, angle_deg=-7.0)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_structurally_different_card_has_low_confidence():
    a, _, _ = _run(render_card(back=True), angle_deg=3.0)   # a back photo against a front reference
    assert a.confidence < 0.5

def test_psa_ratio():
    assert [psa_ratio(x) for x in (0.5, 0.57, 0.43, 0.554, 0.996)] == ["50/50", "57/43", "57/43", "55/45", "100/0"]

def test_alignment_is_fast():
    scene = place(render_miscut((0.5, 0.5)))
    t = time.perf_counter(); align_to_reference(canon_warp(scene.image, scene.quad), FRONT, F_FRAME)
    assert time.perf_counter() - t < 1.0
