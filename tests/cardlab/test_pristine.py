from cardlab.pristine import from_image
from tests.cardlab.synth import render_card, to_asset


def test_frame_position_and_plain_border():
    ref = from_image(to_asset(render_card(borders_mm=(3.0, 3.0, 3.0, 3.0))))
    assert ref.canon_bgr.shape[:2] == (1430, 1024) and ref.border_kind == "plain"
    l, r, t, b = ref.frame_frac
    assert abs(l - 3 / 63) < 0.005 and abs(r - 3 / 63) < 0.005 and abs(t - 3 / 88) < 0.005 and abs(b - 3 / 88) < 0.005


def test_full_art_has_no_frame_and_foil_is_flagged():
    assert from_image(to_asset(render_card(full_art=True))).border_kind == "none"
    assert from_image(to_asset(render_card(full_art=True))).frame_frac is None
    assert from_image(to_asset(render_card(foil_border=True))).border_kind == "foil"
