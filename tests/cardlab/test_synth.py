import numpy as np
from tests.cardlab.synth import place, render_card, to_asset


def test_card_has_true_aspect():
    card = render_card(height_px=1232)
    assert card.shape[:2] == (1232, 882)


def test_place_reports_the_cards_own_corners():
    s = place(render_card(), angle_deg=0.0)
    w = np.linalg.norm(s.quad[1] - s.quad[0]); h = np.linalg.norm(s.quad[3] - s.quad[0])
    assert abs(w - 882) < 1 and abs(h - 1232) < 1 and abs(s.px_per_mm - 14.0) < 0.01
    flipped = place(render_card(), angle_deg=180.0)
    assert flipped.quad[0][1] > flipped.quad[3][1]      # own top-left is now below own bottom-left


def test_holder_does_not_move_the_card_quad():
    a, b = place(render_card(), holder="none"), place(render_card(), holder="toploader")
    assert np.allclose(a.quad, b.quad) and b.holder == "toploader"


def test_asset_is_tcgdex_sized():
    assert to_asset(render_card()).shape[:2] == (825, 600)
