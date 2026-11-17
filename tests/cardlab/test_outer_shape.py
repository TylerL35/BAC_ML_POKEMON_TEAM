import numpy as np

from cardlab.config import Settings
from cardlab.register import find_card_quad, find_outer_quad
from cardlab.synth import place, place_camera, place_in_slab, render_card

V1 = Settings(_env_file=None, registration_rules="v1")
V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)


def test_bare_card_is_card_shaped_under_v2():
    for scene in (place(CARD), place_camera(CARD, pitch_deg=25)):
        quad, _, _, reason, shape = find_outer_quad(scene.image, V2)
        assert reason is None
        assert shape == "card"
        assert np.abs(quad - scene.quad).max() <= 3.0


def test_slab_outlines_are_admitted_as_slabs_under_v2():
    slab = place_in_slab(CARD)
    _, _, _, reason, shape = find_outer_quad(slab.image, V2)
    assert reason is None and shape == "slab"

    blank = place(np.full((1350, 810, 3), 200, np.uint8))
    _, _, _, reason2, shape2 = find_outer_quad(blank.image, V2)
    assert reason2 is None and shape2 == "slab"


def test_find_card_quad_still_rejects_the_slab_outline():
    blank = place(np.full((1350, 810, 3), 200, np.uint8))
    assert find_card_quad(blank.image, V2)[3] == "aspect"
    assert find_card_quad(blank.image, V1)[3] == "aspect"
