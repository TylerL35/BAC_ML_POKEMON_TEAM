import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import find_card_direct, register_photo
from cardlab.synth import place, place_in_slab, render_card, to_asset

V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


@pytest.mark.parametrize("pitch,roll", [(0, 0), (0, 6), (25, 0), (20, -8)])
def test_card_inside_an_opaque_slab_is_found(pitch, roll):
    scene = place_in_slab(CARD, pitch_deg=pitch, roll_deg=roll)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and r.holder == "slab"
    assert np.abs(r.quad - scene.quad).max() <= 4.0


def test_slab_filling_the_whole_photo_is_found():
    scene = place_in_slab(CARD, fill_frame=True)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 4.0


def test_slab_on_a_textured_background_is_found():
    scene = place_in_slab(CARD, roll_deg=5, bg_texture=True)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 4.0


def test_glare_on_the_plastic_is_not_taken_for_the_card_edge():
    scene = place_in_slab(CARD, glare=True)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 4.0


def test_the_well_is_not_taken_for_the_card():
    scene = place_in_slab(CARD)
    quad, reason = find_card_direct(scene.image, V2)
    assert reason is None and np.abs(quad - scene.quad).max() <= 4.0


def test_unknown_grader_still_finds_the_card_in_a_slab():
    scene = place_in_slab(CARD, roll_deg=4)
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.holder == "slab"


def test_empty_slab_is_refused():
    r = register_photo(place_in_slab(None).image, None, "slab", V2, grader_hint="PSA")
    assert r.quad is None and r.register_reason == "holder_no_inner_quad"


def test_three_slabs_in_one_photo_are_a_lot():
    a, b, c = (place_in_slab(CARD, canvas=(1800, 1800)).image for _ in range(3))
    strip = np.hstack([a, b, c])
    r = register_photo(strip, REF, "slab", V2, grader_hint="PSA")
    assert r.quad is None and r.register_reason == "multi_card"


@pytest.mark.parametrize("holder", ["sleeve", "toploader"])
def test_sleeves_and_toploaders_still_register_under_v2(holder):
    scene = place(CARD, angle_deg=4.0, holder=holder)
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.holder == holder and np.abs(r.quad - scene.quad).max() <= 3.0
