import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import find_card_quad, register_photo
from cardlab.synth import place, place_camera, render_card, to_asset

V1 = Settings(_env_file=None, registration_rules="v1")
V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


@pytest.mark.parametrize("pitch,yaw,f", [(30, 0, 1300), (25, 10, 1300)])
def test_tilted_card_fails_v1_and_registers_under_v2(pitch, yaw, f):
    scene = place_camera(CARD, pitch_deg=pitch, yaw_deg=yaw, focal_px=f)
    assert find_card_quad(scene.image, V1)[3] in {"aspect", "angle"}
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.holder == "none"
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_card_cut_off_by_the_photo_edge_is_refused():
    scene = place(CARD)
    x0 = int(scene.quad[:, 0].min()) + 40
    assert find_card_quad(np.ascontiguousarray(scene.image[:, x0:]), V2)[3] == "cut_off"


def test_plain_slab_shape_is_still_not_a_card():
    blank = np.full((1350, 810, 3), 200, np.uint8)
    scene = place(blank)
    assert find_card_quad(scene.image, V2)[3] == "aspect"


def test_v1_is_unchanged_on_a_flat_card():
    scene = place(CARD, angle_deg=7.0)
    a, b = find_card_quad(scene.image, V1), find_card_quad(scene.image, V2)
    assert a[3] is None and b[3] is None and np.abs(a[0] - b[0]).max() <= 0.5
