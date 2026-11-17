import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.geometry import warp
from cardlab.pristine import from_image
from cardlab.register import register_photo
from tests.cardlab.synth import place, render_card, to_asset

S = Settings(_env_file=None)
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


@pytest.mark.parametrize("holder", ["sleeve", "toploader", "slab"])
def test_the_card_inside_a_holder_is_registered_not_the_holder(holder):
    scene = place(CARD, angle_deg=4.0, holder=holder)
    r = register_photo(scene.image, REF, "unknown", S)
    assert r.register_reason is None and r.holder == holder
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_bare_card_is_holder_none():
    r = register_photo(place(CARD).image, REF, "unknown", S)
    assert r.holder == "none" and r.register_quality >= 0.8 and r.identity_score >= 0.6


@pytest.mark.parametrize("angle", [90.0, 180.0, 270.0])
def test_rotated_photos_end_up_the_right_way_up(angle):
    scene = place(CARD, angle_deg=angle)
    r = register_photo(scene.image, REF, "unknown", S)
    assert r.orientation is not None and np.abs(r.quad - scene.quad).max() <= 2.0
    upright = warp(scene.image, r.warp, (r.native_w, r.native_h))
    assert np.abs(upright.astype(int) - CARD.astype(int)).mean() < 8


def test_holder_without_a_visible_card_is_not_measured():
    blank = np.zeros_like(CARD); blank[:] = (60, 90, 60)                      # same colour as the scene: invisible
    scene = place(blank, bg_bgr=(60, 90, 60), holder="toploader")
    r = register_photo(scene.image, None, "toploader", S)
    assert r.quad is None and r.register_reason == "holder_no_inner_quad" and r.register_quality == 0.0


def test_back_is_detected_and_has_no_identity():
    r = register_photo(place(render_card(back=True)).image, REF, "unknown", S)
    assert r.is_back is True and r.identity_score is None


def test_never_upscaled():
    scene = place(render_card(height_px=700), canvas=(1200, 1200))
    r = register_photo(scene.image, None, "unknown", S)
    assert r.native_h <= 702 and r.native_w <= 503          # within the corner tolerance, never a resample upward
