"""Fix A: rules v2 falls back to the slice-1 (v1) path on rejection.

When v2 rejects a photo, registration now retries the v1 path and keeps a v1
success with ``register_method == "rules_v1"``. A photo both rule sets reject
keeps v2's own reason, and a plain v2 success stays ``register_method == "rules"``.
"""
import numpy as np

from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import find_card_quad, find_outer_quad, register_photo
from cardlab.synth import place, render_card, to_asset

V1 = Settings(_env_file=None, registration_rules="v1")
V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


def test_v2_cut_off_rejection_falls_back_to_v1():
    scene = place(CARD)
    x0 = int(scene.quad[:, 0].min()) + 40
    cropped = np.ascontiguousarray(scene.image[:, x0:])
    assert find_outer_quad(cropped, V2)[3] == "cut_off"
    r = register_photo(cropped, REF, "unknown", V2)
    assert r.register_reason is None
    assert r.register_method == "rules_v1"


def test_both_rules_reject_keeps_the_v2_reason():
    scene = place(CARD)
    # A deeper crop: v2 rejects as cut_off, while v1's own gates reject as aspect,
    # so the test can tell v2's reason apart from the v1 attempt's.
    x0 = int(scene.quad[:, 0].min()) + 300
    cropped = np.ascontiguousarray(scene.image[:, x0:])
    assert find_outer_quad(cropped, V2)[3] == "cut_off"
    assert find_card_quad(cropped, V1)[3] == "aspect"
    r = register_photo(cropped, REF, "unknown", V2)
    assert r.register_reason == "cut_off"


def test_v2_success_is_still_method_rules():
    scene = place(CARD, angle_deg=7.0)
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.register_method == "rules"
