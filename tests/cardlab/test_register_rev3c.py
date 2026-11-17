import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import register_photo
from cardlab.synth import place, render_card, to_asset

V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


def test_nan_grader_hint_is_not_slab_like():
    scene = place(CARD, angle_deg=4.0)
    r = register_photo(scene.image, REF, "unknown", V2, grader_hint=float("nan"))
    assert r.register_reason is None and r.holder == "none" and r.register_method == "rules"
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_graded_photo_falls_back_to_the_outline_path(monkeypatch):
    import cardlab.register as reg
    monkeypatch.setattr(reg, "find_card_direct", lambda img, s: (None, "no_card_quad"))
    scene = place(CARD, angle_deg=4.0)
    r = register_photo(scene.image, REF, "unknown", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 3.0


@pytest.mark.parametrize("holder", ["sleeve", "toploader"])
def test_sleeves_and_toploaders_with_nan_hint(holder):
    scene = place(CARD, angle_deg=4.0, holder=holder)
    r = register_photo(scene.image, REF, "unknown", V2, grader_hint=float("nan"))
    assert r.register_reason is None and r.holder == holder
