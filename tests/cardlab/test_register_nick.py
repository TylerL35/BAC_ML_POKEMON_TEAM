"""Rules-v2 coarse quad must not let a corner nick pull its corners inward."""
import numpy as np
import pytest

from cardlab.config import Settings
from cardlab.register import find_card_quad
from cardlab.synth import nick_corner, place, render_card

V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)


@pytest.mark.parametrize("corner", ["tl", "tr", "bl", "br"])
def test_v2_coarse_quad_ignores_a_corner_nick(corner):
    scene = place(nick_corner(CARD, corner, 1.5))
    quad, _, _, reason = find_card_quad(scene.image, V2)
    assert reason is None
    assert np.abs(quad - scene.quad).max() <= 3.0
