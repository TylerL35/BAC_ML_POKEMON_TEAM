import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.geometry import order_quad, quad_metrics
from cardlab.register import find_card_quad, quality
from tests.cardlab.synth import place, render_card, two_cards

S = Settings(_env_file=None)


@pytest.mark.parametrize("angle,tilt", [(0.0, 0.0), (7.0, 0.0), (-11.0, 0.04)])
def test_corners_are_found_to_subpixel_scale(angle, tilt):
    scene = place(render_card(), angle_deg=angle, tilt=tilt)
    quad, residual, iou, reason = find_card_quad(scene.image, S)
    assert reason is None
    assert np.abs(quad - order_quad(scene.quad)).max() <= 1.5
    assert quality(residual, quad_metrics(quad, scene.image.shape), iou) >= 0.8


def test_two_cards_are_refused_not_guessed():
    quad, _, _, reason = find_card_quad(two_cards(), S)
    assert quad is None and reason == "multi_card"


def test_blank_image_has_no_foreground():
    quad, _, _, reason = find_card_quad(np.full((800, 800, 3), 200, np.uint8), S)
    assert quad is None and reason == "no_foreground"
