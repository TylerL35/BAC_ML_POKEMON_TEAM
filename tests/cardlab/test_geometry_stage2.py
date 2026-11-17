import pytest
from cardlab.geometry import true_aspect_error
from cardlab.synth import project_rect

CANVAS = (1600, 1600)


@pytest.mark.parametrize("pitch,yaw,roll,f", [
    (0, 0, 0, 1300), (25, 0, 0, 1300), (40, 0, 0, 1100), (0, 35, 0, 2600), (35, 10, 20, 1300), (40, -25, -30, 2000)])
def test_tilted_card_is_card_shaped(pitch, yaw, roll, f):
    assert true_aspect_error(project_rect(63, 88, pitch, yaw, roll, f, CANVAS), CANVAS) <= 0.02


def test_flat_slab_is_not_card_shaped_but_is_slab_shaped():
    q = project_rect(81, 135, 0, 0, 0, 1300, CANVAS)
    assert true_aspect_error(q, CANVAS) > 0.15
    assert true_aspect_error(q, CANVAS, target=81 / 135) <= 0.02


def test_landscape_card_counts():
    assert true_aspect_error(project_rect(63, 88, 10, 5, 90, 1300, CANVAS), CANVAS) <= 0.02
