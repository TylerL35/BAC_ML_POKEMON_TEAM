# tests/cardlab/test_measure_stage2.py
import numpy as np
from cardlab.config import Settings
from cardlab.measure import measure_photo, precision_check
from cardlab.pristine import from_image
from cardlab.register import register_photo
from cardlab.synth import add_glare, place, place_camera, render_card, to_asset

S = Settings(_env_file=None, registration_rules="v2")
REF = from_image(to_asset(render_card()))


def _measure(scene_image):
    reg = register_photo(scene_image, REF, "unknown", S)
    return measure_photo(scene_image, reg, REF, S)


def test_off_centre_80_20_is_measured():
    m = _measure(place(render_card(borders_mm=(4.8, 1.2, 3.0, 3.0))).image)
    assert m.centering_measurable and abs(m.centering_lr - 0.8) <= 0.01


def test_glare_over_part_of_one_border_still_measures():
    scene = place(render_card(borders_mm=(2.5, 3.5, 3.0, 3.0)))
    x0, y0 = scene.quad[0].astype(int)
    m = _measure(add_glare(scene.image, (x0 - 10, y0 + 200, x0 + 60, y0 + 560)))
    assert m.centering_measurable and abs(m.centering_lr - 2.5 / 6.0) <= 0.01


def test_tilted_photo_still_measures():
    m = _measure(place_camera(render_card(borders_mm=(2.5, 3.5, 3.0, 3.0)), pitch_deg=25).image)
    assert m.centering_measurable and abs(m.centering_lr - 2.5 / 6.0) <= 0.01


def test_synthetic_precision_still_passes():
    assert precision_check(n=20, seed=0)["mean_abs_err"] <= 0.005
