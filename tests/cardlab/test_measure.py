import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.measure import measure_photo, precision_check
from cardlab.pristine import from_image
from cardlab.register import register_photo
from tests.cardlab.synth import nick_corner, place, render_card, to_asset, whiten_edge

S = Settings(_env_file=None)
REF = from_image(to_asset(render_card()))                      # nominal 3 mm borders


def _measure(card, ref=REF, **kw):
    scene = place(card, **kw)
    return measure_photo(scene.image, register_photo(scene.image, ref, "unknown", S), ref, S)


@pytest.mark.parametrize("l,r", [(3.0, 3.0), (2.5, 3.5), (4.5, 1.5)])       # 50/50, 42/58, 75/25
def test_centering_matches_truth_within_half_a_percent(l, r):
    m = _measure(render_card(borders_mm=(l, r, 3.0, 3.0)), angle_deg=5.0)
    assert m.centering_measurable and abs(m.centering_lr - l / (l + r)) <= 0.005
    assert abs(m.centering_tb - 0.5) <= 0.005 and abs(m.px_per_mm - 14.0) < 0.1


def test_precision_check_meets_the_design_target():
    out = precision_check(n=20, seed=0)
    assert out["n"] == 20 and out["mean_abs_err"] <= 0.005


def test_no_frame_means_no_number():
    full = render_card(full_art=True)
    m = _measure(full, ref=from_image(to_asset(full)))
    assert (m.centering_measurable, m.centering_lr, m.centering_reason) == (False, None, "no_frame")
    assert _measure(render_card(), ref=None).centering_reason == "no_frame"


def test_silhouette_sees_a_nicked_corner():
    assert _measure(render_card()).silhouette_dev_mm < 0.3
    assert 1.0 <= _measure(nick_corner(render_card(), "tl", 1.5)).silhouette_dev_mm <= 2.0


def test_whitening_is_per_side_and_skips_foil():
    m = _measure(whiten_edge(render_card(), "l", 0.3))
    assert m.whitening["l"] >= 0.2 and max(m.whitening[k] for k in "rtb") <= 0.05
    foil = render_card(foil_border=True)
    f = _measure(foil, ref=from_image(to_asset(foil)))
    assert f.border_kind == "foil" and f.whitening is None and f.color_cast is None
