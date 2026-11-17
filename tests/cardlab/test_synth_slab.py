import numpy as np

from cardlab.config import Settings
from cardlab.geometry import true_aspect_error
from cardlab.synth import place_in_slab, render_card

CARD = render_card(art_seed=7)


def _rect(quad):
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    return q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()


def test_place_in_slab_reports_holder_and_card_insets():
    scene = place_in_slab(CARD)
    assert scene.holder == "slab"
    assert scene.holder_quad is not None
    assert true_aspect_error(scene.holder_quad, scene.image.shape[:2], target=0.60) <= 0.02

    hx0, hx1, hy0, hy1 = _rect(scene.holder_quad)
    cx0, cx1, cy0, cy1 = _rect(scene.quad)
    assert hx0 <= cx0 and cx1 <= hx1 and hy0 <= cy0 and cy1 <= hy1

    ppm = scene.px_per_mm
    assert abs((cx0 - hx0) - 9.0 * ppm) <= 2.0
    assert abs((hx1 - cx1) - 9.0 * ppm) <= 2.0
    assert abs((hy1 - cy1) - 13.0 * ppm) <= 2.0


def test_slab_is_opaque_outside_the_card():
    card = render_card(art_seed=11, border_bgr=(10, 200, 240))
    scene = place_in_slab(card)

    hx0, hx1, hy0, hy1 = _rect(scene.holder_quad)
    cx0, cx1, cy0, cy1 = _rect(scene.quad)

    yy, xx = np.mgrid[0:scene.image.shape[0], 0:scene.image.shape[1]]
    inward = np.minimum.reduce(
        [xx - hx0, hx1 - xx, yy - hy0, hy1 - yy]
    )
    band = (inward >= 20) & (inward <= 60)
    near_card = (
        (xx >= cx0 - 10) & (xx <= cx1 + 10) & (yy >= cy0 - 10) & (yy <= cy1 + 10)
    )
    band &= ~near_card
    # The label block (75 x 22 mm, 5 mm from the top) is a deliberate slab feature,
    # not card art bleeding through the plastic, so exclude it from the body check.
    ppm = scene.px_per_mm
    label = (
        (xx >= np.round(hx0 + 3.0 * ppm)) & (xx <= np.round(hx0 + 78.0 * ppm))
        & (yy >= np.round(hy0 + 5.0 * ppm)) & (yy <= np.round(hy0 + 27.0 * ppm))
    )
    band &= ~label
    assert band.any()

    pixels = scene.image[band]
    body = np.array([205, 205, 210], dtype=np.int16)
    assert np.abs(pixels.astype(np.int16) - body).max() <= 5


def test_glare_crosses_the_cards_right_edge():
    plain = place_in_slab(CARD)
    glare = place_in_slab(CARD, glare=True)

    q = np.asarray(glare.quad, dtype=np.float64).reshape(4, 2)
    mid = (q[1] + q[2]) / 2.0

    yy, xx = np.mgrid[0:glare.image.shape[0], 0:glare.image.shape[1]]
    near = np.sqrt((xx - mid[0]) ** 2 + (yy - mid[1]) ** 2) <= 15.0

    assert ((glare.image[near] >= 250).all(axis=1)).any()
    assert not ((plain.image[near] >= 250).all(axis=1)).any()


def test_slab_inner_defaults():
    s = Settings(_env_file=None)
    assert set(s.slab_inner) == {"PSA", "CGC", "BGS", "default"}
    for grader in ("PSA", "CGC", "BGS", "default"):
        assert set(s.slab_inner[grader]) == {
            "width_ratio", "side_inset", "top_inset", "bottom_inset",
        }
    psa = s.slab_inner["PSA"]
    assert psa["width_ratio"] == (0.70, 0.86)
    assert psa["side_inset"] == (0.03, 0.20)
    assert psa["top_inset"] == (0.10, 0.45)
    assert psa["bottom_inset"] == (0.03, 0.20)
