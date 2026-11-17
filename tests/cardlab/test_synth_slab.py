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
    ppm = scene.px_per_mm

    yy, xx = np.mgrid[0:scene.image.shape[0], 0:scene.image.shape[1]]
    inward = np.minimum.reduce(
        [xx - hx0, hx1 - xx, yy - hy0, hy1 - yy]
    )

    # Opaque body band between the 2 px outer edge and the 3 mm ridge (rev 3 draws
    # the ridge at (170, 170, 175), so the old 20-60 px band would sample it).
    band = (inward >= 4) & (inward <= 20)
    assert band.any()
    body = np.array([205, 205, 210], dtype=np.int16)
    assert np.abs(scene.image[band].astype(np.int16) - body).max() <= 5

    # The dark well is a 1.5 mm ring around the card, so the card's edge is real.
    well_top = (
        (yy >= cy0 - 12) & (yy <= cy0 - 3)
        & (xx >= cx0 + 20) & (xx <= cx1 - 20)
    )
    well_bottom = (
        (yy >= cy1 + 3) & (yy <= cy1 + 12)
        & (xx >= cx0 + 20) & (xx <= cx1 - 20)
    )
    well_left = (
        (xx >= cx0 - 12) & (xx <= cx0 - 3)
        & (yy >= cy0 + 20) & (yy <= cy1 - 20)
    )
    well_right = (
        (xx >= cx1 + 3) & (xx <= cx1 + 12)
        & (yy >= cy0 + 20) & (yy <= cy1 - 20)
    )
    well_ring = well_top | well_bottom | well_left | well_right
    assert well_ring.any()
    well = np.array([90, 90, 95], dtype=np.int16)
    assert np.abs(scene.image[well_ring].astype(np.int16) - well).max() <= 5

    # The card's own border differs from both the well and the body: it is the
    # custom border colour drawn at the card's edge.
    card_border = (
        (yy >= cy0 + 2) & (yy <= cy0 + 8)
        & (xx >= cx0 + 20) & (xx <= cx1 - 20)
    )
    assert card_border.any()
    border = np.array([10, 200, 240], dtype=np.int16)
    assert np.abs(scene.image[card_border].astype(np.int16) - border).max() <= 5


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
