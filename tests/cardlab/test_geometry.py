import numpy as np
from cardlab.geometry import native_size, order_quad, px_per_mm, quad_metrics, warp, warp_matrix
from tests.cardlab.synth import place, render_card


def test_metrics_of_a_true_card():
    s = place(render_card())
    m = quad_metrics(s.quad, s.image.shape)
    assert m.convex and m.aspect_error < 0.002 and m.max_angle_err_deg < 0.5
    assert abs(px_per_mm(s.quad) - 14.0) < 0.05 and native_size(s.quad) == (882, 1232)


def test_order_quad_and_warp_recover_the_card():
    card = render_card()
    s = place(card, angle_deg=12.0)
    q = order_quad(s.quad[[2, 0, 3, 1]])
    out = warp(s.image, warp_matrix(q, (882, 1232)), (882, 1232))
    assert out.shape[:2] == (1232, 882) and np.abs(out.astype(int) - card.astype(int)).mean() < 6
