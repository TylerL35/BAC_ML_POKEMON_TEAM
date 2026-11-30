"""Task 2: synthetic scenes with real art, shards, pseudo-labels and backgrounds."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from cardlab.cornerdata import (
    HOLDERS,
    ArtPool,
    background_crops,
    pseudo_label_rows,
    read_shards,
    render_sample,
    write_shards,
)


def _red_card(height: int = 1430) -> np.ndarray:
    """A flat card whose 1-px outline survives ``pristine.from_image``'s trim."""
    h, w = height + 2, round(height * 63 / 88) + 2
    img = np.full((h, w, 3), 170, np.uint8)
    red = (0, 0, 255)
    img[1, 1:-1] = red
    img[-2, 1:-1] = red
    img[1:-1, 1] = red
    img[1:-1, -2] = red
    return img


@pytest.fixture
def pool_fixture(tmp_path):
    pristine = tmp_path / "pristine" / "sv01"
    pristine.mkdir(parents=True)
    cv2.imwrite(str(pristine / "001.webp"), _red_card())
    back = tmp_path / "pristine" / "back_reference.png"
    cv2.imwrite(str(back), np.full((1430, 1024, 3), (120, 90, 40), np.uint8))
    return ArtPool.from_dirs(tmp_path / "pristine", back)


def _point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom == 0.0:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def max_red_distance_to_quad(image: np.ndarray, quad: np.ndarray) -> float:
    """Largest distance from a red outline pixel to the quad's edges."""
    b, g, r = image[..., 0], image[..., 1], image[..., 2]
    ys, xs = np.where((r > 180) & (g < 60) & (b < 60))
    if len(xs) == 0:
        return float("inf")
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    best = np.full(len(points), np.inf)
    for i in range(4):
        best = np.minimum(best, _point_segment_distance(points, q[i], q[(i + 1) % 4]))
    return float(best.max())


def contains_card_colour(crop: np.ndarray) -> bool:
    b, g, r = crop[..., 0].astype(int), crop[..., 1].astype(int), crop[..., 2].astype(int)
    return bool(((r > 150) & (g < 110) & (b < 110)).any())


def test_render_quad_matches_card_corners(pool_fixture):
    s = render_sample(np.random.default_rng(3), pool_fixture, [])
    if s.n_cards == 1:
        assert max_red_distance_to_quad(s.image, s.quad) <= 3.0
    assert s.quad.shape == (4, 2)


def test_render_mix_and_flags(pool_fixture):
    xs = [render_sample(np.random.default_rng(i), pool_fixture, []) for i in range(400)]
    assert {x.holder for x in xs} == set(HOLDERS)
    assert any(x.n_cards == 2 for x in xs)
    assert any(not x.in_frame.all() for x in xs)


def test_shards_deterministic_and_roundtrip(tmp_path, pool_fixture):
    a = write_shards(tmp_path / "a", 12, 7, pool_fixture, [], shard_size=5)
    b = write_shards(tmp_path / "b", 12, 7, pool_fixture, [], shard_size=5)
    assert len(a) == 3
    sa, sb = list(read_shards(a)), list(read_shards(b))
    assert len(sa) == 12 and all(np.allclose(x.quad, y.quad) for x, y in zip(sa, sb))


def test_pseudo_label_rows_filters_and_excludes(tmp_path):
    measured = pd.DataFrame(
        {
            "photo_id": ["a", "b", "c", "d", "e", "p_keep_but_bench"],
            "local_path": ["a.png"] * 6,
            "quad": [[0.0] * 8] * 6,
            "holder": ["none"] * 6,
            "register_quality": [0.95, 0.91, 0.95, 0.95, 0.50, 0.99],
            "register_method": ["rules", "direct", "rules", "sam", "rules", "rules"],
            "identity_score": [0.90, 0.80, 0.10, 0.95, 0.95, 0.99],
        }
    )
    out = pseudo_label_rows(measured, {"p_keep_but_bench"}, 0.9)
    assert (out["photo_id"] != "p_keep_but_bench").all()
    assert set(out["photo_id"]) == {"a", "b"}


def test_background_crops_avoid_card():
    img = np.full((600, 600, 3), (60, 90, 60), np.uint8)
    quad = np.array([[200, 150], [400, 150], [400, 450], [200, 450]], np.float32)
    cv2.fillPoly(img, [quad.astype(np.int32)], (0, 0, 255))
    crops = background_crops(img, quad, n=5, size=64, rng=np.random.default_rng(0))
    assert len(crops) == 5 and all(not contains_card_colour(c) for c in crops)
