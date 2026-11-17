"""Stage 2 fakes: synthetic card masks and a structural fake segmenter.

Tests never download or load a model; they drive ``cardlab.segment`` with these.
"""
from __future__ import annotations

import cv2
import numpy as np

_CARD_W_MM = 63.0
_CARD_H_MM = 88.0
#: canonical card height (px) the rounded rectangle is drawn at before warping.
_CANON_H = 1408


def card_mask(shape, quad, radius_frac=3 / 88) -> np.ndarray:
    """A rounded-rectangle card silhouette warped onto ``quad`` (boolean H x W).

    The source rectangle fills ``quad`` fully, so the mask's outline takes the
    quad's aspect; only the corner radius (a fraction of the long side) rides
    along through the warp.
    """
    h_img, w_img = shape[:2]
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)

    cw = round(_CANON_H * _CARD_W_MM / _CARD_H_MM)
    radius = max(1, round(radius_frac * _CANON_H))
    rect = np.ones((_CANON_H, cw), dtype=bool)
    r = radius
    yy, xx = np.mgrid[0:r, 0:r].astype(np.float32) + 0.5
    d2 = (xx - r) ** 2 + (yy - r) ** 2
    inside = d2 <= r * r
    rect[:r, :r] &= inside
    rect[:r, cw - r:] &= inside[:, ::-1]
    rect[_CANON_H - r:, :r] &= inside[::-1, :]
    rect[_CANON_H - r:, cw - r:] &= inside[::-1, ::-1]

    src = np.array([[0, 0], [cw, 0], [cw, _CANON_H], [0, _CANON_H]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, q)
    mask = cv2.warpPerspective(
        rect.astype(np.uint8), m, (w_img, h_img), flags=cv2.INTER_LINEAR
    )
    return mask > 0.5


class FakeEncoder:
    """A structural ``Encoder`` fake: an 8 x 8 grey thumbnail per image, unit length.

    ``n_images`` counts every image handed to ``embed`` (an edge tile arrives as its
    square chunks), so a test can assert how many model calls' worth of work happened.
    """

    model_name = "fake"

    def __init__(self):
        self.n_images = 0

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((0, 0), np.float32)
        self.n_images += len(images)
        rows = []
        for image in images:
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(grey, (8, 8), interpolation=cv2.INTER_AREA)
            flat = small.astype(np.float32).reshape(-1)
            norm = float(np.linalg.norm(flat))
            rows.append(flat / norm if norm > 0.0 else flat)
        return np.stack(rows).astype(np.float32)


class FakeSegmenter:
    """A structural ``Segmenter`` fake returning a fixed list of masks."""

    name = "fake"

    def __init__(self, masks: list[np.ndarray]):
        self._masks = masks
        self.calls = 0

    def masks(self, img: np.ndarray) -> list[np.ndarray]:
        self.calls += 1
        return self._masks
