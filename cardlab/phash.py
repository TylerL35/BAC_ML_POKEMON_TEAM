"""64-bit perceptual hash for near-duplicate photo detection.

The hash is the classic DCT pHash: grey, 32 x 32, DCT, keep the top-left 8 x 8 block
(the lowest 8 x 8 frequencies), and threshold every coefficient at the median of the 63
non-DC coefficients. Two copies of one photo land within a few bits; art that differs
lands outside the corpus's `hamming` <= 6 cluster rule on the synthetic cards the tests
pin (measured: 2 bits for a 0.31 x resize, 0 for a re-encoded q70 JPEG, 16 between two
art seeds).
"""

from __future__ import annotations

import cv2
import numpy as np

_RESIZE = 32
_BLOCK = 8


def _grey(img_bgr: np.ndarray) -> np.ndarray:
    img = np.asarray(img_bgr)
    if img.size == 0:
        raise ValueError("phash64 needs a non-empty image")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img


def phash64(img_bgr: np.ndarray) -> int:
    """64-bit perceptual hash of a BGR (or greyscale) image."""
    grey = _grey(img_bgr).astype(np.float32)
    small = cv2.resize(grey, (_RESIZE, _RESIZE), interpolation=cv2.INTER_AREA)
    coefs = cv2.dct(small)[:_BLOCK, :_BLOCK].ravel()
    median = np.median(coefs[1:])  # the 63 non-DC coefficients set the threshold
    # "at the median" is inclusive. With 63 AC coefficients the median is one of them, so
    # `>=` and `>` differ by exactly the median coefficient's bit; `>=` is what keeps two
    # renders of different art 16 bits apart instead of 14 on the synthetic cards.
    bits = coefs >= median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return int(a ^ b).bit_count()


def to_hex(h: int) -> str:
    """`h` as 16 lowercase hex characters, the form stored in the fetch log."""
    return f"{h:016x}"


def from_hex(s: str) -> int:
    """Inverse of `to_hex`."""
    return int(s, 16)
