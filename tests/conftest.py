"""Test helpers: simulate photos from real card scans (tests/fixtures)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
CHARIZARD = FIXTURES / "sv3pt5-6_hires.png"   # Charizard ex 006/165
PINECO = FIXTURES / "sv1-1_hires.png"         # Pineco 001/198


_URLS = {CHARIZARD: "https://images.pokemontcg.io/sv3pt5/6_hires.png", PINECO: "https://images.pokemontcg.io/sv1/1_hires.png"}


def load_scan(path: Path, bg=(60, 90, 70)) -> np.ndarray:
    if not path.exists():  # card scans are fetched on first use rather than stored in the repo
        import requests

        FIXTURES.mkdir(exist_ok=True)
        r = requests.get(_URLS[path], timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    card = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if card.shape[2] == 4:
        a = card[..., 3:] / 255.0
        card = (card[..., :3] * a + np.array(bg) * (1 - a)).astype(np.uint8)
    return card


def make_photo(card: np.ndarray, angle: float = 6.0, bg=(60, 90, 70), seed: int = 0, jitter: float = 10.0) -> np.ndarray:
    """Place a card scan on a noisy background with rotation and mild perspective."""
    rng = np.random.default_rng(seed)
    h, w = card.shape[:2]
    H, W = 1400, 1100
    canvas = (np.full((H, W, 3), bg, np.float32) + rng.normal(0, 6, (H, W, 3))).clip(0, 255).astype(np.uint8)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    R = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    dst = (np.c_[src, np.ones(4)] @ R.T) - [w / 2, h / 2] + [W / 2, H / 2] + rng.normal(0, jitter, (4, 2))
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    warped = cv2.warpPerspective(card, M, (W, H))
    canvas[mask > 127] = warped[mask > 127]
    return canvas


def make_slab(card: np.ndarray, grade_text: str = "GEM MT 10", cert: str = "81234567") -> np.ndarray:
    """A crude PSA-style holder: clear-ish case, white label with red print, card in the window."""
    slab = np.full((1075, 650, 3), (205, 208, 210), np.uint8)
    cv2.rectangle(slab, (25, 25), (625, 215), (250, 250, 250), -1)
    cv2.rectangle(slab, (25, 25), (625, 215), (40, 40, 200), 6)
    cv2.putText(slab, "2023 POKEMON SVP EN", (45, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.putText(slab, grade_text, (380, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 3)
    cv2.putText(slab, cert, (45, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    cv2.putText(slab, "PSA", (480, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 40, 200), 4)
    slab[260:1010, 57:593] = cv2.resize(card, (536, 750), interpolation=cv2.INTER_AREA)
    return slab


@pytest.fixture(scope="session")
def charizard():
    return load_scan(CHARIZARD)


@pytest.fixture(scope="session")
def pineco():
    return load_scan(PINECO)


def has_data(*names: str) -> bool:
    from pokeprice import config

    return all((config.DATA_DIR / n).exists() for n in names)
