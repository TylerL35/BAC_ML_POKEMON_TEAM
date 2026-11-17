"""Synthetic card scenes with known ground truth.

This module is the ground truth every later vision test trusts: Tasks 4-16 render
cards and scenes with it and assert against the exact ``quad``, ``px_per_mm`` and
borders it reports. The arithmetic below is deliberate and must not be "improved":

* ``px_per_mm = card_height_px / 88`` (the card is 63 x 88 mm), so a card rendered
  at ``height_px=1232`` reports ``px_per_mm == 14.0`` and side lengths 882 x 1232.
* ``place`` warps at exactly that scale and returns ``quad`` in the card's OWN order
  (top-left, top-right, bottom-right, bottom-left), even when rotated or tilted.
"""
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "Scene",
    "render_card",
    "to_asset",
    "place",
    "nick_corner",
    "whiten_edge",
    "add_glare",
    "two_cards",
]

CARD_W_MM = 63.0
CARD_H_MM = 88.0
CORNER_RADIUS_MM = 3.0

# holder (width_mm, height_mm, slab_top_offset_mm)
_HOLDER_MM = {
    "sleeve": (66.0, 91.0, 0.0),
    "toploader": (76.0, 101.0, 0.0),
    "slab": (81.0, 135.0, 28.0),
}

_DEFAULT_BORDERS = (3.0, 3.0, 3.0, 3.0)


@dataclass
class Scene:
    image: np.ndarray
    quad: np.ndarray  # 4 x 2 float32: the card's own TL, TR, BR, BL in image pixels
    px_per_mm: float
    holder: str
    borders_mm: tuple


def render_card(
    height_px: int = 1232,
    borders_mm: tuple[float, float, float, float] = (3.0, 3.0, 3.0, 3.0),
    border_bgr: tuple[int, int, int] = (205, 205, 205),
    art_seed: int = 0,
    back: bool = False,
    full_art: bool = False,
    foil_border: bool = False,
) -> np.ndarray:
    """A flat BGR card, width ``round(height_px * 63 / 88)``, with a grey (or, when
    ``back``, saturated blue) border and a dark title bar across the top 10 % of the
    art so the card is not symmetric under 180 degrees."""
    h = int(height_px)
    w = round(h * CARD_W_MM / CARD_H_MM)
    ppm = h / CARD_H_MM
    rng = np.random.default_rng(art_seed)

    if full_art:
        # Art runs to the edge: no frame and no title bar. Uniform so the
        # pristine detector reads border_kind == "none" (no spurious frame edge).
        colour = rng.integers(120, 220, size=3)
        return np.full((h, w, 3), colour, dtype=np.uint8)

    # Art: coloured noise blurred with a 9 x 9 Gaussian.
    noise = rng.random((h, w, 3), dtype=np.float32) * 255.0
    card = cv2.GaussianBlur(noise, (9, 9), 0)

    if back:
        bl = br = bt = bb = round(4.0 * ppm)
        border_colour = (255, 0, 0)  # saturated blue
    else:
        bl = round(borders_mm[0] * ppm)
        br = round(borders_mm[1] * ppm)
        bt = round(borders_mm[2] * ppm)
        bb = round(borders_mm[3] * ppm)
        border_colour = border_bgr

    # Dark title bar across the top 10 % of the art (fronts only).
    art_top = bt
    art_bottom = h - bb
    title_h = max(1, round(0.10 * (art_bottom - art_top)))
    card[art_top:art_top + title_h, bl:w - br] = (25, 25, 30)

    # Border frame (L, R, T, B).
    card[:bt, :] = border_colour
    card[h - bb:, :] = border_colour
    card[:, :bl] = border_colour
    card[:, w - br:] = border_colour

    if foil_border:
        # High-contrast noise (sigma ~25 grey levels) on the border band.
        foil = rng.normal(0.0, 25.0, size=card.shape)
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:bt, :] = True
        border_mask[h - bb:, :] = True
        border_mask[:, :bl] = True
        border_mask[:, w - br:] = True
        card[border_mask] = np.clip(
            card[border_mask].astype(np.float32) + foil[border_mask], 0.0, 255.0
        ).astype(np.uint8)

    return card.astype(np.uint8)


def to_asset(card: np.ndarray) -> np.ndarray:
    """Resize to 600 x 825, like a tcgdex asset."""
    return cv2.resize(card, (600, 825), interpolation=cv2.INTER_AREA)


def _to_bgra(card: np.ndarray) -> np.ndarray:
    if card.ndim == 3 and card.shape[2] == 4:
        return card
    h, w = card.shape[:2]
    return np.dstack([card, np.full((h, w), 255, np.uint8)])


def _rounded_rect_mask(h: int, w: int, r: float) -> np.ndarray:
    """Boolean mask inside a rectangle whose corners are rounded at radius ``r`` px."""
    mask = np.ones((h, w), dtype=bool)
    r = int(round(r))
    r = max(0, min(r, w // 2, h // 2))
    if r == 0:
        return mask
    yy, xx = np.mgrid[0:r, 0:r].astype(np.float32) + 0.5
    d2 = (xx - r) ** 2 + (yy - r) ** 2
    inside = d2 <= r * r
    mask[:r, :r] &= inside
    mask[:r, w - r:] &= inside[:, ::-1]
    mask[h - r:, :r] &= inside[::-1, :]
    mask[h - r:, w - r:] &= inside[::-1, ::-1]
    return mask


def _with_rounded_alpha(card: np.ndarray, ppm: float) -> np.ndarray:
    """Return the card as BGRA with 3 mm rounded corners marked transparent."""
    h, w = card.shape[:2]
    bgra = _to_bgra(card).copy()
    mask = _rounded_rect_mask(h, w, CORNER_RADIUS_MM * ppm)
    bgra[:, :, 3] = (bgra[:, :, 3].astype(np.float32) * mask.astype(np.float32)).astype(np.uint8)
    return bgra


def _transform(w: int, h: int, dst: np.ndarray) -> np.ndarray:
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def _composite(canvas: np.ndarray, card_bgra: np.ndarray, m: np.ndarray) -> None:
    ch, cw = canvas.shape[:2]
    dsize = (cw, ch)
    rgb = cv2.warpPerspective(
        card_bgra[:, :, :3], m, dsize,
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    alpha = cv2.warpPerspective(
        card_bgra[:, :, 3], m, dsize,
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(np.float32) / 255.0
    base = canvas.astype(np.float32)
    fg = rgb.astype(np.float32)
    a = alpha[..., None]
    canvas[:] = (base * (1.0 - a) + fg * a).astype(np.uint8)


def _card_quad(
    w: int,
    h: int,
    canvas_w: int,
    canvas_h: int,
    angle_deg: float,
    tilt: float,
    offset=(0.0, 0.0),
) -> np.ndarray:
    """Destination quad (own TL, TR, BR, BL) for a card placed on the canvas."""
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    th = np.deg2rad(float(angle_deg))
    c, s = np.cos(th), np.sin(th)
    cx, cy = w / 2.0, h / 2.0
    pts = (src - np.array([cx, cy])) @ np.array([[c, -s], [s, c]]) + np.array([cx, cy])

    # tilt: shorten the card's own top edge (pts[0] -> pts[1]) by the given fraction.
    top = pts[1] - pts[0]
    pts[0] = pts[0] + (tilt / 2.0) * top
    pts[1] = pts[1] - (tilt / 2.0) * top

    centre = pts.mean(axis=0)
    shift = np.array([canvas_w / 2.0, canvas_h / 2.0]) - centre + np.array(offset, dtype=np.float64)
    return (pts + shift).astype(np.float32)


def _holder_quad(w: int, h: int, ppm: float, holder: str, m: np.ndarray) -> np.ndarray:
    holder_w_mm, holder_h_mm, slab_top = _HOLDER_MM[holder]
    if holder == "slab":
        y0_mm = -slab_top  # the card sits 28 mm below the slab's top
    else:
        y0_mm = (CARD_H_MM - holder_h_mm) / 2.0
    x0_mm = (CARD_W_MM - holder_w_mm) / 2.0
    x1_mm = x0_mm + holder_w_mm
    y1_mm = y0_mm + holder_h_mm
    pts = np.array(
        [
            [x0_mm * ppm, y0_mm * ppm],
            [x1_mm * ppm, y0_mm * ppm],
            [x1_mm * ppm, y1_mm * ppm],
            [x0_mm * ppm, y1_mm * ppm],
        ],
        dtype=np.float32,
    )
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), m).reshape(-1, 2)


def _draw_holder(canvas: np.ndarray, quad: np.ndarray) -> None:
    pts = np.round(quad).astype(np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], (255, 255, 255))
    cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
    cv2.polylines(canvas, [pts], True, (225, 230, 225), 2, cv2.LINE_AA)


def place(
    card: np.ndarray,
    canvas: tuple[int, int] = (1800, 1800),
    bg_bgr=(60, 90, 60),
    angle_deg: float = 0.0,
    tilt: float = 0.0,
    holder: str = "none",
    seed: int = 0,
) -> Scene:
    """Warp ``card`` onto a canvas and report the exact ground-truth quad."""
    canvas_h, canvas_w = int(canvas[0]), int(canvas[1])
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM

    rng = np.random.default_rng(seed)
    offset = rng.uniform(-20.0, 20.0, size=2) if seed else np.zeros(2)

    dst = _card_quad(w, h, canvas_w, canvas_h, angle_deg, tilt, offset)
    m = _transform(w, h, dst)

    image = np.full((canvas_h, canvas_w, 3), bg_bgr, dtype=np.uint8)

    if holder in _HOLDER_MM:
        _draw_holder(image, _holder_quad(w, h, ppm, holder, m))

    _composite(image, _with_rounded_alpha(card, ppm), m)

    return Scene(
        image=image,
        quad=dst,
        px_per_mm=ppm,
        holder=holder,
        borders_mm=_DEFAULT_BORDERS,
    )


def nick_corner(card: np.ndarray, corner: str = "tl", size_mm: float = 1.5) -> np.ndarray:
    """Nick a corner by ``size_mm``: a 45-degree chip cut into the rounded corner.

    The chip is positioned so the silhouette's deepest deviation from the ideal
    3 mm rounded corner is exactly ``size_mm`` (visible as a straight 45-degree cut).
    """
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM
    bgra = _to_bgra(card).copy()

    # Straight 45-degree cut at size_mm beyond the rounded corner's diagonal point.
    cut_mm = CORNER_RADIUS_MM * (2.0 - np.sqrt(2.0)) + np.sqrt(2.0) * size_mm
    s = cut_mm * ppm

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if corner == "tl":
        d = xx + yy
    elif corner == "tr":
        d = (w - 1 - xx) + yy
    elif corner == "bl":
        d = xx + (h - 1 - yy)
    elif corner == "br":
        d = (w - 1 - xx) + (h - 1 - yy)
    else:
        raise ValueError(f"unknown corner {corner!r}")

    bgra[:, :, 3][d < s] = 0
    return bgra


def whiten_edge(card: np.ndarray, side: str = "l", frac: float = 0.3, seed: int = 0) -> np.ndarray:
    """Whiten ``frac`` of one side's border band (the band between card edge and frame)."""
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM
    out = card.copy()
    border_px = round(3.0 * ppm)
    rng = np.random.default_rng(seed)

    length = frac * (h if side in ("l", "r") else w)
    n = max(1, int(round(length)))
    n = min(n, h if side in ("l", "r") else w)

    if side == "l":
        start = int(rng.integers(0, max(1, h - n + 1)))
        out[start:start + n, :border_px] = (255, 255, 255)
    elif side == "r":
        start = int(rng.integers(0, max(1, h - n + 1)))
        out[start:start + n, w - border_px:] = (255, 255, 255)
    elif side == "t":
        start = int(rng.integers(0, max(1, w - n + 1)))
        out[:border_px, start:start + n] = (255, 255, 255)
    elif side == "b":
        start = int(rng.integers(0, max(1, w - n + 1)))
        out[h - border_px:, start:start + n] = (255, 255, 255)
    else:
        raise ValueError(f"unknown side {side!r}")

    return out


def add_glare(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Add a bright, low-chroma glare streak inside ``box`` (x0, y0, x1, y1)."""
    out = img.copy()
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1]
    t = (xx - x0 + yy - y0) / max(1.0, (x1 - x0) + (y1 - y0) - 2.0)
    bright = (250.0 + 5.0 * t)[..., None]
    out[y0:y1, x0:x1] = bright.astype(np.uint8)
    return out


def two_cards(seed: int = 0) -> np.ndarray:
    """A scene with two separate card-shaped cards (for the multi-card test)."""
    rng = np.random.default_rng(seed)
    canvas_w, canvas_h = 2400, 1800
    image = np.full((canvas_h, canvas_w, 3), (60, 90, 60), dtype=np.uint8)

    c1 = render_card(art_seed=int(rng.integers(0, 1 << 30)))
    c2 = render_card(art_seed=int(rng.integers(0, 1 << 30)))
    h, w = c1.shape[:2]
    ppm = h / CARD_H_MM

    q1 = _card_quad(w, h, canvas_w, canvas_h, angle_deg=-6.0, tilt=0.0, offset=(-550.0, 0.0))
    _composite(image, _with_rounded_alpha(c1, ppm), _transform(w, h, q1))

    q2 = _card_quad(w, h, canvas_w, canvas_h, angle_deg=5.0, tilt=0.0, offset=(550.0, 0.0))
    _composite(image, _with_rounded_alpha(c2, ppm), _transform(w, h, q2))

    return image
