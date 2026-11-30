"""Synthetic card scenes with known ground truth.

This module is the ground truth every later vision test trusts: Tasks 4-16 render
cards and scenes with it and assert against the exact ``quad``, ``px_per_mm`` and
borders it reports. The arithmetic below is deliberate and must not be "improved":

* ``px_per_mm = card_height_px / 88`` (the card is 63 x 88 mm), so a card rendered
  at ``height_px=1232`` reports ``px_per_mm == 14.0`` and side lengths 882 x 1232.
* ``place`` warps at exactly that scale and returns ``quad`` in the card's OWN order
  (top-left, top-right, bottom-right, bottom-left), even when rotated or tilted.
"""
import weakref
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "Scene",
    "render_card",
    "render_miscut",
    "to_asset",
    "place",
    "place_in_slab",
    "project_rect",
    "place_camera",
    "nick_corner",
    "whiten_edge",
    "add_glare",
    "two_cards",
]

CARD_W_MM = 63.0
CARD_H_MM = 88.0
CORNER_RADIUS_MM = 3.0

# Art is coloured noise blurred with a 9x9 Gaussian (plan Step 3). Full-art cards use
# the same noise but a quieter amplitude: loud enough to stay textured (not flat), but
# quiet enough that the Task 6 pristine walk finds no spurious frame edge within 12 %
# of any side (see the task report for the four measured edge distances).
_ART_NOISE_AMPLITUDE = 255.0
_FULL_ART_NOISE_AMPLITUDE = 40.0

# BGR marker colour used to mark the transparent (nicked) corner region. Exact black
# never appears in the blurred noise art, so it is a safe sentinel.
_NICK_COLOR = (0, 0, 0)

_DEFAULT_BORDERS = (3.0, 3.0, 3.0, 3.0)

# holder (width_mm, height_mm, slab_top_offset_mm)
_HOLDER_MM = {
    "sleeve": (66.0, 91.0, 0.0),
    "toploader": (76.0, 101.0, 0.0),
    "slab": (81.0, 135.0, 28.0),
}

# place_in_slab constants (all lengths in mm unless noted). The slab body colour
# is the exact BGR triple the opacity test samples; the ridge is a mould line a
# few units off it, and the card sits in a dark well so its edge is genuinely
# visible against the plastic (rev 3 rendering).
_SLAB_W_MM = 81.0
_SLAB_H_MM = 135.0
_SLAB_BODY_BGR = (205, 205, 210)
_SLAB_EDGE_BGR = (40, 40, 40)
_SLAB_RIDGE_BGR = (170, 170, 175)
_SLAB_WELL_BGR = (90, 90, 95)
_SLAB_WELL_EXTEND_MM = 1.5
_SLAB_CARD_INSET_SIDE_MM = 9.0
_SLAB_CARD_INSET_BOTTOM_MM = 13.0
#: the slab's 135 mm side is this fraction of the canvas's shorter side (rev 3),
#: which also fixes ``px_per_mm = slab_px_h / 135``.

# render_card records the borders it actually drew so place() can report them
# truthfully (backs are 4 mm, custom borders are passed through). Keyed by id() with a
# finalizer so entries disappear when the card is collected.
_CARD_META: dict[int, tuple] = {}


def _register_borders(card: np.ndarray, borders_mm: tuple) -> None:
    key = id(card)
    _CARD_META[key] = borders_mm
    weakref.finalize(card, _CARD_META.pop, key, None)


def _get_card_borders(card: np.ndarray) -> tuple:
    return _CARD_META.get(id(card), _DEFAULT_BORDERS)


@dataclass
class Scene:
    image: np.ndarray
    quad: np.ndarray  # 4 x 2 float32: the card's own TL, TR, BR, BL in image pixels
    px_per_mm: float
    holder: str
    borders_mm: tuple
    holder_quad: np.ndarray | None = None  # 4 x 2 float32, TL, TR, BR, BL


def render_card(
    height_px: int = 1232,
    borders_mm: tuple[float, float, float, float] = (3.0, 3.0, 3.0, 3.0),
    border_bgr: tuple[int, int, int] = (205, 205, 205),
    art_seed: int = 0,
    back: bool = False,
    full_art: bool = False,
    foil_border: bool = False,
) -> np.ndarray:
    """A flat BGR card, width ``round(height_px * 63 / 88)``.

    ``full_art`` runs the art to the edge (no frame, no title bar); ``back`` draws a
    saturated blue 4 mm border and no title bar. Fronts get a dark title bar across
    the top 10 % of the art so the card is not symmetric under 180 degrees.
    """
    h = int(height_px)
    w = round(h * CARD_W_MM / CARD_H_MM)
    ppm = h / CARD_H_MM
    rng = np.random.default_rng(art_seed)

    amplitude = _FULL_ART_NOISE_AMPLITUDE if full_art else _ART_NOISE_AMPLITUDE
    noise = rng.random((h, w, 3), dtype=np.float32) * amplitude
    card = cv2.GaussianBlur(noise, (9, 9), 0).astype(np.uint8)

    if full_art:
        _register_borders(card, (0.0, 0.0, 0.0, 0.0))
        return card

    if back:
        bl = br = bt = bb = round(4.0 * ppm)
        border_colour = (255, 0, 0)  # saturated blue
        borders_used = (4.0, 4.0, 4.0, 4.0)
    else:
        bl = round(borders_mm[0] * ppm)
        br = round(borders_mm[1] * ppm)
        bt = round(borders_mm[2] * ppm)
        bb = round(borders_mm[3] * ppm)
        border_colour = border_bgr
        borders_used = borders_mm

    # Dark title bar across the top 10 % of the art (fronts only).
    if not back:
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

    _register_borders(card, borders_used)
    return card


def render_miscut(
    art_shift_mm: tuple[float, float],
    back: bool = False,
    art_seed: int = 0,
    height_px: int = 1232,
) -> np.ndarray:
    """A centred card whose artwork is shifted right by ``dx`` and down by ``dy`` mm.

    Renders the centred card (3 mm front / 4 mm back borders), pads it with its own
    border colour, and crops a same-size window so the printed content (frame edge and
    art) moves. The integer pixel offset is used and the true borders
    ``(b + dx', b - dx', b + dy', b - dy')`` are registered so ``place`` reports them.
    """
    dx, dy = float(art_shift_mm[0]), float(art_shift_mm[1])
    h = int(height_px)
    w = round(h * CARD_W_MM / CARD_H_MM)
    ppm = h / CARD_H_MM

    border_bgr = (255, 0, 0) if back else (205, 205, 205)
    card = render_card(height_px=height_px, back=back, art_seed=art_seed)

    dx_px = int(round(dx * ppm))
    dy_px = int(round(dy * ppm))

    pad_left = max(dx_px, 0)
    pad_right = max(-dx_px, 0)
    pad_top = max(dy_px, 0)
    pad_bottom = max(-dy_px, 0)

    padded = cv2.copyMakeBorder(
        card, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=border_bgr,
    )

    crop_x0 = pad_left - dx_px
    crop_y0 = pad_top - dy_px
    out = padded[crop_y0:crop_y0 + h, crop_x0:crop_x0 + w].copy()

    b = 4.0 if back else 3.0
    _register_borders(
        out,
        (b + dx_px / ppm, b - dx_px / ppm, b + dy_px / ppm, b - dy_px / ppm),
    )
    return out


def to_asset(card: np.ndarray) -> np.ndarray:
    """Resize to 600 x 825, like a tcgdex asset."""
    return cv2.resize(card, (600, 825), interpolation=cv2.INTER_AREA)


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


def _with_alpha(card: np.ndarray, ppm: float) -> np.ndarray:
    """Return the card as BGRA: 3 mm rounded corners plus the nick sentinel are
    transparent, everything else is opaque."""
    h, w = card.shape[:2]
    bgr = card[:, :, :3]
    rounded = _rounded_rect_mask(h, w, CORNER_RADIUS_MM * ppm)
    nick = np.all(bgr == _NICK_COLOR, axis=-1)
    alpha = np.where(rounded & ~nick, 255, 0).astype(np.uint8)
    return np.dstack([bgr, alpha])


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
    borders_mm: tuple[float, float, float, float] | None = None,
    bg_image: np.ndarray | None = None,
) -> Scene:
    """Warp ``card`` onto a canvas and report the exact ground-truth quad."""
    canvas_h, canvas_w = int(canvas[0]), int(canvas[1])
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM

    if borders_mm is None:
        borders_mm = _get_card_borders(card)

    rng = np.random.default_rng(seed)
    offset = rng.uniform(-20.0, 20.0, size=2) if seed else np.zeros(2)

    dst = _card_quad(w, h, canvas_w, canvas_h, angle_deg, tilt, offset)
    m = _transform(w, h, dst)

    if bg_image is not None:
        image = cv2.resize(np.asarray(bg_image, dtype=np.uint8), (canvas_w, canvas_h))
    else:
        image = np.full((canvas_h, canvas_w, 3), bg_bgr, dtype=np.uint8)

    if holder in _HOLDER_MM:
        _draw_holder(image, _holder_quad(w, h, ppm, holder, m))

    _composite(image, _with_alpha(card, ppm), m)

    return Scene(
        image=image,
        quad=dst,
        px_per_mm=ppm,
        holder=holder,
        borders_mm=tuple(borders_mm),
    )


def _rotation_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """``Rz(roll) @ Ry(yaw) @ Rx(pitch)`` with x right, y down, z into the scene."""
    pitch = np.deg2rad(float(pitch_deg))
    yaw = np.deg2rad(float(yaw_deg))
    roll = np.deg2rad(float(roll_deg))
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(pitch), -np.sin(pitch)],
            [0.0, np.sin(pitch), np.cos(pitch)],
        ]
    )
    ry = np.array(
        [
            [np.cos(yaw), 0.0, np.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-np.sin(yaw), 0.0, np.cos(yaw)],
        ]
    )
    rz = np.array(
        [
            [np.cos(roll), -np.sin(roll), 0.0],
            [np.sin(roll), np.cos(roll), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return rz @ ry @ rx


def project_rect(
    w_mm: float,
    h_mm: float,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
    focal_px: float,
    canvas: tuple[int, int],
    card_px: int = 800,
) -> np.ndarray:
    """Pinhole-project a ``w_mm x h_mm`` rectangle centred on the optical axis.

    The rectangle sits at distance ``focal_px * h_mm / card_px`` along the optical
    axis and is rotated by ``Rz(roll) @ Ry(yaw) @ Rx(pitch)``; the camera's focal
    length is ``focal_px`` pixels and the principal point is the canvas centre.
    Returns the corners as TL, TR, BR, BL ``float32``.
    """
    w = float(w_mm)
    h = float(h_mm)
    hw, hh = w / 2.0, h / 2.0
    corners = np.array(
        [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64
    )
    corners = np.hstack([corners, np.zeros((4, 1), dtype=np.float64)])
    r = _rotation_matrix(pitch_deg, yaw_deg, roll_deg)
    xyz = corners @ r.T
    z = float(focal_px) * h / float(card_px)
    xyz[:, 2] += z

    u0 = float(canvas[1]) / 2.0
    v0 = float(canvas[0]) / 2.0
    u = float(focal_px) * xyz[:, 0] / xyz[:, 2] + u0
    v = float(focal_px) * xyz[:, 1] / xyz[:, 2] + v0
    return np.stack([u, v], axis=1).astype(np.float32)


def _project_mm(pts_mm: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Map slab-space mm points through a mm -> canvas homography."""
    pts = np.asarray(pts_mm, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h.astype(np.float32)).reshape(-1, 2)


def _draw_slab_glare(image: np.ndarray, h: np.ndarray) -> None:
    """A 12 mm white band crossing the card's right edge (x = 72 mm) diagonally.

    The band is a 45-degree parallelogram centred on the right edge's midpoint;
    it is clipped to the slab rectangle so the glare stays on the plastic.
    """
    mid = np.array([72.0, 78.0], dtype=np.float32)
    d = np.array([np.cos(np.deg2rad(-45.0)), np.sin(np.deg2rad(-45.0))], dtype=np.float32)
    n = np.array([-d[1], d[0]], dtype=np.float32)
    half_len, half_w = 45.0, 6.0
    band = np.array(
        [
            mid + half_len * d + half_w * n,
            mid + half_len * d - half_w * n,
            mid - half_len * d - half_w * n,
            mid - half_len * d + half_w * n,
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    slab = np.array(
        [[0.0, 0.0], [_SLAB_W_MM, 0.0], [_SLAB_W_MM, _SLAB_H_MM], [0.0, _SLAB_H_MM]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    area, inter = cv2.intersectConvexConvex(slab, band)
    if area <= 0.0 or inter is None or len(inter) < 3:
        return
    pts = np.round(_project_mm(inter.reshape(-1, 2), h)).astype(np.int32)
    cv2.fillPoly(image, [pts], (255, 255, 255))


def place_in_slab(
    card: np.ndarray | None,
    grader: str = "PSA",
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    glare: bool = False,
    focal_px: float = 2000.0,
    canvas: tuple[int, int] = (1800, 1800),
    bg_bgr=(60, 90, 60),
    fill_frame: bool = False,
    bg_texture: bool = False,
    seed: int = 0,
    bg_image: np.ndarray | None = None,
) -> Scene:
    """Render an opaque 81 x 135 mm slab with ``card`` seated in a dark well.

    The slab is projected with the same pinhole machinery as ``place_camera``; its
    135 mm side is 70 % of the canvas's shorter side. The slab is drawn opaquely
    first, so the card's artwork can never show through the plastic outside the
    card's own quad, and the card sits in a ``(90, 90, 95)`` well extending 1.5 mm
    beyond it on every side so its edge is visible. ``quad`` is the card,
    ``holder_quad`` the slab; ``card=None`` draws the slab with no well and no
    card and reports an all-zero ``quad``. ``fill_frame`` crops to the slab's
    bounding box so the slab touches all four photo edges.
    """
    canvas_h, canvas_w = int(canvas[0]), int(canvas[1])

    # The slab's 135 mm side is 70 % of the canvas's shorter side (rev 3).
    slab_px_h = 0.70 * float(min(canvas_h, canvas_w))
    slab_corners = project_rect(
        _SLAB_W_MM, _SLAB_H_MM, pitch_deg, 0.0, roll_deg,
        focal_px, canvas, slab_px_h,
    )
    slab_mm = np.array(
        [[0.0, 0.0], [_SLAB_W_MM, 0.0], [_SLAB_W_MM, _SLAB_H_MM], [0.0, _SLAB_H_MM]],
        dtype=np.float32,
    )
    hmap = cv2.getPerspectiveTransform(slab_mm, slab_corners.astype(np.float32))

    image = np.full((canvas_h, canvas_w, 3), bg_bgr, dtype=np.uint8)
    if bg_image is not None:
        image = cv2.resize(np.asarray(bg_image, dtype=np.uint8), (canvas_w, canvas_h))

    # Textured background: 120 random lines (seeded by ``seed``) over the
    # background only; the opaque slab body is drawn over them afterwards.
    if bg_texture:
        rng = np.random.default_rng(seed)
        for _ in range(120):
            x0 = int(rng.integers(0, canvas_w))
            y0 = int(rng.integers(0, canvas_h))
            x1 = int(rng.integers(0, canvas_w))
            y1 = int(rng.integers(0, canvas_h))
            thickness = int(rng.integers(1, 6))
            colour = tuple(int(v) for v in rng.integers(40, 201, size=3))
            cv2.line(image, (x0, y0), (x1, y1), colour, thickness, cv2.LINE_AA)

    # Opaque slab body first: nothing of the background or card shows through it.
    cv2.fillPoly(image, [np.round(slab_corners).astype(np.int32)], _SLAB_BODY_BGR)

    # Label block: 75 x 22 mm, 5 mm from the top, white with black bars. Drawn
    # before the ridge so the ridge stays a closed 0.58-aspect rectangle (rejected
    # by the card-shape gate) instead of a card-shaped "below the label" region.
    label_mm = np.array(
        [[3.0, 5.0], [_SLAB_W_MM - 3.0, 5.0], [_SLAB_W_MM - 3.0, 27.0], [3.0, 27.0]],
        dtype=np.float32,
    )
    cv2.fillPoly(image, [np.round(_project_mm(label_mm, hmap)).astype(np.int32)], (255, 255, 255))
    for y0 in (8.0, 13.0, 18.0, 23.0):
        bar = np.array(
            [[4.0, y0], [_SLAB_W_MM - 4.0, y0], [_SLAB_W_MM - 4.0, y0 + 2.0], [4.0, y0 + 2.0]],
            dtype=np.float32,
        )
        cv2.fillPoly(image, [np.round(_project_mm(bar, hmap)).astype(np.int32)], (0, 0, 0))

    # Moulded ridge line 3 mm inside the edge.
    ridge_mm = np.array(
        [[3.0, 3.0], [_SLAB_W_MM - 3.0, 3.0], [_SLAB_W_MM - 3.0, _SLAB_H_MM - 3.0],
         [3.0, _SLAB_H_MM - 3.0]],
        dtype=np.float32,
    )
    cv2.polylines(
        image, [np.round(_project_mm(ridge_mm, hmap)).astype(np.int32)],
        True, _SLAB_RIDGE_BGR, 2, cv2.LINE_AA,
    )

    # Dark 2 px outer edge, drawn last so it stays crisp on the silhouette.
    cv2.polylines(
        image, [np.round(slab_corners).astype(np.int32)],
        True, _SLAB_EDGE_BGR, 2, cv2.LINE_AA,
    )

    if card is None:
        card_quad = np.zeros((4, 2), dtype=np.float32)
        borders_mm = tuple(_DEFAULT_BORDERS)
    else:
        h, w = card.shape[:2]
        # The card sits 9 mm from each side and 13 mm from the bottom, in a dark
        # well extending 1.5 mm beyond the card on every side.
        y_top = _SLAB_H_MM - _SLAB_CARD_INSET_BOTTOM_MM - CARD_H_MM
        card_mm = np.array(
            [
                [_SLAB_CARD_INSET_SIDE_MM, y_top],
                [_SLAB_CARD_INSET_SIDE_MM + CARD_W_MM, y_top],
                [_SLAB_CARD_INSET_SIDE_MM + CARD_W_MM, _SLAB_H_MM - _SLAB_CARD_INSET_BOTTOM_MM],
                [_SLAB_CARD_INSET_SIDE_MM, _SLAB_H_MM - _SLAB_CARD_INSET_BOTTOM_MM],
            ],
            dtype=np.float32,
        )
        well_mm = card_mm + np.array(
            [
                [-_SLAB_WELL_EXTEND_MM, -_SLAB_WELL_EXTEND_MM],
                [_SLAB_WELL_EXTEND_MM, -_SLAB_WELL_EXTEND_MM],
                [_SLAB_WELL_EXTEND_MM, _SLAB_WELL_EXTEND_MM],
                [-_SLAB_WELL_EXTEND_MM, _SLAB_WELL_EXTEND_MM],
            ],
            dtype=np.float32,
        )
        cv2.fillPoly(image, [np.round(_project_mm(well_mm, hmap)).astype(np.int32)], _SLAB_WELL_BGR)

        card_quad = _project_mm(card_mm, hmap).astype(np.float32)
        _composite(image, _with_alpha(card, h / CARD_H_MM), _transform(w, h, card_quad))
        borders_mm = tuple(_get_card_borders(card))

    if glare:
        _draw_slab_glare(image, hmap)

    if fill_frame:
        x0 = int(np.floor(slab_corners[:, 0].min()))
        x1 = int(np.ceil(slab_corners[:, 0].max()))
        y0 = int(np.floor(slab_corners[:, 1].min()))
        y1 = int(np.ceil(slab_corners[:, 1].max()))
        image = image[y0:y1, x0:x1]
        shift = np.array([x0, y0], dtype=np.float32)
        card_quad = card_quad - shift
        slab_corners = slab_corners - shift

    return Scene(
        image=image,
        quad=card_quad,
        px_per_mm=slab_px_h / _SLAB_H_MM,
        holder="slab",
        borders_mm=borders_mm,
        holder_quad=slab_corners.astype(np.float32),
    )


def place_camera(
    card: np.ndarray,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    focal_px: float = 1300.0,
    card_px: int = 800,
    canvas: tuple[int, int] = (1600, 1600),
    bg_bgr=(60, 90, 60),
) -> Scene:
    """Warp ``card`` onto a pinhole-projected quad and report ground truth.

    ``scene.quad`` is the projected card's own TL, TR, BR, BL; ``px_per_mm``,
    ``borders_mm`` and ``holder`` keep ``place``'s meanings so ``register_photo``
    can grade the quad. Uses the same alpha-composite path as ``place``.
    """
    canvas_h, canvas_w = int(canvas[0]), int(canvas[1])
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM

    quad = project_rect(
        CARD_W_MM, CARD_H_MM, pitch_deg, yaw_deg, roll_deg, focal_px, canvas, card_px
    )
    m = _transform(w, h, quad)
    image = np.full((canvas_h, canvas_w, 3), bg_bgr, dtype=np.uint8)
    _composite(image, _with_alpha(card, ppm), m)

    return Scene(
        image=image,
        quad=quad,
        px_per_mm=ppm,
        holder="none",
        borders_mm=tuple(_get_card_borders(card)),
    )


def nick_corner(card: np.ndarray, corner: str = "tl", size_mm: float = 1.5) -> np.ndarray:
    """Nick a corner by ``size_mm``: a 45-degree chip cut into the rounded corner.

    The chip is positioned so the silhouette's deepest deviation from the ideal 3 mm
    rounded corner is exactly ``size_mm``. The nicked region is marked with the
    module's sentinel colour and treated as transparent by ``place``; the returned
    array is 3-channel BGR like every other card.
    """
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM
    out = card[:, :, :3].copy()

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

    out[d < s] = _NICK_COLOR
    _register_borders(out, _get_card_borders(card))
    return out


def whiten_edge(card: np.ndarray, side: str = "l", frac: float = 0.3, seed: int = 0) -> np.ndarray:
    """Whiten ``frac`` of one side's border band (the band between card edge and frame)."""
    h, w = card.shape[:2]
    ppm = h / CARD_H_MM
    out = card[:, :, :3].copy()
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

    _register_borders(out, _get_card_borders(card))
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
    _composite(image, _with_alpha(c1, ppm), _transform(w, h, q1))

    q2 = _card_quad(w, h, canvas_w, canvas_h, angle_deg=5.0, tilt=0.0, offset=(550.0, 0.0))
    _composite(image, _with_alpha(c2, ppm), _transform(w, h, q2))

    return image
