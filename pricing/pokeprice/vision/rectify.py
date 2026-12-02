"""Find the card (or graded slab) in a photo and warp it to a canonical, front-on rectangle."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import config

SLAB_W, SLAB_H = 650, 1075
# Where the card window sits inside a PSA holder (fractions of the slab), used as a first guess.
SLAB_CARD_BOX = (0.085, 0.215, 0.915, 0.965)
SLAB_LABEL_BOX = (0.03, 0.02, 0.97, 0.21)


@dataclass
class Rectified:
    card: np.ndarray                 # BGR, CARD_W x CARD_H
    found: bool                      # False -> no outline found, whole image used
    kind: str                        # "card" | "slab"
    quad: np.ndarray | None          # outline in source-image pixels (tl, tr, br, bl)
    area_frac: float                 # outline area / image area
    px_per_mm: float                 # source resolution on the card; low values make defect features unreliable
    slab: np.ndarray | None = None   # BGR, SLAB_W x SLAB_H when kind == "slab"
    label: np.ndarray | None = None  # slab label crop


def _order(pts: np.ndarray) -> np.ndarray:
    """Corners in clockwise order (as seen in the image), starting from the one nearest the top-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(pts.sum(1).argmin()), axis=0)


def _sides(q: np.ndarray) -> tuple[float, float]:
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return float(w), float(h)


def _candidates(small: np.ndarray):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    masks = []
    for lo, hi in ((30, 90), (60, 160)):
        e = cv2.Canny(blur, lo, hi)
        masks.append(cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks += [otsu, 255 - otsu]
    sat = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1], (5, 5), 0)
    _, sat_m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks += [sat_m, 255 - sat_m]
    # Distance from the background colour (sampled on the image rim).
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    rim = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3), lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
    dist = np.linalg.norm(lab - np.median(rim, axis=0), axis=2)
    bg = (dist > max(12.0, 2.5 * float(np.median(np.abs(dist - np.median(dist)))))).astype(np.uint8) * 255
    masks.append(cv2.morphologyEx(bg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    for m in masks:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            yield c


def _refine(quad: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """Re-fit each side as a straight line through the outline points along it, ignoring the rounded
    corners (polygon approximation cuts those corners and shrinks the card)."""
    pts = hull.reshape(-1, 2).astype(np.float32)
    # Densify: a convex hull keeps only a few vertices on straight sides.
    dense = []
    for p0, p1 in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(int(np.linalg.norm(p1 - p0) // 3), 1)
        dense.append(p0 + (p1 - p0) * np.linspace(0, 1, n, endpoint=False)[:, None])
    pts = np.concatenate(dense)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1:
            return quad
        d /= length
        rel = pts - a
        along = rel @ d
        across = np.abs(rel @ np.array([-d[1], d[0]], np.float32))
        sel = pts[(along > 0.15 * length) & (along < 0.85 * length) & (across < 0.04 * length)]
        if len(sel) < 8:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]     # corner i joins side i-1 and side i
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        t = np.linalg.solve(A, p2 - p1)
        out.append(p1 + t[0] * d1)
    out = np.array(out, np.float32)
    return out if np.abs(out - quad).max() < 0.08 * max(_sides(quad)) else quad


def find_quad(img: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Return the outline of the largest card/slab-shaped rectangle and its area fraction."""
    h, w = img.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
    if scale >= 1:
        scale = 1.0
    sh, sw = small.shape[:2]
    best, best_score = None, 0.0
    for c in _candidates(small):
        area = cv2.contourArea(c)
        if area < 0.08 * sh * sw:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        quad = None
        for eps in (0.02, 0.035, 0.05):
            approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                quad = _order(approx)
                break
        if quad is None:
            quad = _order(cv2.boxPoints(cv2.minAreaRect(hull)))
        qa = cv2.contourArea(quad)
        if qa <= 0 or hull_area / qa < 0.88:
            continue
        qw, qh = _sides(quad)
        aspect = min(qw, qh) / max(qw, qh)
        if not (0.54 <= aspect <= 0.80):
            continue
        # Reject a "rectangle" that is just the image frame.
        if qa > 0.985 * sh * sw:
            continue
        aspect_fit = 1.0 - min(abs(aspect - config.CARD_ASPECT), abs(aspect - config.SLAB_ASPECT)) / 0.12
        score = qa * (0.85 + 0.15 * max(aspect_fit, 0.0)) * (hull_area / qa)
        if score > best_score:
            best, best_score, best_hull = quad, score, hull
    if best is None:
        return None, 0.0
    best = _refine(best, best_hull)
    return best / scale, float(cv2.contourArea(best) / (sh * sw))


def _warp(img: np.ndarray, quad: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    qw, qh = _sides(quad)
    if qw > qh:  # landscape photo of a portrait card: rotate so the long side is vertical
        quad = np.roll(quad, -1, axis=0)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (out_w, out_h), flags=cv2.INTER_CUBIC)


def _crop_frac(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(y0 * h): int(y1 * h), int(x0 * w): int(x1 * w)]


def rectify(img: np.ndarray, scale: int = 1) -> Rectified:
    """Rectify the card in a BGR photo.  `scale` > 1 returns a larger card image (useful for OCR)."""
    cw, ch = config.CARD_W * scale, config.CARD_H * scale
    h, w = img.shape[:2]
    quad, area_frac = find_quad(img)
    if quad is None:
        # Tight crops / scans: treat the frame as the card, upright.
        full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        aspect = min(w, h) / max(w, h)
        kind = "slab" if aspect < 0.66 and aspect > 0.5 else "card"
        quad, area_frac, found = full, 1.0, False
    else:
        qw, qh = _sides(quad)
        kind = "slab" if min(qw, qh) / max(qw, qh) < 0.66 else "card"
        found = True
    long_side = max(_sides(quad))
    if kind == "card":
        return Rectified(_warp(img, quad, cw, ch), found, "card", quad, area_frac, long_side / 88.0)

    slab = _warp(img, quad, SLAB_W * scale, SLAB_H * scale)
    label = _crop_frac(slab, SLAB_LABEL_BOX)
    window = _crop_frac(slab, SLAB_CARD_BOX)
    inner, inner_frac = find_quad(window)
    if inner is not None and inner_frac > 0.6:
        iw, ih = _sides(inner)
        if abs(min(iw, ih) / max(iw, ih) - config.CARD_ASPECT) < 0.05 and ih > iw:
            window_card = _warp(window, inner, cw, ch)
            return Rectified(window_card, found, "slab", quad, area_frac, long_side / 136.5, slab, label)
    card = cv2.resize(window, (cw, ch), interpolation=cv2.INTER_CUBIC)
    return Rectified(card, found, "slab", quad, area_frac, long_side / 136.5, slab, label)


def load_bgr(path_or_bytes) -> np.ndarray:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, np.uint8)
    else:
        arr = np.fromfile(str(path_or_bytes), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img
