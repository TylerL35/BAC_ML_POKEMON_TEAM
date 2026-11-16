"""Measure visible condition / deformity signals on a rectified card image.

These are classical-vision measurements, chosen because they map to how graders describe
cards (centering, corners, edges, surface).  They are noisy on low-resolution listing
photos, so every measurement comes with photo-quality features the price model can use
to discount it.
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import config

FEATURES = [
    "centering_lr", "centering_tb", "centering_found",
    "corner_wear_max", "corner_wear_mean", "edge_wear_max", "edge_wear_mean",
    "surface_roughness", "scratch_lines", "crease_score",
    "sharpness", "glare_frac", "brightness", "is_back", "px_per_mm", "outline_found",
]

W, H = config.CARD_W, config.CARD_H
CORNER_R = 30            # 3 mm corner radius
INSET = 3                # ignore the outermost pixels (rectification slop / background bleed)
BAND = 6                 # width of the edge band inspected for wear (stays clear of the text in the bottom border)


def _rounded_mask(inset: int) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    r = max(CORNER_R - inset, 1)
    cv2.rectangle(m, (inset + r, inset), (W - inset - r, H - inset), 255, -1)
    cv2.rectangle(m, (inset, inset + r), (W - inset, H - inset - r), 255, -1)
    for cx, cy in ((inset + r, inset + r), (W - inset - r, inset + r), (inset + r, H - inset - r), (W - inset - r, H - inset - r)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    return m


_EDGE_BAND = cv2.subtract(_rounded_mask(INSET), _rounded_mask(INSET + BAND)) > 0


def _border_width(lab: np.ndarray, side: str) -> float | None:
    """Distance (px) from a card edge to where the uniform border ends and the frame/art begins.

    Measured independently along many lines perpendicular to the edge.  Small print inside the
    border (set code, copyright line) ends the border early on the lines it touches, so the
    result is a high percentile over lines rather than the median.
    """
    depth = int(0.16 * (W if side in "lr" else H))
    if side == "l":
        strip = lab[int(0.15 * H): int(0.85 * H), :depth].transpose(1, 0, 2)
    elif side == "r":
        strip = lab[int(0.15 * H): int(0.85 * H), W - depth:][:, ::-1].transpose(1, 0, 2)
    elif side == "t":
        strip = lab[:depth, int(0.15 * W): int(0.85 * W)]
    else:
        strip = lab[H - depth:, int(0.15 * W): int(0.85 * W)][::-1]
    # strip: (depth into card, position along edge, 3).  Smooth along the edge, then a little in depth.
    strip = cv2.blur(np.ascontiguousarray(strip), (9, 1))
    strip = cv2.GaussianBlur(strip, (1, 3), 0)[:, ::4]
    ref = np.median(strip[4:12], axis=0)                       # border colour just inside the edge, per line
    dist = np.linalg.norm(strip - ref, axis=2)                 # (depth, lines)
    thr = np.maximum(10.0, 6.0 * (np.median(dist[4:12], axis=0) + 1e-3))
    over = dist > thr
    run = over[12:-2] & over[13:-1] & over[14:]                # three consecutive rows past the threshold
    found = run.any(axis=0)
    if found.mean() < 0.5:
        return None
    widths = run.argmax(axis=0)[found] + 12
    return float(np.percentile(widths, 85))


def border_widths(card: np.ndarray) -> dict:
    """Border width in px on each side ('l','r','t','b'); None where no clear border was found."""
    if card.shape[1] != W or card.shape[0] != H:
        card = cv2.resize(card, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB).astype(np.float32)
    return {s: _border_width(lab, s) for s in "lrtb"}


def centering(card: np.ndarray, ref_borders: dict | None = None) -> dict:
    """Centering as graders quote it: the larger border's share, 50 (perfect) .. 100.

    Card designs are not symmetric (the bottom border of a Scarlet & Violet card is wider than
    the top by design), so when the borders of the card's clean reference scan are supplied the
    measurement is the *shift* relative to that reference.  Without a reference, left/right is
    measured assuming a symmetric design and top/bottom is left unknown.
    """
    b = border_widths(card)
    ref = ref_borders or {}
    out = {"centering_lr": np.nan, "centering_tb": np.nan, "centering_found": 0.0}
    ok = 0
    for key, (p, q) in (("centering_lr", "lr"), ("centering_tb", "tb")):
        if not (b[p] and b[q]):
            continue
        if ref.get(p) and ref.get(q):
            shift = ((b[p] - b[q]) - (ref[p] - ref[q])) / 2.0
            nominal = (ref[p] + ref[q]) / 2.0
        elif key == "centering_lr":
            shift, nominal = (b[p] - b[q]) / 2.0, (b[p] + b[q]) / 2.0
        else:
            continue
        out[key] = float(min(50.0 + 50.0 * abs(shift) / nominal, 100.0))
        ok += 1
    out["centering_found"] = ok / 2.0
    return out


def _strip_bad(L: np.ndarray, chroma: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Wear mask for one edge strip (rows = depth into the card, cols = position along the edge).

    The border colour varies along a card (foil gradients, lighting), so each pixel is compared
    with the border a little further in (`inner`, same layout) at the same position along the
    edge.  Wear starts at the edge, so the inner border is the better "unworn" reference even
    when a whole edge is whitened.
    """
    col = np.percentile(inner, 85, axis=0)     # bright side: skips the dark small print in the bottom border
    pad = 30
    padded = np.pad(col, pad, mode="reflect")
    ref = np.array([np.median(padded[i: i + 2 * pad + 1]) for i in range(len(col))], np.float32)
    noise = float(np.median(np.abs(col - ref))) + 1.0
    white = (L > ref + max(28.0, 5 * noise)) & (chroma < 16.0)
    dark = L < ref - max(45.0, 7 * noise)
    return white | dark


def wear_regions(card: np.ndarray) -> dict:
    """Fraction of worn-looking pixels in each of 4 corners (c_*) and 4 edges (e_*): pixels far brighter
    (and colourless) or far darker than the border around them."""
    if card.shape[1] != W or card.shape[0] != H:
        card = cv2.resize(card, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    k, a, b = 70, INSET, INSET + BAND
    ia, ib = 10, 21                                  # inner-border reference rows, still outside the frame
    strips = {
        "e_t": (slice(a, b), slice(k, W - k), slice(ia, ib), slice(k, W - k), False),
        "e_b": (slice(H - b, H - a), slice(k, W - k), slice(H - ib, H - ia), slice(k, W - k), False),
        "e_l": (slice(k, H - k), slice(a, b), slice(k, H - k), slice(ia, ib), True),
        "e_r": (slice(k, H - k), slice(W - b, W - a), slice(k, H - k), slice(W - ib, W - ia), True),
    }
    frac = {}
    for name, (ys, xs, iys, ixs, vertical) in strips.items():
        l, c, inner = L[ys, xs], chroma[ys, xs], L[iys, ixs]
        if vertical:
            l, c, inner = l.T, c.T, inner.T
        frac[name] = float(_strip_bad(l, c, inner).mean())
    corners = {
        "c_tl": (slice(0, k), slice(0, k)), "c_tr": (slice(0, k), slice(W - k, W)),
        "c_bl": (slice(H - k, H), slice(0, k)), "c_br": (slice(H - k, H), slice(W - k, W)),
    }
    for name, sl in corners.items():
        m = _EDGE_BAND[sl]
        l, c = L[sl][m], chroma[sl][m]
        ref = float(np.median(l))
        noise = float(np.median(np.abs(l - ref))) + 1.0
        bad = ((l > ref + max(28.0, 5 * noise)) & (c < 16.0)) | (l < ref - max(45.0, 7 * noise))
        frac[name] = float(bad.mean())
    return frac


def _wear(card: np.ndarray, ref_wear: dict | None = None) -> dict:
    """Summarise wear; artwork that legitimately crosses the border (full-art and ex cards) is
    discounted by subtracting what the clean reference scan shows in the same region."""
    frac = wear_regions(card)
    if ref_wear:
        frac = {k: max(v - 1.5 * ref_wear.get(k, 0.0) - (0.02 if ref_wear.get(k, 0.0) > 0.01 else 0.0), 0.0)
                for k, v in frac.items()}
    cs = [v for n, v in frac.items() if n.startswith("c_")]
    es = [v for n, v in frac.items() if n.startswith("e_")]
    return {
        "corner_wear_max": max(cs), "corner_wear_mean": float(np.mean(cs)),
        "edge_wear_max": max(es), "edge_wear_mean": float(np.mean(es)),
    }


def _surface(card: np.ndarray) -> dict:
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    inner = gray[60: H - 60, 50: W - 50]
    # Thin bright structures (scratches, print lines, scuffs) pop out of a white top-hat.
    tophat = cv2.morphologyEx(inner, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    rough = float(tophat.mean())
    _, thin = cv2.threshold(tophat, 40, 255, cv2.THRESH_BINARY)
    lines = cv2.HoughLinesP(thin, 1, np.pi / 180, threshold=60, minLineLength=90, maxLineGap=6)
    n_scratch, crease = 0, 0.0
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 90
            if 8 < ang < 82:                      # card art/frames are axis-aligned; damage rarely is
                n_scratch += 1
                crease = max(crease, float(np.hypot(x2 - x1, y2 - y1)) / W)
    return {"surface_roughness": rough, "scratch_lines": float(min(n_scratch, 50)), "crease_score": crease}


def _photo(card: np.ndarray) -> dict:
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    glare = float(((hsv[..., 2] > 248) & (hsv[..., 1] < 25)).mean())
    blue = float(((hsv[..., 0] > 100) & (hsv[..., 0] < 128) & (hsv[..., 1] > 90)).mean())
    return {
        "sharpness": float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var())),
        "glare_frac": glare,
        "brightness": float(gray.mean()) / 255.0,
        "is_back": float(blue > 0.45),
    }


def reference_profile(scan: np.ndarray) -> dict:
    """What a clean scan of a card looks like to these measurements (borders + border-crossing art)."""
    return {"borders": border_widths(scan), "wear": wear_regions(scan)}


def condition_features(card: np.ndarray, px_per_mm: float = np.nan, outline_found: bool = True,
                       ref: dict | None = None) -> dict:
    """All condition features for one rectified, upright card image (BGR; resized internally).

    ref: reference_profile() of the card's clean scan; calibrates centering and wear.
    """
    if card.shape[1] != W or card.shape[0] != H:
        card = cv2.resize(card, (W, H), interpolation=cv2.INTER_AREA)
    ref = ref or {}
    out = {}
    out.update(centering(card, ref.get("borders")))
    out.update(_wear(card, ref.get("wear")))
    out.update(_surface(card))
    out.update(_photo(card))
    out["px_per_mm"] = float(px_per_mm)
    out["outline_found"] = float(outline_found)
    return out
