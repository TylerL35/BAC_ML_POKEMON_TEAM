"""Place a crop centered on a fixed-size square canvas (downscale only, never upscale)."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CenterResult:
    image: np.ndarray
    scale: float
    offset: tuple[int, int]  # x, y of the crop's top-left on the canvas


def center_on_canvas(
    crop: np.ndarray, canvas_size: int = 1024, fill_bgr: tuple[int, int, int] = (128, 128, 128)
) -> CenterResult:
    h, w = crop.shape[:2]
    scale = min(1.0, canvas_size / max(h, w))
    if scale < 1.0:
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    h, w = crop.shape[:2]

    canvas = np.empty((canvas_size, canvas_size, 3), dtype=np.uint8)
    canvas[:] = fill_bgr
    x, y = (canvas_size - w) // 2, (canvas_size - h) // 2
    canvas[y : y + h, x : x + w] = crop
    return CenterResult(canvas, scale, (x, y))
