"""Blur scoring. Run on the crop (before canvas padding) so flat padding doesn't skew scores."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BlurResult:
    lap_var: float
    tenengrad: float
    is_blurry: bool


def _normalize(img: np.ndarray, long_side: int) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    scale = long_side / max(h, w)
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)
    return gray


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def score_blur(img: np.ndarray, long_side: int = 800, threshold: float = 100.0) -> BlurResult:
    gray = _normalize(img, long_side)
    lv = laplacian_variance(gray)
    return BlurResult(lap_var=lv, tenengrad=tenengrad(gray), is_blurry=lv < threshold)
