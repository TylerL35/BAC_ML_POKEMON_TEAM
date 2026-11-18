"""The JPEG pictures the service writes for one photo.

Every picture a frontend renders comes out of here: the original, the registered
card outline drawn on the photo, the flattened canon, the centering overlay, and the
nine region close-ups.  Photo-sized pictures (original, outline, canon, centering)
are downscaled so their longest side is at most 1600 px; region close-ups to at most
512 px, as the spec's global constraints require.  All are JPEG, written into the
job's own ``files/`` folder.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cardlab.centering import canon_warp, draw_centering_overlay
from cardlab.regions import cut_regions

__all__ = ["write_photo_pictures"]

#: longest side, in px, for photo-sized pictures (original/outline/canon/centering).
PHOTO_MAX_SIDE = 1600
#: longest side, in px, for region close-ups.
REGION_MAX_SIDE = 512
_JPEG_QUALITY = 90


def _downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    """``img`` with its longest side capped at ``max_side`` (never upscaled)."""
    height, width = img.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return img
    scale = max_side / longest
    return cv2.resize(
        img,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _write(files_dir: Path, name: str, img: np.ndarray) -> str:
    """Write one JPEG into ``files_dir`` and return its file name."""
    files_dir.mkdir(parents=True, exist_ok=True)
    target = files_dir / name
    if not cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY]):
        raise OSError(f"failed to write picture: {target}")
    return name


def _draw_outline(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """A copy of ``img`` with the registered card quad drawn on it."""
    drawn = img.copy()
    points = np.asarray(quad, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(drawn, [points], isClosed=True, color=(0, 255, 0), thickness=3)
    return drawn


def write_photo_pictures(
    files_dir: Path,
    index: int,
    img: np.ndarray,
    result,
    settings,
) -> dict:
    """Write every picture for one photo; return the ``pictures`` dict.

    The returned dict is ``{"original", "outline", "canon", "centering",
    "regions": {region_name: name}}``; each value is the file name in ``files_dir``
    or ``None`` / missing when that picture cannot be made (the photo did not
    register, or its centering was not measured).
    """
    files_dir = Path(files_dir)
    prefix = f"p{index}"
    reg = result.reg
    registered = reg.quad is not None

    pictures = {
        "original": _write(
            files_dir, f"{prefix}_original.jpg", _downscale(img, PHOTO_MAX_SIDE)
        ),
        "outline": None,
        "canon": None,
        "centering": None,
        "regions": {},
    }

    if not registered:
        return pictures

    pictures["outline"] = _write(
        files_dir,
        f"{prefix}_outline.jpg",
        _downscale(_draw_outline(img, reg.quad), PHOTO_MAX_SIDE),
    )
    pictures["canon"] = _write(
        files_dir,
        f"{prefix}_canon.jpg",
        _downscale(canon_warp(img, reg.quad), PHOTO_MAX_SIDE),
    )

    if result.ctr is not None and result.ctr.reason is None:
        pictures["centering"] = _write(
            files_dir,
            f"{prefix}_centering.jpg",
            _downscale(draw_centering_overlay(img, reg, result.ctr), PHOTO_MAX_SIDE),
        )

    for tile in cut_regions(img, reg, settings):
        pictures["regions"][tile.name] = _write(
            files_dir,
            f"{prefix}_region_{tile.name}.jpg",
            _downscale(tile.image, REGION_MAX_SIDE),
        )
    return pictures
