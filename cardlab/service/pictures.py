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

__all__ = ["ATTENTION_PHOTO_REGIONS", "write_attention_picture", "write_photo_pictures"]

#: longest side, in px, for photo-sized pictures (original/outline/canon/centering).
PHOTO_MAX_SIDE = 1600
#: longest side, in px, for region close-ups.
REGION_MAX_SIDE = 512
#: how many of the job's heaviest regions the attention picture draws.
ATTENTION_PHOTO_REGIONS = 3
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


def _draw_attention(
    img: np.ndarray, boxes: dict, entries: list[dict]
) -> np.ndarray:
    """``img`` with each entry's region box filled, outlined and labelled by its weight.

    The fill's opacity grows with the token's share of the bag's attention (0.15 at the
    lightest drawn region, 0.40 at the heaviest), so the picture reads as a heat map
    without hiding the card underneath.
    """
    drawn = img.copy()
    peak = max((float(entry["weight"]) for entry in entries), default=0.0) or 1.0
    for entry in entries:
        box = boxes.get(entry.get("region"))
        if box is None:
            continue
        x0, y0, x1, y1 = (int(round(float(value))) for value in box[:4])
        share = max(0.0, float(entry["weight"])) / peak
        overlay = drawn.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 255), thickness=-1)
        alpha = 0.15 + 0.25 * share
        drawn = cv2.addWeighted(overlay, alpha, drawn, 1.0 - alpha, 0.0)
        cv2.rectangle(drawn, (x0, y0), (x1, y1), (0, 0, 255), thickness=3)
        cv2.putText(
            drawn,
            f"{entry.get('region')} {float(entry['weight']):.2f}",
            (x0 + 6, max(20, y0 + 26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
    return drawn


def write_attention_picture(
    files_dir: Path, images: list, results: list, attention: list | None
) -> str | None:
    """One attention picture for the job; ``None`` when there is nothing to draw.

    The photo is the one carrying the job's heaviest token (``attention`` is the
    predictor's token list, heaviest first); the regions drawn are that photo's heaviest
    ``ATTENTION_PHOTO_REGIONS`` tokens, filled by weight on the photo itself. The file
    name is what ``grade.attention_image`` reports, served by the existing
    ``GET /v1/jobs/{id}/files/{name}`` route.
    """
    entries = list(attention or ())
    if not entries:
        return None
    index = int(entries[0].get("photo_index", -1))
    if not 0 <= index < len(images) or index >= len(results):
        return None
    boxes: dict = {}
    for tile in getattr(results[index], "tiles", ()) or ():
        box = tile.get("native_box")
        if box is not None:
            boxes[str(tile.get("tile_name"))] = box
    drawn = [entry for entry in entries if int(entry.get("photo_index", -1)) == index]
    drawn = drawn[:ATTENTION_PHOTO_REGIONS]
    if not drawn or not boxes:
        return None
    return _write(
        Path(files_dir),
        # ``p<index>_<what>.jpg`` is the only shape ``GET /files/{name}`` serves, so the
        # picture follows it like every other one in this module.
        f"p{index}_attention.jpg",
        _downscale(_draw_attention(images[index], boxes, drawn), PHOTO_MAX_SIDE),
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
