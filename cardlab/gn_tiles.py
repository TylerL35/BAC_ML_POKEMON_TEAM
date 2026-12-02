"""GraderNet step 2: the images one token feeds the network, and their cache.

A token is one gradable region tile of one photo (:class:`cardlab.gn_data.TokenRef`).
For each token this module produces a **pair** of ``INPUT_PX`` squares: the photo crop
and the same region of the card's pristine reference, both cut with
:func:`cardlab.regions.cut_regions`, masked outside the card, oriented by
:func:`cardlab.embed.prepare_tile` (so frozen and fine-tuned runs see the same crops),
and resized to ``INPUT_PX``. Reference pairing is what teaches the network *what is
different from a perfect copy* instead of *which card this is* (spec §3.2).

Alignment: ``cardlab recenter`` stores ``ctr_affine`` as the **reference-canon ->
photo-canon** affine (``centering.Alignment.affine``), so :func:`reference_canon`
applies it **directly** (not its inverse) to land the reference's artwork where the
photo's artwork is. Only fronts whose ``ctr_method`` is ``"align"`` get a warped
reference; every other token gets the unaligned canon and ``ref_aligned = False``.

Ring mask: the card mask is dilated by ``ring_mm`` of tile height (default 0.5 mm)
before ``prepare_tile``, so outward nicks stay visible while slab plastic beyond the
ring becomes the neutral grey 128 that ``prepare_tile`` writes (spec §3.6.1). The
reference tile uses the same dilation so both crops of a pair are prepared alike.

Holder augmentation (:func:`holder_augment`) is training-only and never changes
geometry: on non-slab tiles, with p = 0.3, a slab-like glare band, haze and a mild
contrast loss; on slab tiles, with p = 0.2, an unsharp mask and dehaze. Holder type is
never a model input -- it only decides which augmentation branch runs (§3.6.2).

The cache (:class:`TokenCache`) holds one `.npz` per photo with every token of that
photo, each ``INPUT_PX`` square as one quality-95 JPEG per BGR channel (grayscale
JPEG has no chroma subsampling, so a round trip keeps the card's saturated art; a
single colour JPEG at the same quality does not). :func:`build_cache` reads every
photo once and reports what it could not do (``missing_photo``, ``uncuttable``,
``no_reference``) so a thin corpus is counted rather than silently dropped.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import threading
import zipfile
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pandas as pd

from cardlab.embed import KIND, _join_registration, edge_chunks, prepare_tile
from cardlab.pristine import load_pristine
from cardlab.register import Registration, from_row
from cardlab.regions import RegionTile, cut_regions
from cardlab.synth import add_glare

if TYPE_CHECKING:  # gn_data imports the grader (sklearn); keep this module light.
    from cardlab.config import Settings
    from cardlab.gn_data import Bag, TokenRef

__all__ = [
    "INPUT_PX",
    "RING_MM",
    "TokenCache",
    "TokenImages",
    "build_cache",
    "holder_augment",
    "reference_canon",
    "reference_tiles",
    "ring_px",
    "to_square",
    "token_images",
]

#: every token image handed to the encoder is this many pixels square.
INPUT_PX = 224
#: the card mask is grown by this much (mm) before the outside is greyed.
RING_MM = 0.5
#: the card is 63 x 88 mm; the canonical boxes are fractions of that.
CARD_H_MM = 88.0
#: the neutral grey ``embed.prepare_tile`` paints outside the card.
CARD_GREY = 128
#: glare band height, as a fraction of the tile height (a slab-like streak).
_GLARE_BAND = (0.06, 0.20)
#: holder augmentation: (probability, non-slab) / (probability, slab).
_NON_SLAB_P = 0.3
_SLAB_P = 0.2
#: JPEG settings for the cache: quality 95 (the cache stores one grayscale JPEG per
#: channel, so there is no chroma subsampling step to configure).
_JPEG_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
#: the token images are BGR uint8 squares.
_CHANNELS = 3

_GREY_SQUARE = np.full((INPUT_PX, INPUT_PX, 3), CARD_GREY, dtype=np.uint8)
_ALIGNED_METHOD = "align"
_FRONT = "front"
_BACK = "back"


@dataclass
class TokenImages:
    """One token's encoder-ready images: the photo crops and their reference mates.

    ``photo`` and ``ref`` are parallel lists of ``INPUT_PX`` squares: one entry for a
    corner or ``surface_art``, one per ``edge_chunks`` square for an edge. A missing
    reference gives grey 128 ``ref`` images with ``ref_available = False``;
    ``ref_aligned`` says whether ``ctr_affine`` was applied to the reference.
    """

    photo: list[np.ndarray]
    ref: list[np.ndarray]
    ref_available: bool
    ref_aligned: bool


# ---------------------------------------------------------------- geometry helpers
def _tile_height_mm(tile: RegionTile) -> float:
    """The tile box's height in mm, from its canonical (card-relative) box."""
    return (tile.canonical_box[3] - tile.canonical_box[1]) * CARD_H_MM


def ring_px(tile: RegionTile, ring_mm: float = RING_MM) -> int:
    """The ring width in tile pixels: ``ring_mm`` at the tile's px-per-mm, at least 1.

    ``_tile_height_mm`` measures the box's height, so the pixel axis must be the box's
    height too (``native_box[3] - native_box[1]``). ``tile.px`` is the *short* side, which
    is the height only for corners and top/bottom edges: for the full-height ``edge_l``/
    ``edge_r`` strips it would give 0 px, and for the wide ``surface_art`` box it would
    under-dilate. The floor of 1 px keeps the ring present on regions whose height is
    below one ring pixel at their resolution.
    """
    height_mm = _tile_height_mm(tile)
    if height_mm <= 0.0 or float(ring_mm) <= 0.0:
        return 0
    height_px = tile.native_box[3] - tile.native_box[1]
    return max(1, int(round(float(ring_mm) * height_px / height_mm)))


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Grow a boolean mask by ``radius`` pixels with an elliptical kernel."""
    radius = int(radius)
    if radius <= 0:
        return np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    grown = cv2.dilate(np.asarray(mask, dtype=np.uint8), kernel)
    return grown.astype(bool)


def to_square(img: np.ndarray, size: int = INPUT_PX) -> np.ndarray:
    """Pad ``img`` to a square with grey 128 (centred), then resize to ``size``.

    The short side is centred, so no card content is cropped and the padded image is
    the same square for every tile; the resize is ``INTER_AREA`` when shrinking.
    """
    img = np.asarray(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"to_square expects a 2-D or 3-D image, got shape {img.shape}")
    height, width = img.shape[:2]
    side = max(height, width)
    shape = (side, side) if img.ndim == 2 else (side, side, img.shape[2])
    out = np.full(shape, CARD_GREY, dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    out[top:top + height, left:left + width] = img
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(out, (int(size), int(size)), interpolation=interpolation)


def _token_arrays(tile: RegionTile, ring_mm: float) -> list[np.ndarray]:
    """The tile's ``INPUT_PX`` squares: ring mask, prepare_tile, then one per chunk."""
    grown = dataclasses.replace(tile, mask=_dilate(tile.mask, ring_px(tile, ring_mm)))
    prepared = prepare_tile(grown)
    cuts = edge_chunks(prepared) if KIND.get(tile.name) == "edge" else [prepared]
    return [to_square(cut) for cut in cuts]


def _affine(value: object) -> np.ndarray | None:
    """A stored ``ctr_affine`` (6 finite floats, flat or 2 x 3) as a 2 x 3 matrix."""
    if value is None:
        return None
    try:
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if flat.shape != (6,) or not np.isfinite(flat).all():
        return None
    return flat.reshape(2, 3)


def reference_canon(pristine_canon: np.ndarray, affine: np.ndarray | None) -> np.ndarray:
    """The pristine canon warped so its artwork lands where the photo's artwork is.

    ``affine`` is the photo's ``ctr_affine``: ``centering.Alignment.affine``, the
    **reference-canon -> photo-canon** map, so it is applied **directly** (its inverse
    would push the reference the wrong way, twice the misalignment). ``None`` (or a
    matrix that is not 6 finite numbers) returns the canon unchanged.
    """
    canon = np.asarray(pristine_canon)
    matrix = _affine(affine)
    if matrix is None:
        return canon
    height, width = canon.shape[:2]
    return cv2.warpAffine(
        canon,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(CARD_GREY, CARD_GREY, CARD_GREY),
    )


def reference_tiles(canon: np.ndarray, settings: "Settings") -> dict[str, RegionTile]:
    """Cut the nine regions from a canon, registered to the canon's own corners.

    ``cut_regions`` places its boxes in the native-warp frame of a registration quad;
    a canon has no photo registration, so the quad is the canon rectangle itself.
    """
    image = np.asarray(canon)
    height, width = image.shape[:2]
    quad = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
    )
    registration = Registration(
        quad=quad,
        native_w=width,
        native_h=height,
        warp=None,
        orientation=None,
        holder="unknown",
        is_back=None,
        identity_score=None,
        aspect_error=None,
        register_quality=1.0,
        register_reason=None,
    )
    return {tile.name: tile for tile in cut_regions(image, registration, settings)}


# ---------------------------------------------------------------- one token
def token_images(
    token: "TokenRef",
    photo_img: np.ndarray,
    reg_row: Mapping,
    card_canon: np.ndarray | None,
    back_canon: np.ndarray | None,
    settings: "Settings",
    ring_mm: float = RING_MM,
) -> TokenImages | None:
    """The photo/reference image pair of one token, or ``None`` when it cannot be cut.

    ``reg_row`` is a manifest or measured row with the registration geometry
    (``quad_xy``/``native_w``/``native_h``) and the centering columns; ``card_canon``
    is the front's pristine canon (1024 x 1430) and ``back_canon`` the back
    reference. A missing reference is not fatal: the token still carries grey 128
    ``ref`` images and is flagged ``ref_available = False``.
    """
    registration = from_row(reg_row)
    if registration.quad is None:
        return None
    tiles = {tile.name: tile for tile in cut_regions(photo_img, registration, settings)}
    tile = tiles.get(token.tile_name)
    if tile is None:
        return None
    photo = _token_arrays(tile, ring_mm)
    if not photo:
        return None

    canon = card_canon if token.side != _BACK else back_canon
    if canon is None:
        return TokenImages(
            photo=photo,
            ref=[_GREY_SQUARE.copy() for _ in photo],
            ref_available=False,
            ref_aligned=False,
        )

    matrix = _affine(reg_row.get("ctr_affine"))
    method = reg_row.get("ctr_method")
    aligned = (
        token.side == _FRONT
        and isinstance(method, str)
        and method == _ALIGNED_METHOD
        and matrix is not None
    )
    ref_tile = reference_tiles(reference_canon(canon, matrix if aligned else None), settings).get(
        token.tile_name
    )
    if ref_tile is None:
        return None
    ref = _token_arrays(ref_tile, ring_mm)
    if len(ref) != len(photo):  # an edge's chunk count must match the photo's
        return None
    return TokenImages(photo=photo, ref=ref, ref_available=True, ref_aligned=aligned)


# ---------------------------------------------------------------- augmentation
def _contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """Scale contrast about mid-grey 128 (the masked background stays neutral)."""
    out = (img.astype(np.float32) - 128.0) * float(factor) + 128.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def holder_augment(img: np.ndarray, is_slab: bool, rng: np.random.Generator) -> np.ndarray:
    """Holder-domain augmentation of one ``INPUT_PX`` square; never changes geometry.

    Non-slab tiles, p = 0.3: a slab-like glare band (``synth.add_glare``), haze (blend
    toward white 5-15 %) and a mild contrast loss (x 0.85-0.95), so a raw card looks
    like the slab photos the labels come from. Slab tiles, p = 0.2: a mild unsharp
    mask (amount 0.3-0.6) and dehaze (contrast x 1.05-1.15). Shape, dtype and the
    position of every edge are preserved: the glare band spans the full tile width,
    and haze/contrast are per-pixel maps.
    """
    out = np.asarray(img).copy()
    if is_slab:
        if rng.random() >= _SLAB_P:
            return out
        amount = float(rng.uniform(0.3, 0.6))
        blurred = cv2.GaussianBlur(out, (0, 0), 1.0).astype(np.float32)
        sharpened = out.astype(np.float32) * (1.0 + amount) - blurred * amount
        out = np.clip(sharpened, 0.0, 255.0).astype(np.uint8)
        return _contrast(out, rng.uniform(1.05, 1.15))

    if rng.random() >= _NON_SLAB_P:
        return out
    height, width = out.shape[:2]
    band = max(1, int(round(rng.uniform(*_GLARE_BAND) * height)))
    top = int(rng.integers(0, max(1, height - band + 1)))
    out = add_glare(out, (0, top, width, top + band))
    haze = float(rng.uniform(0.05, 0.15))
    hazed = out.astype(np.float32) * (1.0 - haze) + 255.0 * haze
    return _contrast(np.clip(hazed, 0.0, 255.0).astype(np.uint8), rng.uniform(0.85, 0.95))


# ---------------------------------------------------------------- cache
def _safe_name(photo_id: str) -> str:
    """A photo id usable as a unique file name (``x:1:0`` -> ``x_1_0-<hash>``).

    The readable part collapses punctuation (``:``/``/``), so a short digest of the
    full id is appended: two ids that collapse alike must not share one cache file.
    """
    text = str(photo_id)
    readable = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in text)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"{readable.strip('._') or 'photo'}-{digest}"


def _encode(img: np.ndarray) -> list[np.ndarray]:
    """One ``INPUT_PX`` square as q95 JPEG bytes per BGR channel (flat uint8 arrays).

    A single colour JPEG at quality 95 subsamples chroma (4:2:0 by default) and its
    YCbCr round trip shifts saturated pixels by more than 8 levels; one grayscale
    JPEG per channel keeps the luma ringing only, so a round trip stays within that.
    """
    image = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    planes = [image] if image.ndim == 2 else [image[..., c] for c in range(image.shape[2])]
    buffers: list[np.ndarray] = []
    for plane in planes:
        ok, buffer = cv2.imencode(".jpg", np.ascontiguousarray(plane), _JPEG_PARAMS)
        if not ok:
            raise ValueError("cv2.imencode could not encode a token image as JPEG")
        buffers.append(buffer.reshape(-1))
    return buffers


def _decode(buffer: np.ndarray) -> np.ndarray | None:
    """One channel's JPEG bytes as a 2-D uint8 plane, or ``None`` when unreadable."""
    return cv2.imdecode(np.asarray(buffer, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def _decode_image(arrays: dict[str, np.ndarray], prefix: str) -> np.ndarray | None:
    """The BGR image stored as ``prefix_<channel>`` planes, or ``None`` if incomplete."""
    planes = []
    for channel in range(_CHANNELS):
        key = f"{prefix}_{channel}"
        if key not in arrays:
            return None
        plane = _decode(arrays[key])
        if plane is None:
            return None
        planes.append(plane)
    return np.dstack(planes)


class _LazyArrays(Mapping):
    """A photo's npz arrays read one key at a time.

    ``NpzFile`` decompresses an array only when the key is accessed, so a reader
    that holds the open file turns :func:`_decode_image` into a one-tile read
    instead of a whole-file one.
    """

    def __init__(self, data: np.lib.npyio.NpzFile):
        self._data = data

    def __getitem__(self, key: str) -> np.ndarray:
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._data.files

    def __iter__(self):
        return iter(self._data.files)

    def __len__(self) -> int:
        return len(self._data.files)


@dataclass
class _Entry:
    """One tile's cached images, as read back from a photo's npz."""

    name: str
    photo: list[np.ndarray]
    ref: list[np.ndarray]
    ref_available: bool
    ref_aligned: bool


class TokenCache:
    """One ``.npz`` per photo holding every cached token's photo/reference images.

    Images are JPEG-encoded at quality 95. ``put`` merges into the photo's file (so
    the tiles of one photo can be written one at a time) and replaces an existing
    entry atomically; ``get`` returns ``None`` for a photo or tile that is not cached.
    """

    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, photo_id: str) -> Path:
        return self.root / f"{_safe_name(photo_id)}.npz"

    def _arrays(self, photo_id: str) -> dict[str, np.ndarray] | None:
        """Every array of the photo's npz, or ``None`` when it is absent or unreadable."""
        path = self._path(photo_id)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return {key: data[key] for key in data.files}
        except (OSError, ValueError, KeyError):
            return None

    def _entries(self, photo_id: str) -> list[_Entry]:
        """The tile entries stored for ``photo_id`` (empty when nothing is cached)."""
        arrays = self._arrays(photo_id)
        if arrays is None or "names" not in arrays:
            return []
        entries: list[_Entry] = []
        counts = arrays.get("counts", np.zeros(0, np.int32))
        available = arrays.get("ref_available", np.zeros(0, bool))
        aligned = arrays.get("ref_aligned", np.zeros(0, bool))
        if len(counts) != len(arrays["names"]) or len(available) != len(counts):
            return []  # a truncated file reads as "not cached" rather than crashing
        for index, name in enumerate(arrays["names"]):
            count = int(counts[index])
            photo = [_decode_image(arrays, f"p_{index}_{j}") for j in range(count)]
            ref = [_decode_image(arrays, f"r_{index}_{j}") for j in range(count)]
            if any(image is None for image in photo + ref):
                continue
            entries.append(
                _Entry(str(name), photo, ref, bool(available[index]), bool(aligned[index]))
            )
        return entries

    def put(self, photo_id: str, tile_name: str, images: TokenImages) -> None:
        """Store (or replace) one tile's images in its photo's npz."""
        if len(images.photo) != len(images.ref):
            raise ValueError(
                "TokenCache.put: photo and ref must be parallel lists "
                f"({len(images.photo)} != {len(images.ref)})"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        entries = [e for e in self._entries(photo_id) if e.name != str(tile_name)]
        entries.append(
            _Entry(
                str(tile_name),
                list(images.photo),
                list(images.ref),
                bool(images.ref_available),
                bool(images.ref_aligned),
            )
        )
        arrays: dict[str, np.ndarray] = {
            "names": np.array([e.name for e in entries], dtype=str),
            "counts": np.array([len(e.photo) for e in entries], dtype=np.int32),
            "ref_available": np.array([e.ref_available for e in entries], dtype=bool),
            "ref_aligned": np.array([e.ref_aligned for e in entries], dtype=bool),
        }
        for index, entry in enumerate(entries):
            for position, image in enumerate(entry.photo):
                for channel, buffer in enumerate(_encode(image)):
                    arrays[f"p_{index}_{position}_{channel}"] = buffer
            for position, image in enumerate(entry.ref):
                for channel, buffer in enumerate(_encode(image)):
                    arrays[f"r_{index}_{position}_{channel}"] = buffer
        path = self._path(photo_id)
        temporary = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        )
        np.savez(temporary, **arrays)
        os.replace(temporary, path)

    def _entry(self, data: np.lib.npyio.NpzFile, tile_name: str) -> TokenImages | None:
        """One tile's images read from an open npz, decoding only that tile."""
        files = data.files
        if "names" not in files:
            return None
        names = data["names"]
        counts = data["counts"] if "counts" in files else np.zeros(0, np.int32)
        available = (
            data["ref_available"] if "ref_available" in files else np.zeros(0, bool)
        )
        aligned = data["ref_aligned"] if "ref_aligned" in files else np.zeros(0, bool)
        if len(counts) != len(names) or len(available) != len(counts):
            return None  # a truncated file reads as "not cached" rather than crashing
        index = next((i for i, name in enumerate(names) if str(name) == tile_name), None)
        if index is None:
            return None
        count = int(counts[index])
        arrays = _LazyArrays(data)  # reads (and decodes) only the keys asked for
        photo = [_decode_image(arrays, f"p_{index}_{j}") for j in range(count)]
        ref = [_decode_image(arrays, f"r_{index}_{j}") for j in range(count)]
        if any(image is None for image in photo + ref):
            return None
        return TokenImages(
            photo=photo,
            ref=ref,
            ref_available=bool(available[index]),
            ref_aligned=bool(aligned[index]),
        )

    def get(self, photo_id: str, tile_name: str) -> TokenImages | None:
        """The cached images of one tile, or ``None`` when it is not cached."""
        path = self._path(photo_id)
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return self._entry(data, str(tile_name))
        except (OSError, EOFError, ValueError, KeyError, IndexError, zipfile.BadZipFile):
            return None


# ---------------------------------------------------------------- batch build
_COUNTERS = ("photos", "tokens", "missing_photo", "uncuttable", "no_reference")


def _read_photo(local_path: object) -> np.ndarray | None:
    """A photo file as a BGR array, or ``None`` when it cannot be read."""
    if not isinstance(local_path, str) or not local_path:
        return None
    path = Path(local_path)
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _geometry_index(settings: "Settings") -> dict[str, dict]:
    """``photo_id -> row`` with the registration geometry and the centering columns.

    ``measured.parquet`` carries ``ctr_*`` but not the geometry (``quad_xy`` lives in
    ``registered.parquet``), so :func:`cardlab.embed._join_registration` adds it by
    ``photo_id``. The manifest is the fallback when ``measured.parquet`` is absent.
    """
    frame: pd.DataFrame | None = None
    for path in (settings.measured_path, settings.dataset_dir / "manifest.parquet"):
        if Path(path).exists():
            frame = pd.read_parquet(path)
            break
    if frame is None or "photo_id" not in frame.columns:
        return {}
    frame = _join_registration(frame, settings)
    return {
        str(row["photo_id"]): row for row in frame.to_dict("records")
    }


def _local_id(card_set_id: object, card_id: object) -> str:
    """The card's set-local id (``sv01`` + ``sv01-253`` -> ``253``)."""
    set_id = "" if card_set_id is None else str(card_set_id)
    card = "" if card_id is None else str(card_id)
    if set_id and card.startswith(set_id + "-"):
        return card[len(set_id) + 1:]
    return card.split("-", 1)[1] if "-" in card else ""


def _front_canon(
    settings: "Settings",
    card_set_id: object,
    card_id: object,
    card_local_id: object = None,
) -> np.ndarray | None:
    """The card's pristine front canon, or ``None`` when its asset is not on disk.

    The asset lives at ``pristine/<set>/<local>.webp``; the local id is the row's own
    ``card_local_id`` when the row carries one, else the tail of ``card_id``.
    """
    set_id = "" if card_set_id is None else str(card_set_id)
    local = card_local_id.strip() if isinstance(card_local_id, str) else ""
    if not local:
        local = _local_id(card_set_id, card_id)
    if not set_id or not local:
        return None
    path = settings.pristine_dir / set_id / f"{local}.webp"
    if not path.exists():
        return None
    try:
        return load_pristine(path).canon_bgr
    except (ValueError, OSError):
        return None


def _bag_local_id(bag: "Bag", geometry: dict[str, dict]) -> str:
    """The bag's set-local card id from any of its photos' rows (``""`` when unknown)."""
    for token in bag.tokens:
        row = geometry.get(str(token.photo_id))
        if not row:
            continue
        local = row.get("card_local_id")
        if isinstance(local, str) and local.strip():
            return local.strip()
    return ""


def _back_canon(settings: "Settings") -> np.ndarray | None:
    """``back_reference.png``'s canon, or ``None`` when the back reference is missing."""
    path = settings.back_reference_path
    if not path.exists():
        return None
    try:
        return load_pristine(path).canon_bgr
    except (ValueError, OSError):
        return None


def _cache_photo(
    local_path: str,
    tokens: list["TokenRef"],
    front_canon: np.ndarray | None,
    back_canon: np.ndarray | None,
    settings: "Settings",
    geometry: dict[str, dict],
    root: Path,
) -> dict[str, int]:
    """Read one photo once and cache every token's images; return this photo's counts."""
    counts = dict.fromkeys(_COUNTERS, 0)
    counts["photos"] = 1
    image = _read_photo(local_path)
    if image is None:
        counts["missing_photo"] = 1
        return counts
    cache = TokenCache(root)
    for token in tokens:
        row = geometry.get(str(token.photo_id))
        if row is None:
            counts["uncuttable"] += 1
            continue
        images = token_images(token, image, row, front_canon, back_canon, settings)
        if images is None:
            counts["uncuttable"] += 1
            continue
        cache.put(token.photo_id, token.tile_name, images)
        counts["tokens"] += 1
        if not images.ref_available:
            counts["no_reference"] += 1
    return counts


def build_cache(
    bags: list["Bag"],
    settings: "Settings",
    root: Path,
    workers: int | None = None,
) -> dict[str, int]:
    """Cache every token of every bag under ``root``; return the counted outcomes.

    Each photo is read once, however many tokens it contributes. The counters are
    ``photos`` (attempted), ``tokens`` (written), ``missing_photo`` (files that could
    not be read -- the whole photo is skipped), ``uncuttable`` (tokens with no stored
    registration or no region box) and ``no_reference`` (tokens cached with a grey
    reference). ``workers`` runs the reads on that many threads; each photo writes its
    own npz, so the writes never contend.
    """
    geometry = _geometry_index(settings)
    back = _back_canon(settings)
    canons: dict[str, np.ndarray | None] = {}
    jobs: list[tuple[str, list["TokenRef"], np.ndarray | None]] = []
    for bag in bags:
        key = str(bag.card_id)
        if key not in canons:
            canons[key] = _front_canon(
                settings, bag.card_set_id, bag.card_id, _bag_local_id(bag, geometry)
            )
        by_path: dict[str, list["TokenRef"]] = {}
        for token in bag.tokens:
            by_path.setdefault(str(token.local_path), []).append(token)
        for local_path, tokens in by_path.items():
            jobs.append((local_path, tokens, canons[key]))

    def work(job: tuple[str, list["TokenRef"], np.ndarray | None]) -> dict[str, int]:
        local_path, tokens, canon = job
        return _cache_photo(local_path, tokens, canon, back, settings, geometry, root)

    if workers is not None and workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            results = list(pool.map(work, jobs))
    else:
        results = [work(job) for job in jobs]

    counts = dict.fromkeys(_COUNTERS, 0)
    for result in results:
        for name in _COUNTERS:
            counts[name] += result[name]
    return counts
