"""Task 9: region vectors from the frozen encoders (DINOv3 ConvNeXt-Tiny, SigLIP 2).

A region tile is presented to the encoder the way the design asks: the pixels outside
the card are painted neutral grey (so the network never sees the table or the sleeve),
and every corner and edge is flipped or rotated into one orientation, so four corners
teach one probe and four edges teach one probe. Edges are long thin strips, so each is
cut into squares, the squares are embedded and their vectors averaged; the vector of an
edge tile is the renormalised mean of its chunk vectors.

Vectors are cached per ``(sha256, tile_name, model_name)`` under
``embeddings/<safe model name>/`` as ``vectors.npy`` plus ``index.parquet``, so a re-run
(and ``cardlab score``) never embeds the same crop twice. ``run`` covers the photos whose
physical-card group carries a PSA 8/9/10 point label; Tasks 10-11 build the probes and the
grader on this index.

``torch``, ``transformers`` and ``cardprep.embed`` (which imports torch at module level)
are imported inside the encoder methods only, so importing ``cardlab.embed`` stays cheap
and keeps a cardlab import from loading torch at all.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.dataset import physical_groups
from cardlab.register import from_row
from cardlab.regions import RegionTile, cut_regions

#: every slice 1 region and the probe kind it feeds.
KIND: dict[str, str] = {
    "corner_tl": "corner",
    "corner_tr": "corner",
    "corner_bl": "corner",
    "corner_br": "corner",
    "edge_t": "edge",
    "edge_l": "edge",
    "edge_r": "edge",
    "edge_b": "edge",
    "surface_art": "surface",
}

#: pixels outside the card mask are painted this neutral grey before embedding.
_CARD_GREY = 128
#: tile images handed to one ``Encoder.embed`` call.
_BATCH_IMAGES = 16
#: ImageNet normalisation, the statistics ConvNeXt-Tiny was trained with.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
#: substrings that mark a gated-model / 401 / 403 failure on load.
_ACCESS_MARKERS = ("401", "403", "gated", "forbidden", "unauthorized", "restricted")

#: the cached index's columns, in order.
_INDEX_COLUMNS = ["photo_id", "tile_name", "kind", "sha256", "model_name", "row"]


def prepare_tile(tile: RegionTile) -> np.ndarray:
    """The tile as the encoder sees it: neutral outside the card, one orientation.

    ``corner_tr`` is flipped left-right, ``corner_bl`` up-down, ``corner_br`` both;
    ``edge_b`` is flipped up-down, ``edge_l`` rotated 90 deg clockwise and ``edge_r``
    90 deg counter-clockwise. Every corner then has the card in its bottom-right
    quarter and every edge has the card in its lower half.
    """
    image = np.asarray(tile.image)
    mask = np.asarray(tile.mask).astype(bool)
    prepared = np.where(mask[..., None], image, np.array(_CARD_GREY, dtype=image.dtype))
    flips = {"corner_tr": 1, "corner_bl": 0, "corner_br": -1, "edge_b": 0}
    if tile.name in flips:
        return cv2.flip(prepared, flips[tile.name])
    if tile.name == "edge_l":
        return cv2.rotate(prepared, cv2.ROTATE_90_CLOCKWISE)
    if tile.name == "edge_r":
        return cv2.rotate(prepared, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return prepared


def edge_chunks(strip: np.ndarray) -> list[np.ndarray]:
    """Cut an edge strip into squares of side ``height``, evenly spread.

    There are ``ceil(width / height)`` of them (overlapping when ``width`` is not a
    multiple of the height), and the last square is flush with the right end.
    """
    height, width = int(strip.shape[0]), int(strip.shape[1])
    if height <= 0 or width <= 0:
        return []
    count = max(1, int(np.ceil(width / height)))
    if count == 1:
        return [strip]
    starts = np.linspace(0, width - height, count)
    return [
        strip[:, int(round(start)):int(round(start)) + height] for start in starts
    ]


class Encoder(Protocol):
    """Anything that turns BGR crop arrays into unit-length float32 rows."""

    model_name: str

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        """``n x d`` float32 unit-length rows, or shape ``(0, 0)`` for an empty list."""
        ...


class ModelAccessError(RuntimeError):
    """A gated model (or a 401/403) on load: the owner must accept the licence."""


def _access_message(model: str, model_name: str) -> str:
    """The licence-and-login stop for a gated checkpoint (never names a token)."""
    return (
        f"Accept the {model} licence at https://huggingface.co/{model_name} "
        "and run `huggingface-cli login`, then re-run."
    )


def _is_access_error(exc: BaseException) -> bool:
    """Whether a load failure is a gated model / 401 / 403 rather than something else."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _ACCESS_MARKERS)


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Normalise each row to unit length (a zero row is left as zeros)."""
    rows = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(
        rows, norms, out=np.zeros_like(rows), where=norms > 0.0
    ).astype(np.float32)


def _unit(vector: np.ndarray) -> np.ndarray:
    """One vector scaled to unit length (left as zeros when it has no length)."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return (vector / norm).astype(np.float32) if norm > 0.0 else vector


def _pooled(output, model_name: str) -> np.ndarray:
    """The global average pool of the last feature map, deterministically.

    ``transformers`` exposes that pool as ``pooler_output`` for ConvNeXt-Tiny (the last
    feature map averaged over its spatial extent, then layer-normed); it is used
    verbatim when present. Otherwise ``last_hidden_state`` is pooled:

    * a 4-D tensor ``(B, C, H, W)`` is a feature map and is averaged over its spatial
      extent (dims 2 and 3);
    * a 3-D tensor ``(B, 1 + patches, D)`` is a token sequence whose first token is a
      CLS, not a patch, so only the patch tokens (``[:, 1:]``) are averaged.

    Any other shape has no unambiguous interpretation and raises ``ValueError`` naming
    the model rather than guessing.
    """
    pooled = getattr(output, "pooler_output", None)
    if pooled is not None:
        return pooled.float().cpu().numpy().astype(np.float32)

    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        hidden = output[0] if isinstance(output, (tuple, list)) else output

    if hidden.ndim == 4:
        return hidden.mean(dim=(2, 3)).float().cpu().numpy().astype(np.float32)
    if hidden.ndim == 3:
        if hidden.shape[1] <= 1:
            raise ValueError(
                f"Cannot pool {model_name}: last_hidden_state has {hidden.shape[1]} "
                "token per image and no pooler_output, so there is no patch token "
                "to average (a single token is ambiguous)."
            )
        return hidden[:, 1:].mean(dim=1).float().cpu().numpy().astype(np.float32)
    raise ValueError(
        f"Cannot pool {model_name}: no pooler_output and last_hidden_state has shape "
        f"{tuple(hidden.shape)}; expected a (batch, 1+patches, dim) token sequence or "
        "a (batch, channels, height, width) feature map."
    )


def _dino_input(image: np.ndarray) -> np.ndarray:
    """A BGR crop as ImageNet-normalised CHW float32 (native size, no resize)."""
    rgb = cv2.cvtColor(np.asarray(image), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)


def _shape_groups(images: list[np.ndarray]) -> list[list[int]]:
    """Indices grouped by image shape, in first-appearance order.

    A native-size batch is one shape per forward (a corner is square, an edge chunk is
    a long strip's height both ways, the surface is not): the caller's list may mix them.
    """
    groups: dict[tuple[int, ...], list[int]] = {}
    for position, image in enumerate(images):
        groups.setdefault(np.asarray(image).shape, []).append(position)
    return list(groups.values())


class DinoV3Encoder:
    """DINOv3 ConvNeXt-Tiny, frozen: 768 numbers per crop, at the crop's native size."""

    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._loaded: tuple[object, str] | None = None

    def _load(self) -> tuple[object, str]:
        """Load the frozen model on first use, turning an access failure into a stop."""
        if self._loaded is None:
            import torch
            from transformers import AutoModel

            device = self.device or (
                "mps" if torch.backends.mps.is_available()
                else "cuda" if torch.cuda.is_available()
                else "cpu"
            )
            try:
                model = AutoModel.from_pretrained(self.model_name)
            except Exception as exc:  # noqa: BLE001 - only access failures are re-raised
                if _is_access_error(exc):
                    raise ModelAccessError(
                        _access_message("DINOv3", self.model_name)
                    ) from exc
                raise
            self.device = device
            self._loaded = (model.eval().to(device), device)
        return self._loaded

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        """Embed crops as the last feature map's global average pool, unit length."""
        if len(images) == 0:
            return np.zeros((0, 0), np.float32)
        import torch

        model, device = self._load()
        out: np.ndarray | None = None
        for positions in _shape_groups(images):
            batch = torch.from_numpy(
                np.stack([_dino_input(images[i]) for i in positions])
            )
            with torch.no_grad():
                output = model(pixel_values=batch.to(device))
            rows = _unit_rows(_pooled(output, self.model_name))
            if out is None:
                out = np.zeros((len(images), rows.shape[1]), np.float32)
            out[positions] = rows
        return out


class SiglipEncoder:
    """SigLIP 2, frozen: reuses ``cardprep.embed``'s model and processor loading."""

    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._embedder = None

    def _embedder_instance(self):
        """The ``cardprep.embed.Embedder`` holding the model (imported lazily: it has torch)."""
        if self._embedder is None:
            from cardprep.embed import Embedder

            embedder = Embedder(self.model_name)
            if self.device is not None:
                embedder.device = self.device
            self._embedder = embedder
        return self._embedder

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        """Embed crops with SigLIP 2's image tower, unit length."""
        if len(images) == 0:
            return np.zeros((0, 0), np.float32)
        import torch
        from PIL import Image
        from cardprep.embed import _features

        embedder = self._embedder_instance()
        try:
            model, processor = embedder._model
        except Exception as exc:  # noqa: BLE001 - only access failures are re-raised
            if _is_access_error(exc):
                raise ModelAccessError(
                    _access_message("SigLIP 2", self.model_name)
                ) from exc
            raise
        self.device = embedder.device
        batch = [
            Image.fromarray(
                cv2.cvtColor(np.asarray(image), cv2.COLOR_BGR2RGB)
            )
            for image in images
        ]
        with torch.no_grad():
            inputs = processor(images=batch, return_tensors="pt").to(embedder.device)
            features = _features(model.get_image_features(**inputs))
        return _unit_rows(features.float().cpu().numpy())


def _tile_images(tile: RegionTile) -> list[np.ndarray]:
    """The images one tile contributes: its square chunks for an edge, else itself."""
    prepared = prepare_tile(tile)
    return edge_chunks(prepared) if KIND[tile.name] == "edge" else [prepared]


def _tile_vectors(
    tiles: list[RegionTile], encoder: Encoder, batch_size: int = _BATCH_IMAGES
) -> list[np.ndarray]:
    """Unit-length vectors for ``tiles``, embedding every image in batches."""
    chunks = [_tile_images(tile) for tile in tiles]
    flat = [image for images in chunks for image in images]
    embedded = np.zeros((0, 0), np.float32)
    if flat:
        embedded = np.vstack(
            [
                encoder.embed(flat[i:i + batch_size])
                for i in range(0, len(flat), batch_size)
            ]
        )
    vectors: list[np.ndarray] = []
    at = 0
    for images in chunks:
        block = embedded[at:at + len(images)]
        at += len(images)
        vectors.append(_unit(block.mean(axis=0)) if len(block) else np.zeros(0, np.float32))
    return vectors


def region_vector(tile: RegionTile, encoder: Encoder) -> np.ndarray:
    """The tile's unit-length vector; an edge's is the mean of its chunk vectors."""
    return _tile_vectors([tile], encoder)[0]


def _safe_model_name(model_name: str) -> str:
    """A model name usable as one directory name (``facebook/dinov3-...`` -> ``_``)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_name)).strip("_") or "model"


def _model_dir(settings: Settings, model_name: str) -> Path:
    """``embeddings/<safe model name>/`` (guard_write: it stays under cardlab/)."""
    return settings.guard_write(settings.embeddings_dir / _safe_model_name(model_name))


def _load_index(path: Path) -> pd.DataFrame:
    """The cached index for this model, or an empty one when nothing is cached yet."""
    if not path.exists():
        return pd.DataFrame(columns=_INDEX_COLUMNS)
    return pd.read_parquet(path)[_INDEX_COLUMNS]


def _load_vectors(path: Path) -> np.ndarray:
    """The cached vectors for this model, or shape ``(0, 0)`` when nothing is cached."""
    if not path.exists():
        return np.zeros((0, 0), np.float32)
    return np.load(path, allow_pickle=False).astype(np.float32)


def _read_image(local_path: object) -> np.ndarray | None:
    """A photo file as a BGR array, or ``None`` when it cannot be read."""
    if not isinstance(local_path, str) or not Path(local_path).exists():
        return None
    data = np.fromfile(local_path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _wanted_tiles(photos: pd.DataFrame, tiles: pd.DataFrame) -> dict[str, list[str]]:
    """``photo_id -> tile names`` for the gradable tiles of the given photos."""
    if tiles is None or len(tiles) == 0:
        return {}
    frame = tiles
    if "gradable" in frame.columns:
        frame = frame[frame["gradable"].fillna(False).astype(bool)]
    known = set(photos["photo_id"].astype(str))
    wanted: dict[str, list[str]] = {}
    for photo_id, tile_name in zip(
        frame["photo_id"].astype(str), frame["tile_name"].astype(str)
    ):
        if photo_id not in known or tile_name not in KIND:
            continue
        names = wanted.setdefault(photo_id, [])
        if tile_name not in names:
            names.append(tile_name)
    return wanted


def embed_photos(
    photos: pd.DataFrame, tiles: pd.DataFrame, encoder: Encoder, settings: Settings
) -> pd.DataFrame:
    """Embed every uncached gradable tile of ``photos``; returns the model's index.

    The index carries ``photo_id, tile_name, kind, sha256, model_name, row`` and ``row``
    is the vector's row in ``vectors.npy``. The cache key is
    ``(sha256, tile_name, model_name)``; a photo without a ``sha256`` is skipped because
    its vectors could not be told apart from another unhashed photo's.
    """
    directory = _model_dir(settings, encoder.model_name)
    index_path = directory / "index.parquet"
    vectors_path = directory / "vectors.npy"
    index = _load_index(index_path)
    vectors = _load_vectors(vectors_path)
    cached = {
        (str(sha), str(tile_name))
        for sha, tile_name in zip(index["sha256"], index["tile_name"])
    }

    wanted = _wanted_tiles(photos, tiles)
    rows: list[dict] = []
    fresh: list[np.ndarray] = []
    for record in photos.to_dict("records"):
        names = wanted.get(str(record.get("photo_id")))
        if not names:
            continue
        sha = record.get("sha256")
        if not isinstance(sha, str) or sha == "":
            continue
        todo = [name for name in names if (sha, name) not in cached]
        if not todo:
            continue
        image = _read_image(record.get("local_path"))
        if image is None:
            continue
        registration = from_row(record)
        if registration.quad is None:
            continue
        cut = {tile.name: tile for tile in cut_regions(image, registration, settings)}
        batch = [cut[name] for name in todo if name in cut]
        if not batch:
            continue
        for tile, vector in zip(batch, _tile_vectors(batch, encoder)):
            rows.append(
                {
                    "photo_id": str(record.get("photo_id")),
                    "tile_name": tile.name,
                    "kind": KIND[tile.name],
                    "sha256": sha,
                    "model_name": encoder.model_name,
                    "row": int(len(vectors) + len(fresh)),
                }
            )
            fresh.append(vector)

    if rows:
        stacked = np.stack(fresh).astype(np.float32)
        merged = stacked if vectors.shape[0] == 0 else np.vstack([vectors, stacked])
        directory.mkdir(parents=True, exist_ok=True)
        np.save(vectors_path, merged)
        index = pd.concat(
            [index, pd.DataFrame(rows, columns=_INDEX_COLUMNS)], ignore_index=True
        )
        index.to_parquet(index_path, index=False)
    return index


def _psa_labelled_photo_ids(measured: pd.DataFrame, settings: Settings) -> set[str]:
    """Photos with a PSA 8/9/10 point label, from the label records (or the corpus)."""
    labels_path = settings.dataset_dir / "labels.parquet"
    if labels_path.exists():
        labels = pd.read_parquet(labels_path)
        point = labels[
            (labels["label_type"] == "psa_grade")
            & pd.to_numeric(labels["value"], errors="coerce").isin(
                list(settings.graded_grades)
            )
        ]
        return set(point["photo_id"].astype(str))

    grader = (
        measured["grader"].astype(str).str.upper()
        if "grader" in measured.columns
        else pd.Series([""] * len(measured), index=measured.index)
    )
    grade = (
        pd.to_numeric(measured["grade_raw"], errors="coerce")
        if "grade_raw" in measured.columns
        else pd.Series([np.nan] * len(measured), index=measured.index)
    )
    labelled = (grader == "PSA") & grade.isin(list(settings.graded_grades))
    if "match_confidence" in measured.columns:
        labelled &= measured["match_confidence"] != "mismatch"
    return set(measured.loc[labelled, "photo_id"].astype(str))


def _psa_point_photos(measured: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Every photo whose physical-card group carries a PSA 8/9/10 point label."""
    groups = physical_groups(measured, settings.phash_max_hamming).reset_index(drop=True)
    labelled = measured["photo_id"].astype(str).isin(
        _psa_labelled_photo_ids(measured, settings)
    ).to_numpy()
    wanted = set(groups[labelled].tolist())
    return measured.loc[groups.isin(wanted).to_numpy()].reset_index(drop=True)


#: stage-2 columns ``from_row`` needs that ``measured.parquet`` does not carry:
#: ``MEASURED_CARRY`` keeps measured lean, so these stay in ``registered.parquet``.
_REGISTERED_COLUMNS = [
    "quad_xy", "warp_matrix", "native_w", "native_h", "orientation", "aspect_error",
]


def _join_registration(photos: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Attach the registration geometry columns ``from_row`` needs, by ``photo_id``.

    ``measured.parquet`` carries ``MEASURED_CARRY`` (holder, is_back, identity_score,
    register_quality/reason/method) but not the geometry, so ``from_row`` cannot rebuild
    a quad from it alone. The geometry lives in ``registered.parquet`` and is joined here;
    measured's own columns always win (a column already present is never overwritten). A
    missing ``registered.parquet`` (a thin smoke data root) leaves the frame untouched and
    those photos are skipped by ``embed_photos`` exactly as before; a photo with no
    registration row joins to NaN and rebuilds as ``quad=None``, which is also skipped.
    """
    if not settings.registered_path.exists():
        return photos
    registered = pd.read_parquet(settings.registered_path)
    if "photo_id" not in registered.columns or "photo_id" not in photos.columns:
        return photos
    missing = [column for column in _REGISTERED_COLUMNS if column not in photos.columns]
    available = [column for column in missing if column in registered.columns]
    if not available:
        return photos
    right = registered[["photo_id", *available]].drop_duplicates(subset="photo_id")
    return photos.merge(right, on="photo_id", how="left")


def run(
    settings: Settings, encoder: Encoder, limit: int | None = None
) -> tuple[Path, int, int]:
    """Embed the labelled population's regions; ``(index path, photos, vectors)``.

    ``limit`` caps the number of photos (the labelled population is thousands of photos;
    a small ``limit`` is the smoke run). ``vectors`` is the number of cached rows in the
    returned index; when it is 0 the index file does not exist yet.
    """
    measured = pd.read_parquet(settings.measured_path)
    tiles = pd.read_parquet(settings.tiles_path)
    photos = _psa_point_photos(measured, settings)
    if limit is not None:
        photos = photos.head(max(0, int(limit))).reset_index(drop=True)
    photos = _join_registration(photos, settings)
    index = embed_photos(photos, tiles, encoder, settings)
    return (
        _model_dir(settings, encoder.model_name) / "index.parquet",
        len(photos),
        len(index),
    )
