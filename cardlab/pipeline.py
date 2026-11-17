"""Stages 2-5 end to end: register, measure, tile, grade and score a whole corpus.

``run`` is the batch form of ``process_photo`` (which ``score`` reuses for one
listing): every fetched, non-duplicate photo is registered, measured and cut into
nine regions; the tile table is graded in two passes (all tile rows first, then
``build_sharpness_refs``, then ``region_gradable`` per tile); anomaly scores are
applied to the graded tiles. Every corpus row is kept whatever happened to its photo,
and every stage adds columns rather than dropping rows.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.anomaly import score_tiles
from cardlab.config import Settings
from cardlab.measure import Measurement, measure_photo
from cardlab.pristine import PristineRef, load_pristine
from cardlab.regions import build_sharpness_refs, cut_regions, region_gradable, tile_row
from cardlab.register import Registration, register_photo

#: stage 2 (registration) columns, in the order ``photo_columns`` returns them.
STAGE2_COLUMNS = [
    "quad_xy", "warp_matrix", "native_w", "native_h", "orientation", "holder",
    "is_back", "identity_score", "aspect_error", "register_quality", "register_reason",
]

#: stage 3 (measurement) columns, in the order ``photo_columns`` returns them.
STAGE3_COLUMNS = [
    "px_per_mm", "centering_lr", "centering_tb", "centering_measurable",
    "centering_reason", "silhouette_dev_mm", "border_kind", "color_cast",
]

#: stage 2 summary columns downstream stages read from ``measured.parquet``; they are
#: computed by registration (their single writing stage) and carried forward here.
MEASURED_CARRY = ["holder", "is_back", "register_quality", "register_reason"]

#: one row per photo and region in ``tiles.parquet`` / ``scores.parquet``.
TILE_COLUMNS = [
    "photo_id", "card_id", "tile_name", "canonical_box", "native_box", "px",
    "sharpness", "glare_frac", "whitening_frac", "outline_dev_mm",
    "gradable", "gradable_reason",
]

_HOLDER_HINTS = ("sleeve", "toploader", "slab")


@dataclass
class PhotoResult:
    """The stages 2-4 outputs for one photo.

    ``meas`` is ``None`` and ``tiles`` is empty when registration failed; the tile
    dicts carry ``tile_row``'s keys and are graded later by ``run`` (gradability
    needs the corpus-wide sharpness references, which ``process_photo`` cannot know).
    """
    reg: Registration
    meas: Measurement | None
    tiles: list[dict]


def _floats(values: np.ndarray) -> list[float]:
    """A numpy array (4 x 2 quad or 3 x 3 warp) as a flat list of Python floats."""
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def process_photo(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder_hint: str,
    settings: Settings,
) -> PhotoResult:
    """Register, measure and cut the nine regions of one photo."""
    reg = register_photo(img, pristine, holder_hint, settings)
    if reg.quad is None:
        return PhotoResult(reg, None, [])
    meas = measure_photo(img, reg, pristine, settings)
    tiles = [tile_row(tile, meas) for tile in cut_regions(img, reg, settings)]
    return PhotoResult(reg, meas, tiles)


def photo_columns(result: PhotoResult) -> dict:
    """The stage 2 and 3 columns for one photo, as a single flat dict."""
    reg = result.reg
    meas = result.meas
    return {
        "quad_xy": _floats(reg.quad) if reg.quad is not None else None,
        "warp_matrix": _floats(reg.warp) if reg.warp is not None else None,
        "native_w": reg.native_w,
        "native_h": reg.native_h,
        "orientation": reg.orientation,
        "holder": reg.holder,
        "is_back": reg.is_back,
        "identity_score": reg.identity_score,
        "aspect_error": reg.aspect_error,
        "register_quality": reg.register_quality,
        "register_reason": reg.register_reason,
        "px_per_mm": meas.px_per_mm if meas is not None else None,
        "centering_lr": meas.centering_lr if meas is not None else None,
        "centering_tb": meas.centering_tb if meas is not None else None,
        "centering_measurable": meas.centering_measurable if meas is not None else False,
        "centering_reason": meas.centering_reason if meas is not None else None,
        "silhouette_dev_mm": meas.silhouette_dev_mm if meas is not None else None,
        "border_kind": meas.border_kind if meas is not None else None,
        "color_cast": meas.color_cast if meas is not None else None,
    }


# ---------------------------------------------------------------------------
# Workers (ProcessPoolExecutor uses spawn on macOS, so these live at module level
# and receive their state through the pool initializer).
# ---------------------------------------------------------------------------

_WORKER_SETTINGS: Settings | None = None
_WORKER_PRISTINE: dict[str, PristineRef] = {}


def _init_worker(settings: Settings, pristine_refs: dict[str, PristineRef]) -> None:
    global _WORKER_SETTINGS, _WORKER_PRISTINE
    _WORKER_SETTINGS = settings
    _WORKER_PRISTINE = pristine_refs


def _read_image(local_path: object) -> np.ndarray | None:
    if not isinstance(local_path, str):
        return None
    path = Path(local_path)
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _failed_registration(holder_hint: str, reason: str) -> Registration:
    holder = holder_hint if holder_hint in _HOLDER_HINTS else "unknown"
    return Registration(None, None, None, None, None, holder, None, None, None, 0.0, reason)


def _process_task(task: tuple) -> tuple[int, dict, list[dict]]:
    """One worker task: ``(index, local_path, card_id, holder_hint)`` -> result.

    Only lightweight columns come back across the process boundary (the native-warp
    whitening/outline arrays stay in the worker), which keeps the batch run fast.

    A single photo's failure is contained here: an unexpected exception becomes an
    ordinary ``register_reason == "error"`` row (quality 0.0, no measurement, no
    tiles) so the batch never drops a row and never aborts on one photo.
    """
    index, local_path, card_id, holder_hint = task
    try:
        img = _read_image(local_path)
        if img is None:
            result = PhotoResult(_failed_registration(holder_hint, "unreadable"), None, [])
        else:
            pristine = _WORKER_PRISTINE.get(card_id)
            result = process_photo(img, pristine, holder_hint, _WORKER_SETTINGS)
    except Exception as exc:  # noqa: BLE001 - flag, never drop
        print(
            f"cardlab process: photo failed ({type(exc).__name__}: {exc})",
            file=sys.stderr,
            flush=True,
        )
        result = PhotoResult(_failed_registration(holder_hint, "error"), None, [])
    return index, photo_columns(result), result.tiles


# ---------------------------------------------------------------------------
# Batch run
# ---------------------------------------------------------------------------

def _id_str(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _load_pristine_refs(corpus: pd.DataFrame, settings: Settings) -> dict[str, PristineRef]:
    """Load each card's pristine asset once, keyed by ``card_id``."""
    refs: dict[str, PristineRef] = {}
    if "card_id" not in corpus.columns:
        return refs
    for card_id, group in corpus.dropna(subset=["card_id"]).groupby("card_id", sort=False):
        row = group.iloc[0]
        set_id = _id_str(row.get("card_set_id"))
        local_id = _id_str(row.get("card_local_id"))
        if set_id is None or local_id is None:
            continue
        path = settings.pristine_dir / set_id / f"{local_id}.webp"
        if path.exists():
            refs[str(card_id)] = load_pristine(path)
    return refs


def _most_common(values: list[str]) -> str | None:
    if not values:
        return None
    return Counter(values).most_common(1)[0][0]


def _photo_aggregates(tiles: list[dict], register_reason: str | None) -> dict:
    """Photo-level summaries of the graded tile rows (stage 4)."""
    if register_reason is not None:
        return {
            "sharpness": None,
            "glare_frac": None,
            "gradable": False,
            "gradable_reason": "register",
        }
    if not tiles:
        return {
            "sharpness": None,
            "glare_frac": None,
            "gradable": False,
            "gradable_reason": None,
        }
    sharpness = float(np.median([t["sharpness"] for t in tiles]))
    glare_frac = float(max(t["glare_frac"] for t in tiles))
    gradable = any(t["gradable"] for t in tiles)
    reason = None
    if not gradable:
        reason = _most_common(
            [t["gradable_reason"] for t in tiles if t["gradable_reason"] is not None]
        )
    return {
        "sharpness": sharpness,
        "glare_frac": glare_frac,
        "gradable": gradable,
        "gradable_reason": reason,
    }


def _empty_stage_columns() -> tuple[dict, dict, dict, dict]:
    reg = {c: None for c in STAGE2_COLUMNS}
    meas = {c: None for c in STAGE3_COLUMNS}
    meas["centering_measurable"] = False
    carry = {c: None for c in MEASURED_CARRY}
    agg = {"sharpness": None, "glare_frac": None, "gradable": False, "gradable_reason": None}
    return reg, meas, carry, agg


def run(settings: Settings) -> dict[str, Path]:
    """Run stages 2-5 over ``corpus.parquet`` and write the stage Parquet files.

    Returns the five output paths keyed ``registered``, ``measured``, ``tiles``,
    ``scores`` and ``sharpness_refs``.
    """
    corpus = pd.read_parquet(settings.corpus_path).reset_index(drop=True)
    n = len(corpus)

    has_duplicate = "duplicate_of" in corpus.columns
    duplicate_null = (
        pd.isna(corpus["duplicate_of"])
        if has_duplicate
        else pd.Series([True] * n, index=corpus.index)
    )
    ingest_ok = (
        corpus["ingest_ok"].fillna(False).astype(bool)
        if "ingest_ok" in corpus.columns
        else pd.Series([True] * n, index=corpus.index)
    )
    process_mask = (ingest_ok & duplicate_null).tolist()

    holder_hints = (
        corpus["holder_seed"].tolist()
        if "holder_seed" in corpus.columns
        else ["unknown"] * n
    )
    card_ids = corpus["card_id"].tolist() if "card_id" in corpus.columns else [None] * n
    pristine_refs = _load_pristine_refs(corpus, settings)

    # Pass 1 over photos: register, measure and cut every region row.
    tasks = []
    for i in range(n):
        if process_mask[i]:
            tasks.append(
                (i, corpus["local_path"].iloc[i], _id_str(card_ids[i]), holder_hints[i])
            )

    results: list[tuple[dict, list[dict]] | None] = [None] * n
    if tasks:
        with ProcessPoolExecutor(
            initializer=_init_worker, initargs=(settings, pristine_refs)
        ) as executor:
            for index, columns, tiles in executor.map(_process_task, tasks):
                results[index] = (columns, tiles)

    # Assemble every tile row (still ungraded) and the per-photo maps gradability
    # needs. ``card_id`` joins each tile to its sharpness reference.
    quality_map: dict[str, float] = {}
    ppm_map: dict[str, float] = {}
    tile_rows: list[dict] = []
    for i in range(n):
        result = results[i]
        if result is None:
            continue
        columns, tiles = result
        photo_id = str(corpus["photo_id"].iloc[i])
        quality_map[photo_id] = columns["register_quality"]
        ppm_map[photo_id] = columns["px_per_mm"]
        card_id = _id_str(card_ids[i])
        for tile in tiles:
            tile_rows.append({**tile, "photo_id": photo_id, "card_id": card_id})

    version = _utc_date()
    if tile_rows:
        tiles_df = pd.DataFrame(tile_rows)
        refs = build_sharpness_refs(tiles_df, version)
        # Pass 2 over tiles: grade now that the references exist.
        for tile in tile_rows:
            gradable, reason = region_gradable(
                tile,
                quality_map[tile["photo_id"]],
                ppm_map[tile["photo_id"]],
                tile["card_id"],
                refs,
                settings,
            )
            tile["gradable"] = gradable
            tile["gradable_reason"] = reason
        tiles_df = pd.DataFrame(tile_rows)
    else:
        tiles_df = pd.DataFrame(columns=TILE_COLUMNS)
        refs = build_sharpness_refs(tiles_df, version)

    photo_tiles: dict[str, list[dict]] = defaultdict(list)
    for tile in tile_rows:
        photo_tiles[tile["photo_id"]].append(tile)

    registered_rows: list[dict] = []
    measured_rows: list[dict] = []
    for i in range(n):
        row = corpus.iloc[i].to_dict()
        result = results[i]
        if result is None:
            reg_cols, meas_cols, carry, agg = _empty_stage_columns()
        else:
            columns, _ = result
            reg_cols = {c: columns[c] for c in STAGE2_COLUMNS}
            meas_cols = {c: columns[c] for c in STAGE3_COLUMNS}
            carry = {c: columns[c] for c in MEASURED_CARRY}
            agg = _photo_aggregates(
                photo_tiles.get(str(row["photo_id"]), []), columns["register_reason"]
            )
        registered_rows.append({**row, **reg_cols})
        measured_rows.append({**row, **carry, **meas_cols, **agg})

    registered = pd.DataFrame(registered_rows)
    measured = pd.DataFrame(measured_rows)
    scores = score_tiles(tiles_df)

    paths = {
        "registered": settings.guard_write(settings.registered_path),
        "measured": settings.guard_write(settings.measured_path),
        "tiles": settings.guard_write(settings.tiles_path),
        "scores": settings.guard_write(settings.scores_path),
        "sharpness_refs": settings.guard_write(settings.sharpness_refs_path),
    }
    for key in ("registered", "measured", "tiles", "scores", "sharpness_refs"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)

    registered.to_parquet(paths["registered"], index=False)
    measured.to_parquet(paths["measured"], index=False)
    tiles_df.to_parquet(paths["tiles"], index=False)
    scores.to_parquet(paths["scores"], index=False)
    paths["sharpness_refs"].write_text(refs.to_json())
    return paths
