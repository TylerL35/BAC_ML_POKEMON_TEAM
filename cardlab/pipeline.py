"""Stages 2-5 end to end: register, measure, tile, grade and score a whole corpus.

``run`` is the batch form of ``process_photo`` (which ``score`` reuses for one
listing): every fetched, non-duplicate photo is registered, measured and cut into
nine regions; the tile table is graded in two passes (all tile rows first, then
``build_sharpness_refs``, then ``region_gradable`` per tile); anomaly scores are
applied to the graded tiles. Every corpus row is kept whatever happened to its photo,
and every stage adds columns rather than dropping rows.
"""
from __future__ import annotations

import json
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
from cardlab.centering import CTR_COLUMNS, CenteringResult, measure_centering
from cardlab.centering_refs import CenteringRefs, load_centering_refs
from cardlab.config import Settings
from cardlab.measure import Measurement, measure_photo
from cardlab.pristine import PristineRef, load_pristine
from cardlab.regions import build_sharpness_refs, cut_regions, region_gradable, tile_row
from cardlab.register import Registration, _finalize_registration, register_photo

#: stage 2 (registration) columns, in the order ``photo_columns`` returns them.
STAGE2_COLUMNS = [
    "quad_xy", "warp_matrix", "native_w", "native_h", "orientation", "holder",
    "is_back", "identity_score", "aspect_error", "register_quality", "register_reason",
    "register_method",
]

#: stage 3 (measurement) columns, in the order ``photo_columns`` returns them.
STAGE3_COLUMNS = [
    "px_per_mm", "centering_lr", "centering_tb", "centering_measurable",
    "centering_reason", "silhouette_dev_mm", "border_kind", "color_cast",
]

#: stage 2 summary columns downstream stages read from ``measured.parquet``; they are
#: computed by registration (their single writing stage) and carried forward here.
MEASURED_CARRY = ["holder", "is_back", "register_quality", "register_reason", "register_method", "identity_score"]

#: every per-photo measurement column ``measured.parquet`` carries from stages 3-4.
MEASURED_COLUMNS = STAGE3_COLUMNS + CTR_COLUMNS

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
    ``ctr`` is the centering measurement, ``None`` only when the photo was not
    registered at all.
    """
    reg: Registration
    meas: Measurement | None
    tiles: list[dict]
    ctr: CenteringResult | None = None


def _floats(values: np.ndarray) -> list[float]:
    """A numpy array (4 x 2 quad or 3 x 3 warp) as a flat list of Python floats."""
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def empty_ctr_columns(reason: str) -> dict:
    """Every ``CTR_COLUMNS`` key for a photo with no centering measurement."""
    return CenteringResult(
        side=None, lr=None, tb=None, borders_mm=None, method=None, confidence=None,
        reason=reason, affine=None, rot180=False, ms=0.0,
    ).columns()


def process_photo(
    img: np.ndarray,
    pristine: PristineRef | None,
    holder_hint: str,
    settings: Settings,
    grader_hint: str | None = None,
    segmenter=None,
    centering_refs: CenteringRefs | None = None,
    corner_finder=None,
) -> PhotoResult:
    """Register, measure, cut and centre the one photo (nine regions)."""
    reg = register_photo(
        img, pristine, holder_hint, settings, grader_hint=grader_hint,
        segmenter=segmenter, corner_finder=corner_finder,
    )
    return _photo_from_registration(
        img, reg, pristine, settings, centering_refs=centering_refs
    )


def _photo_from_registration(
    img: np.ndarray,
    reg: Registration,
    pristine: PristineRef | None,
    settings: Settings,
    centering_refs: CenteringRefs | None = None,
) -> PhotoResult:
    """Measure, cut and centre one already-registered photo (or keep a failed registration)."""
    if reg.quad is None:
        return PhotoResult(reg, None, [], None)
    meas = measure_photo(img, reg, pristine, settings)
    tiles = [tile_row(tile, meas) for tile in cut_regions(img, reg, settings)]
    ctr = measure_centering(img, reg, pristine, centering_refs, settings)
    return PhotoResult(reg, meas, tiles, ctr)


def photo_columns(result: PhotoResult) -> dict:
    """The stage 2, 3 and centering columns for one photo, as a single flat dict."""
    reg = result.reg
    meas = result.meas
    ctr = result.ctr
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
        "register_method": reg.register_method,
        "px_per_mm": meas.px_per_mm if meas is not None else None,
        "centering_lr": meas.centering_lr if meas is not None else None,
        "centering_tb": meas.centering_tb if meas is not None else None,
        "centering_measurable": meas.centering_measurable if meas is not None else False,
        "centering_reason": meas.centering_reason if meas is not None else None,
        "silhouette_dev_mm": meas.silhouette_dev_mm if meas is not None else None,
        "border_kind": meas.border_kind if meas is not None else None,
        "color_cast": meas.color_cast if meas is not None else None,
        **(ctr.columns() if ctr is not None else empty_ctr_columns("not_registered")),
    }


# ---------------------------------------------------------------------------
# Workers (ProcessPoolExecutor uses spawn on macOS, so these live at module level
# and receive their state through the pool initializer).
# ---------------------------------------------------------------------------

_WORKER_SETTINGS: Settings | None = None
_WORKER_PRISTINE: dict[str, PristineRef] = {}
_WORKER_CENTERING: CenteringRefs | None = None


def _init_worker(
    settings: Settings,
    pristine_refs: dict[str, PristineRef],
    centering_refs: CenteringRefs | None = None,
) -> None:
    global _WORKER_SETTINGS, _WORKER_PRISTINE, _WORKER_CENTERING
    _WORKER_SETTINGS = settings
    _WORKER_PRISTINE = pristine_refs
    _WORKER_CENTERING = centering_refs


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
    """One worker task: ``(index, local_path, card_id, holder_hint, grader_hint)``.

    Only lightweight columns come back across the process boundary (the native-warp
    whitening/outline arrays stay in the worker), which keeps the batch run fast.

    A single photo's failure is contained here: an unexpected exception becomes an
    ordinary ``register_reason == "error"`` row (quality 0.0, no measurement, no
    tiles) so the batch never drops a row and never aborts on one photo.
    """
    index, local_path, card_id, holder_hint, grader_hint = task
    try:
        img = _read_image(local_path)
        if img is None:
            result = PhotoResult(_failed_registration(holder_hint, "unreadable"), None, [])
        else:
            pristine = _WORKER_PRISTINE.get(card_id)
            result = process_photo(
                img, pristine, holder_hint, _WORKER_SETTINGS, grader_hint=grader_hint,
                centering_refs=_WORKER_CENTERING,
            )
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
    meas.update(empty_ctr_columns("not_registered"))
    carry = {c: None for c in MEASURED_CARRY}
    agg = {"sharpness": None, "glare_frac": None, "gradable": False, "gradable_reason": None}
    return reg, meas, carry, agg


#: failure reasons the segmentation fallback never retries.
_SEGMENTER_SKIP_REASONS = ("multi_card", "cut_off", "no_foreground")


def _segmenter_checkpoint(segmenter) -> str:
    """The cache key's checkpoint: ``segmenter.checkpoint`` or ``segmenter.name``."""
    checkpoint = getattr(segmenter, "checkpoint", None)
    if checkpoint is not None:
        return str(checkpoint)
    return str(getattr(segmenter, "name", "segmenter"))


def _load_sam_cache(path: Path) -> dict[tuple[str, str], dict]:
    """``(sha256, checkpoint) -> entry`` from ``sam_cache.jsonl`` (later entries win)."""
    cache: dict[tuple[str, str], dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "sha256" in entry and "checkpoint" in entry:
                cache[(str(entry["sha256"]), str(entry["checkpoint"]))] = entry
    return cache


def _append_sam_cache(path: Path, entry: dict) -> None:
    """Append one entry to ``sam_cache.jsonl`` (resumable across partial runs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _is_transient_exc(exc: BaseException) -> bool:
    """Whether a segmenter failure is transient (a re-run should retry it).

    Memory/GPU exhaustion and network/download failures are transient: they are
    recorded in the cache with ``"transient": true`` so a re-run retries the photo
    instead of skipping it. Every other exception is treated as a deterministic
    crash and cached as a permanent negative entry.
    """
    if isinstance(exc, (MemoryError, ConnectionError, TimeoutError)):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "out of memory" in msg or "outofmemory" in name:
        return True
    if "connection" in msg or "connectionerror" in name:
        return True
    if "timed out" in msg or "timeout" in msg or "timeouterror" in name:
        return True
    if "download" in msg or "network" in msg:
        return True
    return False


def _second_pass(
    corpus: pd.DataFrame,
    results: list,
    card_ids: list,
    holder_hints: list,
    graders: list,
    pristine_refs: dict,
    settings: Settings,
    segmenter,
    centering_refs: CenteringRefs | None = None,
) -> None:
    """Run the segmentation fallback over rules-rejected photos, cached by sha256.

    Single-process on purpose: the SAM model stays in this (main) process. Only the
    photos whose first-pass ``register_reason`` is a rescuable failure are touched;
    a ``sam_cache.jsonl`` hit skips the model call entirely (zero model calls on a
    re-run for cached photos). A photo without a usable ``sha256`` is not segmented:
    its first-pass failure row is kept untouched and nothing is cached under an
    empty key (two unhashed photos would otherwise collide on one key). Every photo
    is isolated here exactly like the first pass: a read or segmenter failure marks
    the photo ``register_reason == "error"`` and the pass continues, so one bad photo
    can never abort the run or lose the first pass.
    """
    cache_path = settings.guard_write(settings.cardlab_dir / "sam_cache.jsonl")
    cache = _load_sam_cache(cache_path)
    checkpoint = _segmenter_checkpoint(segmenter)
    has_sha = "sha256" in corpus.columns

    for i, result in enumerate(results):
        if result is None:
            continue
        columns, _ = result
        reason = columns["register_reason"]
        if reason is None or reason in _SEGMENTER_SKIP_REASONS:
            continue
        sha = (
            str(corpus["sha256"].iloc[i])
            if has_sha and pd.notna(corpus["sha256"].iloc[i])
            else ""
        )
        if not sha:
            # Never cache the second pass under an empty sha256: two unhashed
            # photos would share one key and the second could be registered from
            # the first's cached quad. Keep the first-pass failure row, never drop.
            continue
        key = (sha, checkpoint)
        entry = cache.get(key)
        try:
            img = _read_image(corpus["local_path"].iloc[i])
        except Exception as exc:  # noqa: BLE001 - flag, never drop (second pass)
            print(
                f"cardlab process: photo failed ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            failed = _failed_registration(holder_hints[i], "error")
            results[i] = (photo_columns(PhotoResult(failed, None, [])), [])
            continue
        if img is None:
            continue
        pristine = pristine_refs.get(_id_str(card_ids[i]))
        try:
            if entry is not None and entry.get("quad") is not None:
                quad = np.asarray(entry["quad"], dtype=np.float32).reshape(4, 2)
                reg = _finalize_registration(
                    img, pristine, entry.get("holder", "unknown"), quad,
                    register_method="sam",
                )
                result = _photo_from_registration(
                    img, reg, pristine, settings, centering_refs=centering_refs
                )
                results[i] = (photo_columns(result), result.tiles)
                continue
        except Exception as exc:  # noqa: BLE001 - a cached quad must not abort the run
            print(
                f"cardlab process: cached quad failed ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            failed = _failed_registration(holder_hints[i], "error")
            results[i] = (photo_columns(PhotoResult(failed, None, [])), [])
            continue

        if entry is not None and not entry.get("transient"):
            # Deterministic negative cache: the segmenter already failed here.
            continue

        # Cache miss, or a transient failure a re-run should retry.
        try:
            result = process_photo(
                img, pristine, holder_hints[i], settings,
                grader_hint=graders[i], segmenter=segmenter, centering_refs=centering_refs,
            )
        except Exception as exc:  # noqa: BLE001 - flag, never drop (second pass)
            print(
                f"cardlab process: photo failed ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            failed = _failed_registration(holder_hints[i], "error")
            results[i] = (photo_columns(PhotoResult(failed, None, [])), [])
            entry = {
                "sha256": sha,
                "checkpoint": checkpoint,
                "quad": None,
                "holder": failed.holder,
                "reason": "error",
                "transient": _is_transient_exc(exc),
            }
            cache[key] = entry
            _append_sam_cache(cache_path, entry)
            continue

        reg = result.reg
        if reg.register_method == "sam":
            entry = {
                "sha256": sha,
                "checkpoint": checkpoint,
                "quad": _floats(reg.quad),
                "holder": reg.holder,
                "reason": None,
            }
            results[i] = (photo_columns(result), result.tiles)
        else:
            entry = {
                "sha256": sha,
                "checkpoint": checkpoint,
                "quad": None,
                "holder": reg.holder,
                "reason": reg.register_reason,
            }
        cache[key] = entry
        _append_sam_cache(cache_path, entry)


def _corner_checkpoint(finder) -> str:
    """The corner cache key's checkpoint: ``finder.checkpoint`` or ``finder.name``."""
    checkpoint = getattr(finder, "checkpoint", None)
    if checkpoint is not None:
        return str(checkpoint)
    return str(getattr(finder, "name", "cornernet"))


def _load_corner_cache(path: Path) -> dict[tuple[str, str], dict]:
    """``(sha256, checkpoint) -> entry`` from ``corner_cache.jsonl`` (later wins)."""
    cache: dict[tuple[str, str], dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "sha256" in entry and "checkpoint" in entry:
                cache[(str(entry["sha256"]), str(entry["checkpoint"]))] = entry
    return cache


def _append_corner_entry(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


class _CachedCornerFinder:
    """A finder that answers from ``corner_cache.jsonl`` before touching the model."""

    def __init__(self, finder, cache: dict, path: Path, sha: str):
        from cardlab.cornerfind import CornerPrediction

        self._prediction = CornerPrediction
        self.finder = finder
        self.name = getattr(finder, "name", "cornernet")
        self.checkpoint = _corner_checkpoint(finder)
        self.cache = cache
        self.path = path
        self.sha = sha

    def _from_entry(self, entry: dict):
        quad = entry.get("quad")
        return self._prediction(
            quad=None if quad is None else np.asarray(quad, dtype=np.float32).reshape(4, 2),
            holder=str(entry.get("holder", "none")),
            n_cards=int(entry.get("n_cards", 1)),
            in_frame=np.asarray(entry.get("in_frame", [True] * 4), dtype=bool),
            confidence=float(entry.get("confidence", 0.0)),
        )

    def predict(self, img: np.ndarray):
        entry = self.cache.get((self.sha, self.checkpoint)) if self.sha else None
        if entry is not None:
            return self._from_entry(entry)
        prediction = self.finder.predict(img)
        if self.sha:
            entry = {
                "sha256": self.sha,
                "checkpoint": self.checkpoint,
                "quad": None if prediction.quad is None else _floats(prediction.quad),
                "holder": prediction.holder,
                "n_cards": int(prediction.n_cards),
                "in_frame": [bool(v) for v in np.asarray(prediction.in_frame).reshape(-1)],
                "confidence": float(prediction.confidence),
            }
            self.cache[(self.sha, self.checkpoint)] = entry
            _append_corner_entry(self.path, entry)
        return prediction


def _corner_pass(
    corpus: pd.DataFrame,
    results: list,
    holder_hints: list,
    graders: list,
    pristine_refs: dict,
    settings: Settings,
    corner_finder,
    centering_refs: CenteringRefs | None = None,
) -> None:
    """Run the corner network in this (main) process, cached by ``(sha256, checkpoint)``.

    ``fallback`` only re-registers photos the rules rejected with a rescuable reason;
    ``first`` re-registers every processed photo so the network gets the first chance.
    """
    mode = str(settings.corner_net or "off")
    if corner_finder is None or mode == "off":
        return
    cache_path = settings.guard_write(settings.cardlab_dir / "corner_cache.jsonl")
    cache = _load_corner_cache(cache_path)
    has_sha = "sha256" in corpus.columns

    for i, result in enumerate(results):
        if result is None:
            continue
        columns, _ = result
        reason = columns["register_reason"]
        if mode == "fallback" and (
            reason is None or reason in _SEGMENTER_SKIP_REASONS
        ):
            continue
        sha = (
            str(corpus["sha256"].iloc[i])
            if has_sha and pd.notna(corpus["sha256"].iloc[i])
            else ""
        )
        try:
            img = _read_image(corpus["local_path"].iloc[i])
        except Exception as exc:  # noqa: BLE001 - flag, never drop
            print(
                f"cardlab process: photo failed ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            failed = _failed_registration(holder_hints[i], "error")
            results[i] = (photo_columns(PhotoResult(failed, None, [])), [])
            continue
        if img is None:
            continue
        finder = _CachedCornerFinder(corner_finder, cache, cache_path, sha)
        try:
            photo = process_photo(
                img,
                pristine_refs.get(_id_str(corpus["card_id"].iloc[i])) if "card_id" in corpus.columns else None,
                holder_hints[i],
                settings,
                grader_hint=graders[i],
                centering_refs=centering_refs,
                corner_finder=finder,
            )
            results[i] = (photo_columns(photo), photo.tiles)
        except Exception as exc:  # noqa: BLE001 - flag, never drop
            print(
                f"cardlab process: photo failed ({type(exc).__name__}: {exc})",
                file=sys.stderr,
                flush=True,
            )
            failed = _failed_registration(holder_hints[i], "error")
            results[i] = (photo_columns(PhotoResult(failed, None, [])), [])


def run(settings: Settings, segmenter=None, workers: int | None = None, corner_finder=None) -> dict[str, Path]:
    """Run stages 2-5 over ``corpus.parquet`` and write the stage Parquet files.

    ``workers=0`` runs the first pass in this process (tests, debugging); ``None``
    keeps slice 1's worker pool. When ``segmenter`` is given, a second single-process
    pass retries the rescuable failures through it, cached in ``sam_cache.jsonl``.
    When ``corner_finder`` is given, a single-process pass runs it according to
    ``settings.corner_net``, cached in ``corner_cache.jsonl``.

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
    graders = corpus["grader"].tolist() if "grader" in corpus.columns else [None] * n
    pristine_refs = _load_pristine_refs(corpus, settings)
    centering_refs = load_centering_refs(settings)

    # Pass 1 over photos: register, measure and cut every region row.
    tasks = []
    for i in range(n):
        if process_mask[i]:
            tasks.append(
                (i, corpus["local_path"].iloc[i], _id_str(card_ids[i]), holder_hints[i], graders[i])
            )

    results: list[tuple[dict, list[dict]] | None] = [None] * n
    if tasks:
        if workers == 0:
            _init_worker(settings, pristine_refs, centering_refs)
            for task in tasks:
                index, columns, tiles = _process_task(task)
                results[index] = (columns, tiles)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(settings, pristine_refs, centering_refs),
            ) as executor:
                for index, columns, tiles in executor.map(_process_task, tasks):
                    results[index] = (columns, tiles)

    if corner_finder is not None:
        _corner_pass(
            corpus, results, holder_hints, graders, pristine_refs, settings,
            corner_finder, centering_refs=centering_refs,
        )

    if segmenter is not None:
        _second_pass(
            corpus, results, card_ids, holder_hints, graders, pristine_refs, settings,
            segmenter, centering_refs=centering_refs,
        )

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
            meas_cols = {c: columns[c] for c in MEASURED_COLUMNS}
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
