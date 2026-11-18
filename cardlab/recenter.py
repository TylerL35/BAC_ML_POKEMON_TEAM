"""Stage 3 piece 4: refill the ``ctr_*`` centering columns without re-registering.

``recenter`` is the cheap follow-up to ``process``: the registration geometry is
already stored, so every photo only has to be read, warped to the canon and aligned
to its reference again. It never touches the stage 2 ``centering_*`` columns, the
registration columns or any other column of ``measured.parquet`` -- it copies the
frame and sets ``CTR_COLUMNS``, so a re-run is idempotent and safe to compare.

``measured.parquet`` keeps ``MEASURED_CARRY`` lean and does not carry the
registration geometry (``quad_xy`` lives in ``registered.parquet``), so
``register.from_row`` would rebuild every row as ``quad=None`` and every photo would
be reason ``"not_registered"``. The geometry is therefore joined by ``photo_id``
when a column is missing, exactly like ``cardlab.embed._join_registration``, and the
joined helper columns never leak into the frame that is written back.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab import pipeline
from cardlab.centering import CTR_COLUMNS, measure_centering
from cardlab.centering_refs import CenteringRefs, load_centering_refs
from cardlab.config import Settings
from cardlab.pristine import PristineRef
from cardlab.register import from_row

__all__ = ["recenter_frame", "run"]

#: stage 2 columns ``from_row`` needs that ``measured.parquet`` does not carry;
#: ``cardlab.embed._REGISTERED_COLUMNS`` is the same list for the embed stage.
_GEOMETRY_COLUMNS = [
    "quad_xy", "warp_matrix", "native_w", "native_h", "orientation", "aspect_error",
]


#: ``CTR_COLUMNS`` whose value is not a number: kept as ``object`` so an absent value
#: stays ``None`` (a requirement of "not measured") instead of becoming NaN.
_CTR_OBJECT_COLUMNS = ("ctr_side", "ctr_method", "ctr_reason", "ctr_borders_mm", "ctr_affine")


def _geometry_frame(measured: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """``measured`` plus the stored registration geometry, joined by ``photo_id``.

    Only the columns the frame is missing are added, and only when
    ``registered.parquet`` exists (a thin smoke root has none). A row with no
    registration row keeps a missing value, which ``from_row`` rebuilds as
    ``quad=None``; a frame that already carries the geometry is returned untouched.
    """
    missing = [column for column in _GEOMETRY_COLUMNS if column not in measured.columns]
    if not missing or "photo_id" not in measured.columns or not settings.registered_path.exists():
        return measured
    registered = pd.read_parquet(settings.registered_path)
    if "photo_id" not in registered.columns:
        return measured
    available = [column for column in missing if column in registered.columns]
    if not available:
        return measured
    lookup = (
        registered[["photo_id", *available]]
        .drop_duplicates(subset="photo_id")
        .set_index("photo_id")
    )
    out = measured.copy()
    for column in available:
        out[column] = lookup[column].reindex(out["photo_id"]).to_numpy()
    return out


def _is_ingested(row: dict) -> bool:
    """Whether the row was ingested (a missing or NaN ``ingest_ok`` counts as False)."""
    value = row.get("ingest_ok")
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):  # an array-like value is not a scalar flag
        return bool(value)
    return bool(value)


def _read_image(local_path: object) -> np.ndarray | None:
    """Read a photo without ``cv2.imread``'s non-ASCII path failure; ``None`` if unreadable."""
    if not isinstance(local_path, str) or not local_path:
        return None
    path = Path(local_path)
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _card_ref(row: dict, card_refs: dict[str, PristineRef]) -> PristineRef | None:
    """The row's pristine front reference, keyed by ``card_id``."""
    card_id = row.get("card_id")
    if card_id is None or not isinstance(card_id, str):
        return None
    return card_refs.get(card_id)


def _ctr_for_row(
    row: dict,
    settings: Settings,
    refs: CenteringRefs,
    card_refs: dict[str, PristineRef],
) -> dict:
    """One row's ``CTR_COLUMNS``: re-measure from the stored registration only."""
    reg = from_row(row)
    if not _is_ingested(row) or reg.quad is None:
        return pipeline.empty_ctr_columns("not_registered")
    img = _read_image(row.get("local_path"))
    if img is None:
        return pipeline.empty_ctr_columns("image_missing")
    return measure_centering(img, reg, _card_ref(row, card_refs), refs, settings).columns()


_WORKER_SETTINGS: Settings | None = None
_WORKER_REFS: CenteringRefs | None = None
_WORKER_CARD_REFS: dict[str, PristineRef] = {}


def _init_worker(
    settings: Settings,
    refs: CenteringRefs,
    card_refs: dict[str, PristineRef],
) -> None:
    global _WORKER_SETTINGS, _WORKER_REFS, _WORKER_CARD_REFS
    _WORKER_SETTINGS = settings
    _WORKER_REFS = refs
    _WORKER_CARD_REFS = card_refs


def _recenter_task(task: tuple[int, dict]) -> tuple[int, dict]:
    """One worker task: ``(row index, row)`` -> ``(row index, CTR_COLUMNS)``."""
    index, row = task
    return index, _ctr_for_row(row, _WORKER_SETTINGS, _WORKER_REFS, _WORKER_CARD_REFS)


def recenter_frame(
    measured: pd.DataFrame,
    settings: Settings,
    refs: CenteringRefs,
    card_refs: dict[str, PristineRef],
    workers: int | None = None,
) -> pd.DataFrame:
    """A copy of ``measured`` with ``CTR_COLUMNS`` refilled and every other column unchanged.

    A row that was not ingested or has no stored quad is ``"not_registered"``; an
    unreadable or missing ``local_path`` is ``"image_missing"``; every other row is
    measured with ``measure_centering``. ``workers=1`` runs in this process (tests);
    any other value uses a process pool like ``pipeline.run``.
    """
    frame = _geometry_frame(measured, settings)
    tasks = list(enumerate(frame.to_dict("records")))

    if tasks:
        if workers == 1:
            _init_worker(settings, refs, card_refs)
            results = dict(_recenter_task(task) for task in tasks)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(settings, refs, card_refs),
            ) as executor:
                results = dict(executor.map(_recenter_task, tasks))
    else:
        results = {}

    out = measured.copy()
    for column in CTR_COLUMNS:
        values = [results[index][column] for index in range(len(out))]
        dtype = object if column in _CTR_OBJECT_COLUMNS else None
        out[column] = pd.Series(values, index=out.index, dtype=dtype)
    return out


def run(settings: Settings, workers: int | None = None) -> Path:
    """Refill ``ctr_*`` in ``measured.parquet`` from the stored registrations.

    ``workers=1`` runs in this process; ``None`` uses the default process pool.
    Raises when the centering references have not been built yet.
    """
    measured = pd.read_parquet(settings.measured_path)
    refs = load_centering_refs(settings)
    if refs is None:
        raise RuntimeError("no centering references: run `cardlab centering-refs` first")
    card_refs = pipeline._load_pristine_refs(measured, settings)
    out = recenter_frame(measured, settings, refs, card_refs, workers=workers)
    path = settings.guard_write(settings.measured_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path
