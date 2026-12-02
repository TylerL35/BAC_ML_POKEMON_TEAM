"""The schema-1.1 result document for the local grading service.

``empty_result`` is the shape every fresh job starts from; ``card_block``,
``photo_block``, ``listing_centering_block`` and ``grade_block`` turn the
pipeline's objects (``PhotoResult``, ``CenteringResult``, the tile frame and
``score_photos``'s return value) into the JSON the frontend reads.  Everything
here is a plain dict of JSON-safe values: numbers are Python floats, ``None``
means "missing", and every missing measurement is paired with a ``*_reason`` /
``reason`` so a bare null never reaches the frontend.

Schema 1.1 is additive: every v1 field keeps its name and type, and the new
fields are ``grade.grade`` (the decision), ``grade.model_kind`` (``"gradernet"``
or the old ``"gbm"``), ``grade.attention`` / ``grade.attention_image`` and the
top-level ``price`` (``None``, the pricing function's dict, or an error block).

This module is deliberately light: it imports no torch and no FastAPI, so
``jobs.py`` can take ``SCHEMA_VERSION`` and ``empty_result`` from here without
loading the grader or the web layer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cardlab.centering import psa_ratio
from cardlab.centering_listing import listing_centering
from cardlab.regions import REGION_NAMES

__all__ = [
    "SCHEMA_VERSION",
    "card_block",
    "empty_result",
    "grade_block",
    "listing_centering_block",
    "attention_block",
    "normalise_result",
    "photo_block",
]

#: the result schema version; the single literal the service reports and validates.
SCHEMA_VERSION = "1.1"

#: the fields one ``grade.attention`` entry carries, and the documented cap.
ATTENTION_FIELDS = ("photo_index", "side", "region", "weight")
MAX_ATTENTION = 12


def _finite(value: object) -> float | None:
    """A JSON-safe float, or ``None`` when the value is missing, NaN or not a number."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else number


def _text(value: object) -> str | None:
    """A JSON-safe string, or ``None`` when the value is missing/NaN."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return str(value)


def _bool(value: object) -> bool:
    """A strict ``False`` for missing/NaN, ``bool(value)`` otherwise."""
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    return bool(value)


def empty_result(job: dict) -> dict:
    """A fresh result: every top-level key present, nothing graded yet.

    The ``job`` block is copied, never mutated, and always carries
    ``job["attempts"]``: a job that has never been dispatched reports ``0``, and
    :meth:`~cardlab.service.jobs.JobStore.mark_dispatched` increments it on every
    worker dispatch.  The key is therefore present from the moment the job is
    created, so a freshly created result validates as-is.
    """
    block = dict(job)
    block.setdefault("attempts", 0)
    return {
        "schema_version": SCHEMA_VERSION,
        "job": block,
        "card": None,
        "photos": [],
        "centering": None,
        "grade": None,
        "price": None,
        "warnings": [],
    }


def card_block(
    card_id: str | None,
    cards: pd.DataFrame,
    in_scope: bool,
    title_other_set: bool,
    warning: str | None,
    resolved_by: str,
) -> dict | None:
    """The ``card`` section, or ``None`` when no card was resolved.

    ``resolved_by`` is ``"card_id"`` (the submitter named it), ``"title"`` (the
    listing's title named it) or ``"none"``.
    """
    if card_id is None or cards is None or len(cards) == 0:
        return None
    mask = cards["card_id"].astype(str) == str(card_id)
    if not mask.any():
        return None
    row = cards.loc[mask].iloc[0]
    return {
        "id": str(card_id),
        "number": _text(row.get("local_id")),
        "name": _text(row.get("name")),
        "in_scope": bool(in_scope),
        "title_other_set": bool(title_other_set),
        "warning": _text(warning),
        "resolved_by": resolved_by,
    }


def _photo_side(columns: dict, ctr) -> str:
    """The photo's side: ``ctr.side``, else back/front, ``"unknown"`` if not registered."""
    side = ctr.side if ctr is not None else None
    if side is not None:
        return str(side)
    if columns.get("quad_xy") is None:
        return "unknown"
    return "back" if _bool(columns.get("is_back")) else "front"


def _centering_block(registered: bool, ctr, overlay: str | None) -> dict:
    """One photo's ``centering`` section.

    ``ctr`` is ``None`` either when the photo never registered (reason
    ``"not_registered"``) or when centering has not been written yet (reason
    ``None``); a registered photo's final block always carries the real
    :class:`~cardlab.centering.CenteringResult`.
    """
    if not registered:
        return {
            "lr": None,
            "tb": None,
            "psa_ratio_lr": None,
            "psa_ratio_tb": None,
            "borders_mm": None,
            "confidence": None,
            "method": None,
            "reason": "not_registered",
            "overlay": None,
        }
    if ctr is None:
        return {
            "lr": None,
            "tb": None,
            "psa_ratio_lr": None,
            "psa_ratio_tb": None,
            "borders_mm": None,
            "confidence": None,
            "method": None,
            "reason": None,
            "overlay": None,
        }
    lr = _finite(ctr.lr)
    tb = _finite(ctr.tb)
    return {
        "lr": lr,
        "tb": tb,
        "psa_ratio_lr": psa_ratio(lr) if lr is not None else None,
        "psa_ratio_tb": psa_ratio(tb) if tb is not None else None,
        "borders_mm": (
            [float(v) for v in ctr.borders_mm] if ctr.borders_mm is not None else None
        ),
        "confidence": _finite(ctr.confidence),
        "method": _text(ctr.method),
        "reason": _text(ctr.reason),
        "overlay": overlay,
    }


def _empty_region(name: str, registered: bool, image: str | None) -> dict:
    return {
        "name": name,
        "gradable": False,
        "reason": None if registered else "not_registered",
        "image": image,
        "whitening_frac": None,
        "outline_dev_mm": None,
        "sharpness": None,
        "glare_frac": None,
        "anomaly_border": None,
        "anomaly_silhouette": None,
    }


def _regions_block(
    index: int, registered: bool, tiles: pd.DataFrame | None, region_pictures: dict
) -> list[dict]:
    """The nine region entries, in ``REGION_NAMES`` order, from the photo's tile rows."""
    if tiles is None:
        return []
    rows = tiles.loc[tiles["photo_id"].astype(str) == str(index)]
    entries: list[dict] = []
    for name in REGION_NAMES:
        subset = rows.loc[rows["tile_name"].astype(str) == name]
        if subset.empty:
            entries.append(_empty_region(name, registered, region_pictures.get(name)))
            continue
        row = subset.iloc[0]
        gradable = _bool(row.get("gradable"))
        entries.append({
            "name": name,
            "gradable": gradable,
            "reason": None if gradable else _text(row.get("gradable_reason")),
            "image": region_pictures.get(name),
            "whitening_frac": _finite(row.get("whitening_frac")),
            "outline_dev_mm": _finite(row.get("outline_dev_mm")),
            "sharpness": _finite(row.get("sharpness")),
            "glare_frac": _finite(row.get("glare_frac")),
            "anomaly_border": _finite(row.get("anomaly_border")),
            "anomaly_silhouette": _finite(row.get("anomaly_silhouette")),
        })
    return entries


def photo_block(
    index: int,
    columns: dict,
    ctr,
    tiles: pd.DataFrame | None,
    pictures: dict,
) -> dict:
    """One entry of ``photos[]`` from ``photo_columns`` plus pictures and tiles."""
    registered = columns.get("quad_xy") is not None
    region_pictures = pictures.get("regions") or {}
    return {
        "side": _photo_side(columns, ctr),
        "registered": registered,
        "register_method": _text(columns.get("register_method")),
        "holder": _text(columns.get("holder")),
        "register_quality": _finite(columns.get("register_quality")),
        "reason": None if registered else _text(columns.get("register_reason")),
        "images": {
            "original": pictures.get("original"),
            "outline": pictures.get("outline"),
            "canon": pictures.get("canon"),
        },
        "centering": _centering_block(registered, ctr, pictures.get("centering")),
        "regions": _regions_block(index, registered, tiles, region_pictures),
    }


def _side_photo(tiles: pd.DataFrame, side: str) -> str | None:
    """The photo chosen for ``side``; mirrors ``centering_listing.listing_centering``.

    The selection is the same reduction ``listing_centering`` makes per side: one row
    per (photo, side), then the photo with a finite ``ctr_lr``, the highest
    ``ctr_confidence``, and finally the highest max ``sharpness``.
    """
    if tiles is None or len(tiles) == 0:
        return None
    if any(column not in tiles.columns for column in ("ctr_side", "ctr_lr", "ctr_confidence")):
        return None
    photo_id = (
        tiles["photo_id"].astype(str)
        if "photo_id" in tiles.columns
        else pd.Series(np.arange(len(tiles)), index=tiles.index).astype(str)
    )
    frame = pd.DataFrame(
        {
            "photo_id": photo_id,
            "side": tiles["ctr_side"].astype(str).str.strip().str.lower(),
            "lr": pd.to_numeric(tiles["ctr_lr"], errors="coerce"),
            "conf": pd.to_numeric(tiles["ctr_confidence"], errors="coerce"),
        },
        index=tiles.index,
    )
    sharpness = (
        pd.to_numeric(tiles["sharpness"], errors="coerce")
        if "sharpness" in tiles.columns
        else pd.Series(np.nan, index=tiles.index)
    )
    frame["sharpness"] = sharpness.groupby(
        [frame["photo_id"], frame["side"]]
    ).transform("max")
    photos = frame.drop_duplicates(subset=["photo_id", "side"], keep="first")
    candidates = photos.loc[
        (photos["side"] == side) & photos["lr"].notna() & np.isfinite(photos["lr"])
    ]
    if candidates.empty:
        return None
    chosen = candidates.sort_values(
        ["conf", "sharpness"], ascending=False, kind="stable", na_position="last"
    ).iloc[0]
    return str(chosen["photo_id"])


def _side_centering_block(values: dict, side: str, tiles: pd.DataFrame) -> dict | None:
    lr = _finite(values.get(f"{side}_lr"))
    tb = _finite(values.get(f"{side}_tb"))
    if lr is None:
        return None
    return {
        "lr": lr,
        "tb": tb,
        "psa_ratio_lr": psa_ratio(lr),
        "psa_ratio_tb": psa_ratio(tb) if tb is not None else None,
        "confidence": _finite(values.get(f"{side}_conf")),
        "photo": _side_photo(tiles, side),
    }


def listing_centering_block(tiles: pd.DataFrame) -> dict:
    """The listing-level ``centering`` section: one best photo per side, or ``None``."""
    values = listing_centering(tiles)
    return {
        "front": _side_centering_block(values, "front", tiles),
        "back": _side_centering_block(values, "back", tiles),
    }


def _decision(value: object) -> int | None:
    """The grade decision: 8, 9, 10, or ``None`` when there is no decision."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number in (8, 9, 10) else None


def attention_block(value: object) -> list[dict]:
    """The ``grade.attention`` list: JSON-safe entries, heaviest first, at most 12.

    A malformed entry (not a mapping, no usable weight, index or region) is dropped
    rather than passed on: the frontend reads this array directly.  The old grader
    reports ``[]``.
    """
    entries: list[dict] = []
    for item in value or ():
        if not isinstance(item, dict):
            continue
        weight = _finite(item.get("weight"))
        index = _decision_index(item.get("photo_index"))
        region = _text(item.get("region"))
        if weight is None or index is None or region is None:
            continue
        if region not in REGION_NAMES:
            # The schema's region enum is REGION_NAMES: a name outside it would
            # be served and then fail validation, so it is dropped here instead.
            continue
        entries.append({
            "photo_index": index,
            "side": _text(item.get("side")) or "unknown",
            "region": region,
            "weight": weight,
        })
    entries.sort(key=lambda entry: entry["weight"], reverse=True)
    return entries[:MAX_ATTENTION]


def normalise_result(result: dict) -> dict:
    """Upgrade a ``result.json`` written before schema 1.1, in place; return it.

    ``JobStore`` keeps finished jobs for a week, so on deploy day a job folder
    still holds a ``schema_version: "1"`` result: one with no top-level
    ``price`` and a ``grade`` block without ``grade``/``model_kind``/``attention``
    /``attention_image``.  Serving that verbatim would break the contract's "every
    key is always present", so the store passes every read through here.

    Only values a pre-1.1 document already implies are filled, never measured
    ones: no pricing ran, so ``price`` is ``None`` (not an invented dict); the
    old grader reported no attention, so ``attention`` is ``[]`` and
    ``attention_image`` is ``None``; it never recorded a decision, so ``grade``
    is ``None`` (read the v1 ``score`` instead); and pre-1.1 code wrote results
    with the old grader only, so ``model_kind`` is ``"gbm"``.  Everything the
    document does say — ``score``, ``p8``/``p9``/``p10``, ``can_tell`` — is left
    exactly as stored.

    A document that is already 1.1 is returned untouched: its writer is 1.1 code
    and is responsible for its own keys.
    """
    if not isinstance(result, dict):
        return result
    if result.get("schema_version") == SCHEMA_VERSION:
        return result
    result["schema_version"] = SCHEMA_VERSION
    result.setdefault("price", None)
    grade = result.get("grade")
    if not isinstance(grade, dict):
        return result
    grade.setdefault("grade", None)
    grade.setdefault("model_kind", "gbm")
    grade.setdefault("attention", [])
    grade.setdefault("attention_image", None)
    return result


def _decision_index(value: object) -> int | None:
    """A photo index: a non-negative int, or ``None`` when it is not one."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def grade_block(score_out: dict, bundle) -> dict:
    """The ``grade`` section: ``score_photos``'s answer plus the model's honesty.

    The v1 fields are unchanged; schema 1.1 adds ``grade`` (the decision, or
    ``None`` when the grade cannot tell), ``model_kind``, ``attention`` (``[]`` for
    the old grader) and ``attention_image``.
    """
    metrics = (
        bundle.metrics.get("variants", {}).get(bundle.variant, {})
        if isinstance(bundle.metrics, dict)
        else {}
    )
    model_kind = (
        "gradernet"
        if str(score_out.get("model_kind") or "").lower() == "gradernet"
        else "gbm"
    )
    # ``bundle.metrics`` are the old GBM's held-out figures. When GraderNet grades they say
    # nothing about the model that spoke, and a swapped model would leave a stale number on
    # the page, so both values are ``null`` for a GraderNet result. The key (and its two
    # fields) stays present: schema 1.1 is unchanged and no consumer sees a missing key.
    accuracy = (
        {"balanced": None, "exact": None}
        if model_kind == "gradernet"
        else {
            "balanced": _finite(metrics.get("balanced")),
            "exact": _finite(metrics.get("exact")),
        }
    )
    interval = score_out.get("interval")
    return {
        "score": _finite(score_out.get("score")),
        "interval": None if interval is None else [float(v) for v in interval],
        "p8": _finite(score_out.get("p8")),
        "p9": _finite(score_out.get("p9")),
        "p10": _finite(score_out.get("p10")),
        "can_tell": bool(score_out.get("can_tell")),
        "reason": _text(score_out.get("reason")),
        "experimental": True,
        "model": bundle.version,
        "model_accuracy": accuracy,
        "grade": _decision(score_out.get("grade")),
        "model_kind": model_kind,
        "attention": attention_block(score_out.get("attention")),
        "attention_image": _text(score_out.get("attention_image")),
    }
