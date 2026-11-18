"""Listing-level centering from the per-photo ``ctr_*`` columns (stage 3, piece 5).

``cardlab.centering.measure_centering`` measures centering one photo at a time and
``cardlab.measure.measure_photo`` copies the result onto every tile row of that photo,
so a tile frame repeats a photo's ``ctr_*`` values once per region. A listing is
centered once per side: front and back are different physical measurements on the same
card, so each side takes its own best photo.

Imports pandas and numpy only: this module is a plain frame reduction, with no
dependency on the alignment machinery or on the repo's config.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["listing_centering"]

#: the keys of the returned dict, in order: ``<side>_lr``, ``<side>_tb``, ``<side>_conf``.
_CENTERING_KEYS = ("front_lr", "front_tb", "front_conf", "back_lr", "back_tb", "back_conf")
#: the per-photo columns this reduction needs; without them every value is NaN.
_REQUIRED = ("ctr_side", "ctr_lr", "ctr_tb", "ctr_confidence")
_SIDES = ("front", "back")


def _nan_dict() -> dict[str, float]:
    return {key: float("nan") for key in _CENTERING_KEYS}


def _numeric(tiles: pd.DataFrame, name: str) -> pd.Series:
    """A column as float, NaN when the column is absent or a value is not a number."""
    if name not in tiles.columns:
        return pd.Series(np.nan, index=tiles.index, dtype=float)
    return pd.to_numeric(tiles[name], errors="coerce")


def listing_centering(tiles: pd.DataFrame) -> dict[str, float]:
    """One centering answer per side for a single listing's tile frame.

    The ``ctr_*`` values are constant per photo and repeated once per region row, so
    the frame is first reduced to one row per photo (and side), whose sharpest tile
    supplies the ``sharpness`` tiebreak. Per ``ctr_side`` the chosen photo is the one
    with a finite ``ctr_lr`` and the highest ``ctr_confidence``; equal confidences go to
    the higher max ``sharpness``. A side with no such photo is NaN, as is every value
    when the ``ctr_*`` columns are absent (a root that never measured centering).
    """
    out = _nan_dict()
    if tiles is None or len(tiles) == 0:
        return out
    if any(column not in tiles.columns for column in _REQUIRED):
        return out

    photo_id = (
        tiles["photo_id"].astype(str)
        if "photo_id" in tiles.columns
        else pd.Series(np.arange(len(tiles)), index=tiles.index).astype(str)
    )
    frame = pd.DataFrame({
        "photo_id": photo_id,
        "side": tiles["ctr_side"].astype(str).str.strip().str.lower(),
        "lr": _numeric(tiles, "ctr_lr"),
        "tb": _numeric(tiles, "ctr_tb"),
        "conf": _numeric(tiles, "ctr_confidence"),
    }, index=tiles.index)

    # One row per photo (its ctr_* values are constant across its tiles); the group's
    # sharpest tile supplies the sharpness tiebreak. Grouping by side as well keeps a
    # frame that reuses one photo_id for both sides from silently dropping the back side.
    frame["sharpness"] = (
        _numeric(tiles, "sharpness")
        .groupby([frame["photo_id"], frame["side"]])
        .transform("max")
    )
    photos = frame.drop_duplicates(subset=["photo_id", "side"], keep="first")

    for side in _SIDES:
        candidates = photos.loc[photos["side"] == side]
        candidates = candidates.loc[np.isfinite(candidates["lr"])]
        if candidates.empty:
            continue
        chosen = candidates.sort_values(
            ["conf", "sharpness"], ascending=False, kind="stable", na_position="last"
        ).iloc[0]
        out[f"{side}_lr"] = float(chosen["lr"])
        out[f"{side}_tb"] = float(chosen["tb"])
        out[f"{side}_conf"] = float(chosen["conf"])
    return out
