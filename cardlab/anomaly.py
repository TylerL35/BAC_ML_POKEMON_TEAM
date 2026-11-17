"""Stage 5 anomaly scoring: per-region, label-free, normalised within the photo.

Two scorers exist in slice 1:

* ``anomaly_border`` — edge whitening relative to the *cleanest* gradable
  corner/edge tile of the same photo. The whitening fraction on its own is not a
  defect score (a uniformly off-white border scores the same as a clean one), so it
  is centred by ``photo_min`` and scaled by ``WHITEN_FULL`` before clipping.
* ``anomaly_silhouette`` — the outline deviation from the ideal rounded rectangle in
  mm, scaled by ``SILHOUETTE_FULL_MM``.

Both are ``None`` for a tile that cannot be judged (``gradable`` is false) or whose
raw measure is ``None``; the scorer must not invent a number where there is no
measurement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WHITEN_FULL = 0.25
SILHOUETTE_FULL_MM = 2.0

#: corner and edge tiles participate in the per-photo whitening baseline; the
#: surface art has no border band and never carries a whitening fraction.
_CORNER_OR_EDGE = ("corner_", "edge_")


def score_tiles(tiles: pd.DataFrame) -> pd.DataFrame:
    """Add ``anomaly_border`` and ``anomaly_silhouette`` to the tile table.

    ``photo_min`` is the smallest ``whitening_frac`` among the photo's gradable
    corner and edge tiles, so a tile is scored against the best-looking border of
    the same card rather than against an absolute ideal.
    """
    out = tiles.copy()

    gradable = tiles["gradable"].astype(bool)
    corner_edge = tiles["tile_name"].astype(str).str.startswith(_CORNER_OR_EDGE)
    has_whitening = tiles["whitening_frac"].notna()

    baseline = tiles.loc[gradable & corner_edge & has_whitening]
    photo_min = tiles["photo_id"].map(
        baseline.groupby("photo_id")["whitening_frac"].min()
    )

    border = np.clip((tiles["whitening_frac"] - photo_min) / WHITEN_FULL, 0.0, 1.0)
    out["anomaly_border"] = border.where(gradable & has_whitening)

    silhouette = np.clip(tiles["outline_dev_mm"] / SILHOUETTE_FULL_MM, 0.0, 1.0)
    out["anomaly_silhouette"] = silhouette.where(
        gradable & tiles["outline_dev_mm"].notna()
    )
    return out
