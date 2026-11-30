"""Per-holder centering coverage, PSA outliers and a per-holder alignment threshold.

The headline ``centering-check`` numbers average every holder together, so a slab
corpus's failure hides inside the raw-card bulk. This module reduces an already
eligible ``measured`` frame (``ingest_ok``, not a duplicate, registered, matched and
card-known; the caller filters it) to one row per holder:

* ``eligible_fronts`` / ``eligible_backs`` -- the holder's rows by ``ctr_side``;
* ``coverage_front`` / ``coverage_back`` -- the share of those with a finite ``ctr_lr``;
* ``n_align`` / ``n_edge`` -- the measured rows by method;
* ``psa10_n`` / ``psa10_worse_than_60`` -- the report's own PSA 10 target, computed
  on the holder's rows through :mod:`cardlab.centering_check`'s definition.

``suggest_align_min_by_holder`` turns each holder's wrong-card p99 into a suggested
``centering_align_min_by_holder`` entry: ``ceil(100 * p99) / 100 + 0.03``, clamped to
[0.40, 0.50]. It only suggests -- config is edited by hand, after the owner agrees.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = ["HOLDER_COLUMNS", "centering_by_holder", "suggest_align_min_by_holder"]

#: the holder table's columns, in order.
HOLDER_COLUMNS = [
    "holder",
    "eligible_fronts",
    "coverage_front",
    "eligible_backs",
    "coverage_back",
    "n_align",
    "n_edge",
    "psa10_n",
    "psa10_worse_than_60",
]

#: today's threshold: a suggestion is never stricter than this.
_MAX_ALIGN_MIN = 0.50
#: the floor the plan sets: a suggestion never drops below this either.
_MIN_ALIGN_MIN = 0.40
#: headroom over the wrong-card p99, so the threshold is not a round-number cliff.
_SUGGEST_MARGIN = 0.03


def _column(frame: pd.DataFrame, name: str, default) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    return pd.Series([default] * len(frame), index=frame.index)


def _text(frame: pd.DataFrame, name: str) -> pd.Series:
    return _column(frame, name, "").astype(str).str.strip().str.lower()


def _finite_lr(frame: pd.DataFrame) -> pd.Series:
    return np.isfinite(pd.to_numeric(_column(frame, "ctr_lr", np.nan), errors="coerce"))


def _label_grades(labels: pd.DataFrame) -> pd.DataFrame:
    """``labels`` as ``(photo_id, grade_raw, grader)`` for its PSA records.

    Two label schemas are understood: ``measured``-style ``grade_raw`` (with an
    optional ``grader``) and the dataset's own ``label_type``/``value`` frame, whose
    ``psa_10``/``psa_other`` types are PSA grades.
    """
    if "photo_id" not in labels.columns:
        raise ValueError("labels needs a photo_id column")
    photo_id = labels["photo_id"].astype(str)
    if "grade_raw" in labels.columns:
        grade = pd.to_numeric(labels["grade_raw"], errors="coerce")
        grader = (
            labels["grader"].astype(str).str.upper()
            if "grader" in labels.columns
            else pd.Series("PSA", index=labels.index)
        )
    elif "value" in labels.columns:
        kind = _column(labels, "label_type", "psa")
        grade = pd.to_numeric(labels["value"], errors="coerce").where(kind.str.startswith("psa"))
        grader = pd.Series("PSA", index=labels.index)
    else:
        raise ValueError("labels needs grade_raw (with grader) or label_type and value")
    grades = pd.DataFrame({"photo_id": photo_id, "grade_raw": grade, "grader": grader})
    grades = grades.loc[grades["grader"].astype(str).str.upper() == "PSA"]
    return grades.drop_duplicates("photo_id")


def _with_labels(rows: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with ``labels``' PSA grades joined on ``photo_id`` (labels win)."""
    if "photo_id" not in rows.columns:
        raise ValueError("rows needs a photo_id column to join labels")
    frame = rows.copy()
    frame["photo_id"] = frame["photo_id"].astype(str)
    frame = frame.drop(columns=[name for name in ("grade_raw", "grader") if name in frame.columns])
    return frame.merge(_label_grades(labels), on="photo_id", how="left")


def _psa_targets(group: pd.DataFrame) -> tuple[int, float]:
    """The report's ``(n_psa10, psa10_worse_than_60)`` for one holder's rows.

    ``ctr_confidence`` is not part of this module's documented input columns; it only
    breaks ties between several photos of one listing, so a constant stands in.
    """
    from cardlab.centering_check import psa10_target, psa_listings

    if "ctr_confidence" not in group.columns:
        group = group.assign(ctr_confidence=1.0)
    eligible = pd.Series(True, index=group.index)
    return psa10_target(psa_listings(group, eligible))


def _holder_row(holder: str, group: pd.DataFrame) -> dict:
    group = group.reset_index(drop=True)
    side = _text(group, "ctr_side")
    method = _text(group, "ctr_method")
    finite = _finite_lr(group)
    front, back = side == "front", side == "back"
    n_front, n_back = int(front.sum()), int(back.sum())
    n_psa10, worse = _psa_targets(group)
    return {
        "holder": holder,
        "eligible_fronts": n_front,
        "coverage_front": int((front & finite).sum()) / n_front if n_front else 0.0,
        "eligible_backs": n_back,
        "coverage_back": int((back & finite).sum()) / n_back if n_back else 0.0,
        "n_align": int((method == "align").sum()),
        "n_edge": int((method == "edge").sum()),
        "psa10_n": n_psa10,
        "psa10_worse_than_60": worse,
    }


def centering_by_holder(
    rows: pd.DataFrame, labels: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per holder: coverage, methods and the PSA 10 target.

    ``rows`` is an *eligible* frame with ``holder``, ``ctr_side``, ``ctr_lr``,
    ``ctr_tb``, ``ctr_method``, ``ctr_reason`` and ``photo_id``; a ``grade_raw``/
    ``grader`` pair is used when present, and ``labels`` (joined on ``photo_id``)
    supplies the grade when given. Missing holders count as ``"unknown"``.
    """
    frame = rows.copy()
    if labels is not None:
        frame = _with_labels(frame, labels)
    frame = frame.reset_index(drop=True)
    if "holder" not in frame.columns:
        frame["holder"] = "unknown"
    frame["holder"] = frame["holder"].fillna("unknown").astype(str)
    table = [_holder_row(holder, group) for holder, group in frame.groupby("holder", sort=True)]
    return pd.DataFrame(table, columns=HOLDER_COLUMNS)


def suggest_align_min_by_holder(
    wrong: Mapping[str, float | np.ndarray],
) -> dict[str, float]:
    """Per holder ``ceil(100 * p99) / 100 + 0.03``, clamped to [0.40, 0.50].

    Each value is either a holder's array of wrong-card confidences (its p99 is
    taken here) or an already computed p99. A holder with no samples keeps 0.50.
    """
    out: dict[str, float] = {}
    for holder, values in wrong.items():
        array = np.asarray(values, dtype=float).reshape(-1)
        p99 = float(np.percentile(array, 99)) if array.size else _MAX_ALIGN_MIN
        raw = np.ceil(100.0 * p99) / 100.0 + _SUGGEST_MARGIN
        out[str(holder)] = float(min(_MAX_ALIGN_MIN, max(_MIN_ALIGN_MIN, round(raw, 2))))
    return out
