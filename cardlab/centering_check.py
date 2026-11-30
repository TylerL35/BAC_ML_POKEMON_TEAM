"""Stage 3 piece 6: the centering validation report and wrong-card calibration.

``summarize`` reduces ``measured.parquet`` into the report's headline numbers with
these definitions (verbatim from the brief):

* **eligible** -- ``ingest_ok`` and ``duplicate_of`` null and ``register_quality``
  >= ``settings.register_quality_min`` and ``match_confidence != "mismatch"`` and
  ``card_id`` not null.
* **front / back** -- eligible with ``is_back != True`` / ``is_back == True``.
* **coverage** -- the share of each side with a finite ``ctr_lr``; **reasons** are
  the ``ctr_reason`` counts among the unmeasured; **methods** are the ``ctr_method``
  counts among the measured.
* **listing value** -- ``listing_centering`` over each ``item_id``'s eligible rows,
  then ``off = max(|front_lr - 0.5|, |front_tb - 0.5|)``.
* **PSA grade** -- ``pd.to_numeric(grade_raw)`` where ``grader`` upper-cased is
  ``"PSA"`` and the grade is in ``{8, 9, 10}``.

``wrong_card_confidences`` aligns sampled eligible registered fronts against random
*other* card references (the ``--calibrate`` signal), ``suggest_align_min`` turns
the wrong-card p99 into the smallest sensible ``centering_align_min``, and ``run``
writes ``dataset/centering_check.json``, ``dataset/centering_by_holder.json`` and
``dataset/centering_check.html``. The existing stage 2 ``centering_audit.html`` is
never touched.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cardlab import pipeline, recenter
from cardlab.centering import (
    CenteringResult,
    align_to_reference,
    canon_warp,
    draw_centering_overlay,
    precision_check_align,
)
from cardlab.centering_listing import listing_centering
from cardlab.centering_refs import CenteringRefs, load_centering_refs
from cardlab.config import Settings
from cardlab.pristine import PristineRef
from cardlab.register import from_row

__all__ = [
    "eligible_holders",
    "psa10_target",
    "psa_listings",
    "run",
    "suggest_align_min",
    "summarize",
    "wrong_card_confidences",
]

#: the PSA grades the report separates and the wrong-card calibration covers.
_PSA_GRADES = (8, 9, 10)
#: JPEG quality for the base64-embedded overlay thumbnails.
_JPEG_QUALITY = 85


# ---------------------------------------------------------------------------
# Small frame helpers
# ---------------------------------------------------------------------------

def _series(frame: pd.DataFrame, name: str) -> pd.Series | None:
    return frame[name] if name in frame.columns else None


def _id_str(value: object) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _num_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _text_or_none(value: object) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _borders_or_none(value: object) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    try:
        values = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not np.isfinite(values).all():
        return None
    return (values[0], values[1], values[2], values[3])


def _eligible_mask(frame: pd.DataFrame, settings: Settings) -> pd.Series:
    """The brief's eligible mask: ingested, not a duplicate, registered, matched, card known."""
    n = len(frame)

    ingest = _series(frame, "ingest_ok")
    ingest_ok = ingest.fillna(False).astype(bool) if ingest is not None else pd.Series([True] * n)

    duplicate = _series(frame, "duplicate_of")
    duplicate_null = duplicate.isna() if duplicate is not None else pd.Series([True] * n)

    quality = _series(frame, "register_quality")
    if quality is None:
        quality_ok = pd.Series([True] * n)
    else:
        quality_ok = pd.to_numeric(quality, errors="coerce").fillna(-np.inf) >= settings.register_quality_min

    match = _series(frame, "match_confidence")
    if match is None:
        not_mismatch = pd.Series([True] * n)
    else:
        not_mismatch = match.fillna("").astype(str) != "mismatch"

    card = _series(frame, "card_id")
    card_ok = card.notna() if card is not None else pd.Series([False] * n)

    return (ingest_ok & duplicate_null & quality_ok & not_mismatch & card_ok).reset_index(drop=True)


def _front_back_finite(frame: pd.DataFrame, eligible: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """``(front, back, finite_lr)`` masks, all reset to the frame's positional index."""
    is_back = _series(frame, "is_back")
    is_back_bool = is_back.fillna(False).astype(bool) if is_back is not None else pd.Series([False] * len(frame))
    back = (eligible & is_back_bool).reset_index(drop=True)
    front = (eligible & ~is_back_bool).reset_index(drop=True)

    lr = _series(frame, "ctr_lr")
    finite = (
        np.isfinite(pd.to_numeric(lr, errors="coerce")).reset_index(drop=True)
        if lr is not None
        else pd.Series([False] * len(frame))
    )
    return front, back, finite


# ---------------------------------------------------------------------------
# Listing aggregation
# ---------------------------------------------------------------------------

def _front_choice(group: pd.DataFrame) -> str | None:
    """The front photo ``listing_centering`` would pick for one listing's rows."""
    required = ("ctr_side", "ctr_lr", "ctr_tb", "ctr_confidence")
    if not all(column in group.columns for column in required):
        return None
    photo_id = (
        group["photo_id"].astype(str)
        if "photo_id" in group.columns
        else pd.Series(np.arange(len(group)), index=group.index).astype(str)
    )
    sharp = (
        pd.to_numeric(group["sharpness"], errors="coerce")
        if "sharpness" in group.columns
        else pd.Series(np.nan, index=group.index)
    )
    cand = pd.DataFrame(
        {
            "photo_id": photo_id,
            "side": group["ctr_side"].astype(str).str.strip().str.lower(),
            "lr": pd.to_numeric(group["ctr_lr"], errors="coerce"),
            "conf": pd.to_numeric(group["ctr_confidence"], errors="coerce"),
            "sharp": sharp,
        },
        index=group.index,
    )
    cand = cand.loc[(cand["side"] == "front") & np.isfinite(cand["lr"])]
    if cand.empty:
        return None
    chosen = cand.sort_values(
        ["conf", "sharp"], ascending=False, kind="stable", na_position="last"
    ).iloc[0]
    return str(chosen["photo_id"])


def _listing_rows(frame: pd.DataFrame, eligible: pd.Series) -> pd.DataFrame:
    """One row per listing: its ``off``, PSA grade, chosen front photo and lr/tb.

    The listing key is ``item_id`` when the frame has one, else ``photo_id`` (a photo
    without a listing is its own listing); the output column is always ``item_id``.
    """
    columns = ["item_id", "off", "grade", "grader_upper", "chosen_photo_id", "front_lr", "front_tb"]
    key = "item_id" if "item_id" in frame.columns else "photo_id" if "photo_id" in frame.columns else None
    item = _series(frame, key) if key is not None else None
    if item is None:
        return pd.DataFrame(columns=columns)

    rows: list[dict] = []
    subset = frame.loc[eligible & item.notna()]
    for item_id, group in subset.groupby(key, sort=False):
        values = listing_centering(group)
        front_lr, front_tb = values["front_lr"], values["front_tb"]
        if np.isfinite(front_lr) and np.isfinite(front_tb):
            off = max(abs(front_lr - 0.5), abs(front_tb - 0.5))
        else:
            off = float("nan")

        first = group.iloc[0]
        grade = _num_or_none(first.get("grade_raw"))
        grader = first.get("grader")
        grader_upper = None
        if grader is not None:
            try:
                if not pd.isna(grader):
                    grader_upper = str(grader).upper()
            except (TypeError, ValueError):
                grader_upper = str(grader).upper()

        rows.append(
            {
                "item_id": item_id,
                "off": off,
                "grade": grade,
                "grader_upper": grader_upper,
                "chosen_photo_id": _front_choice(group),
                "front_lr": front_lr,
                "front_tb": front_tb,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def psa_listings(frame: pd.DataFrame, eligible: pd.Series) -> pd.DataFrame:
    """The report's PSA listing table: one row per listing, PSA-graded 8, 9 or 10.

    This is the one definition of the PSA targets: :func:`summarize` and
    :func:`cardlab.centering_holders.centering_by_holder` both reduce it.
    """
    listings = _listing_rows(frame, eligible)
    psa = listings.loc[listings["grader_upper"] == "PSA"]
    return psa.loc[psa["grade"].isin(_PSA_GRADES)]


def psa10_target(psa: pd.DataFrame) -> tuple[int, float]:
    """``(n_psa10, psa10_worse_than_60)`` from :func:`psa_listings`.

    Only PSA 10 listings with a measured front count; ``psa10_worse_than_60`` is the
    share of those whose ``off`` exceeds 0.10 (worse than 60/40), and 0.0 without any.
    """
    off = pd.to_numeric(psa["off"], errors="coerce") if "off" in psa.columns else pd.Series(dtype=float)
    grade = pd.to_numeric(psa["grade"], errors="coerce") if "grade" in psa.columns else pd.Series(dtype=float)
    measured = np.isfinite(off)
    tens = measured & (grade == 10)
    n_psa10 = int(tens.sum())
    worse = float((off[tens] > 0.10).mean()) if n_psa10 else 0.0
    return n_psa10, worse


# ---------------------------------------------------------------------------
# The summary
# ---------------------------------------------------------------------------

def summarize(measured: pd.DataFrame, settings: Settings) -> dict:
    """The report's headline numbers; a pure reduction of ``measured`` (no I/O)."""
    frame = measured.reset_index(drop=True)
    eligible = _eligible_mask(frame, settings)
    front, back, finite = _front_back_finite(frame, eligible)

    def share(side_mask: pd.Series) -> float:
        denominator = int(side_mask.sum())
        return int((side_mask & finite).sum()) / denominator if denominator else 0.0

    coverage_front = share(front)
    coverage_back = share(back)

    def reason_counts(side_mask: pd.Series) -> dict[str, int]:
        unmeasured = side_mask & ~finite
        if not unmeasured.any():
            return {}
        reason = _series(frame, "ctr_reason")
        if reason is None:
            return {"not_measured": int(unmeasured.sum())}
        values = reason[unmeasured].fillna("not_measured").astype(str)
        return {str(key): int(value) for key, value in values.value_counts().items()}

    reasons_front = reason_counts(front)
    reasons_back = reason_counts(back)

    measured_mask = eligible & finite
    method = _series(frame, "ctr_method")
    if method is None or not measured_mask.any():
        methods: dict[str, int] = {}
    else:
        methods = {
            str(key): int(value)
            for key, value in method[measured_mask].dropna().astype(str).value_counts().items()
        }

    psa = psa_listings(frame, eligible)
    n_psa10, psa10_worse_than_60 = psa10_target(psa)
    psa_measured = psa.loc[np.isfinite(pd.to_numeric(psa["off"], errors="coerce"))]
    off_num = pd.to_numeric(psa_measured["off"], errors="coerce")
    grade_num = pd.to_numeric(psa_measured["grade"], errors="coerce")

    median_off_by_grade: dict[int, float] = {}
    for grade in _PSA_GRADES:
        values = off_num[grade_num == grade]
        median_off_by_grade[grade] = float(np.median(values)) if len(values) else float("nan")

    grades_separate = bool(
        median_off_by_grade[10] < median_off_by_grade[9] < median_off_by_grade[8]
    )

    # Consistency: listings with at least two measured front photos whose lr and tb
    # spreads (max - min) are both <= 0.02.
    item = _series(frame, "item_id")
    consistency_listings = 0
    consistent = 0
    if item is not None:
        sub = frame.loc[front & finite & item.notna()]
        for _, group in sub.groupby("item_id", sort=False):
            if len(group) < 2:
                continue
            consistency_listings += 1
            lr_values = pd.to_numeric(group["ctr_lr"], errors="coerce")
            tb_values = pd.to_numeric(group["ctr_tb"], errors="coerce")
            if (lr_values.max() - lr_values.min() <= 0.02) and (
                tb_values.max() - tb_values.min() <= 0.02
            ):
                consistent += 1
    consistency = consistent / consistency_listings if consistency_listings else 0.0

    y = (grade_num == 10).astype(int)
    if len(psa_measured) and y.nunique() > 1:
        auc_10_vs_not = float(roc_auc_score(y, -off_num))
    else:
        auc_10_vs_not = None

    ctr_ms = _series(frame, "ctr_ms")
    if ctr_ms is not None and measured_mask.any():
        ms = pd.to_numeric(ctr_ms[measured_mask], errors="coerce").dropna().to_numpy()
        timing_ms = (
            {"p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}
            if ms.size
            else {"p50": float("nan"), "p95": float("nan")}
        )
    else:
        timing_ms = {"p50": float("nan"), "p95": float("nan")}

    p95_ms = timing_ms["p95"]
    targets = {
        "coverage_front": {"value": coverage_front, "target": 0.70, "pass": coverage_front >= 0.70},
        "coverage_back": {"value": coverage_back, "target": 0.70, "pass": coverage_back >= 0.70},
        "psa10_worse_than_60": {"value": psa10_worse_than_60, "target": 0.05, "pass": psa10_worse_than_60 <= 0.05},
        "grades_separate": {"value": grades_separate, "target": True, "pass": grades_separate},
        "consistency": {"value": consistency, "target": 0.80, "pass": consistency >= 0.80},
        "timing_p95_ms": {
            "value": p95_ms,
            "target": 1000.0,
            "pass": bool(np.isfinite(p95_ms) and p95_ms <= 1000.0),
        },
    }

    return {
        "coverage_front": coverage_front,
        "coverage_back": coverage_back,
        "reasons_front": reasons_front,
        "reasons_back": reasons_back,
        "methods": methods,
        "psa10_worse_than_60": psa10_worse_than_60,
        "n_psa10": n_psa10,
        "median_off_by_grade": median_off_by_grade,
        "grades_separate": grades_separate,
        "consistency": consistency,
        "n_consistency": consistency_listings,
        "auc_10_vs_not": auc_10_vs_not,
        "timing_ms": timing_ms,
        "targets": targets,
    }


# ---------------------------------------------------------------------------
# Wrong-card calibration
# ---------------------------------------------------------------------------

def _read_image(local_path: object) -> np.ndarray | None:
    if not isinstance(local_path, str) or not Path(local_path).exists():
        return None
    data = np.fromfile(local_path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _front_candidates(measured: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The eligible, registered fronts the calibration samples from."""
    frame = recenter._geometry_frame(measured, settings).reset_index(drop=True)
    eligible = _eligible_mask(frame, settings)
    is_back = _series(frame, "is_back")
    is_back_bool = is_back.fillna(False).astype(bool) if is_back is not None else pd.Series([False] * len(frame))
    front = (eligible & ~is_back_bool).reset_index(drop=True)

    quad = _series(frame, "quad_xy")
    registered = quad.notna().reset_index(drop=True) if quad is not None else pd.Series([False] * len(frame))
    return frame.loc[(front & registered).reset_index(drop=True)].reset_index(drop=True)


def eligible_holders(measured: pd.DataFrame, settings: Settings) -> list[str]:
    """The distinct holders among the calibration's eligible registered fronts, sorted."""
    candidates = _front_candidates(measured, settings)
    if "holder" not in candidates.columns or candidates.empty:
        return []
    return sorted(candidates["holder"].dropna().astype(str).unique())


def _sample_confidences(
    measured: pd.DataFrame,
    card_refs: dict[str, PristineRef],
    refs: CenteringRefs,
    settings: Settings,
    n: int,
    seed: int,
    holder: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(wrong_card, right_card)`` confidences for the same sampled eligible fronts.

    ``holder`` restricts the sample to that holder, so calibration can be read per
    holder; ``None`` samples every eligible front (today's behaviour).
    """
    candidates = _front_candidates(measured, settings)
    if holder is not None:
        if "holder" not in candidates.columns:
            candidates = candidates.iloc[0:0]
        else:
            candidates = candidates.loc[candidates["holder"].astype(str) == str(holder)]
        candidates = candidates.reset_index(drop=True)
    if candidates.empty:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    rng = np.random.default_rng(seed)
    picks = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)

    wrong: list[float] = []
    right: list[float] = []
    for index in picks:
        row = candidates.iloc[int(index)]
        img = _read_image(row.get("local_path"))
        if img is None:
            continue
        registration = from_row(row)
        if registration.quad is None:
            continue
        photo_canon = canon_warp(img, registration.quad)

        own_id = _id_str(row.get("card_id"))
        own = card_refs.get(own_id) if own_id is not None else None
        others = [
            reference
            for card_id, reference in card_refs.items()
            if card_id != own_id and reference is not None
        ]
        if own is not None:
            right.append(
                align_to_reference(photo_canon, own.canon_bgr, refs.front_frame_mm).confidence
            )
        if others:
            other = others[int(rng.integers(len(others)))]
            wrong.append(
                align_to_reference(photo_canon, other.canon_bgr, refs.front_frame_mm).confidence
            )
    return np.asarray(wrong, dtype=float), np.asarray(right, dtype=float)


def wrong_card_confidences(
    measured: pd.DataFrame,
    card_refs: dict[str, PristineRef],
    refs: CenteringRefs,
    settings: Settings,
    n: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """The confidences of ``n`` eligible registered fronts aligned to random other cards."""
    wrong, _ = _sample_confidences(measured, card_refs, refs, settings, n=n, seed=seed)
    return wrong


def suggest_align_min(wrong: np.ndarray) -> float:
    """``max(0.5, ceil(100 * percentile(wrong, 99)) / 100)``."""
    values = np.asarray(wrong, dtype=float)
    if values.size == 0:
        return 0.5
    p99 = float(np.percentile(values, 99))
    return max(0.5, float(np.ceil(100.0 * p99)) / 100.0)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _data_uri(img: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def _overlay_entry(row: pd.Series, caption: str) -> dict | None:
    img = _read_image(row.get("local_path"))
    if img is None:
        return None
    rot = row.get("ctr_rot180")
    rot180 = bool(rot) if rot is not None and not (isinstance(rot, float) and np.isnan(rot)) else False
    result = CenteringResult(
        side=_text_or_none(row.get("ctr_side")),
        lr=_num_or_none(row.get("ctr_lr")),
        tb=_num_or_none(row.get("ctr_tb")),
        borders_mm=_borders_or_none(row.get("ctr_borders_mm")),
        method=_text_or_none(row.get("ctr_method")),
        confidence=_num_or_none(row.get("ctr_confidence")),
        reason=_text_or_none(row.get("ctr_reason")),
        affine=None,
        rot180=rot180,
        ms=float(row.get("ctr_ms") or 0.0),
    )
    overlay = draw_centering_overlay(img, from_row(row), result)
    return {"caption": caption, "uri": _data_uri(overlay)}


def _caption_for(row: pd.Series) -> str:
    photo_id = _id_str(row.get("photo_id")) or "?"
    lr = _num_or_none(row.get("ctr_lr"))
    tb = _num_or_none(row.get("ctr_tb"))
    if lr is not None and tb is not None:
        conf = _num_or_none(row.get("ctr_confidence"))
        suffix = f" (conf {conf:.2f})" if conf is not None else ""
        return f"{photo_id} — lr {lr:.3f} / tb {tb:.3f}{suffix}"
    reason = _text_or_none(row.get("ctr_reason"))
    return f"{photo_id} — {reason or 'not_measured'}"


def _entries_for(frame: pd.DataFrame, indices: list[int]) -> list[dict]:
    entries: list[dict] = []
    for index in indices:
        row = frame.iloc[index]
        entry = _overlay_entry(row, _caption_for(row))
        if entry is not None:
            entries.append(entry)
    return entries


def _targets_table(targets: dict) -> str:
    rows: list[str] = []
    for name, target in targets.items():
        value = target["value"]
        goal = target["target"]
        value_text = f"{value:.3f}" if isinstance(value, float) else str(value)
        goal_text = f"{goal:.3f}" if isinstance(goal, float) else str(goal)
        pill = (
            '<span class="pill pass">PASS</span>'
            if bool(target["pass"])
            else '<span class="pill fail">FAIL</span>'
        )
        rows.append(
            f"<tr><td>{html.escape(name)}</td><td>{value_text}</td>"
            f"<td>{goal_text}</td><td>{pill}</td></tr>"
        )
    return (
        '<table class="targets"><thead><tr><th>check</th><th>value</th>'
        f'<th>target</th><th>result</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )


def _figures(entries: list[dict]) -> str:
    if not entries:
        return '<p class="note">none</p>'
    figures = [
        f'<figure><img src="{entry["uri"]}" alt="">'
        f'<figcaption>{html.escape(entry["caption"])}</figcaption></figure>'
        for entry in entries
        if entry["uri"]
    ]
    return f'<div class="grid">{"".join(figures)}</div>'


def _holder_table(holders: pd.DataFrame) -> str:
    """The per-holder coverage/outlier table, as plain HTML."""
    if holders is None or holders.empty:
        return '<p class="note">none</p>'
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in holders.columns)
    body: list[str] = []
    for record in holders.to_dict("records"):
        cells: list[str] = []
        for column in holders.columns:
            value = record[column]
            if isinstance(value, (int, np.integer)):
                cells.append(f"<td>{int(value)}</td>")
            elif isinstance(value, (float, np.floating)):
                cells.append(f"<td>{float(value):.3f}</td>")
            else:
                cells.append(f"<td>{html.escape(str(value))}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return (
        '<table class="holders"><thead><tr>'
        f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )


def _render_html(
    measured: pd.DataFrame,
    settings: Settings,
    summary: dict,
    n: int,
    seed: int,
    holders: pd.DataFrame | None = None,
) -> str:
    frame = recenter._geometry_frame(measured, settings).reset_index(drop=True)
    eligible = _eligible_mask(frame, settings)
    front, back, finite = _front_back_finite(frame, eligible)
    rng = np.random.default_rng(seed)

    def pick(mask: pd.Series, k: int) -> list[int]:
        indices = np.flatnonzero(mask.to_numpy())
        if len(indices) > k:
            indices = rng.choice(indices, size=k, replace=False)
        return [int(i) for i in indices]

    front_entries = _entries_for(frame, pick(front & finite, n))
    back_entries = _entries_for(frame, pick(back & finite, n))

    # Up to 30 overlays per failure reason, most common reasons first.
    unmeasured = ((front | back) & ~finite).reset_index(drop=True)
    reason_series = _series(frame, "ctr_reason")
    reason_sections: list[tuple[str, list[dict]]] = []
    if reason_series is not None and unmeasured.any():
        reason_labels = reason_series.fillna("not_measured").astype(str)
        for reason_name in reason_labels[unmeasured].value_counts().index:
            matched = np.flatnonzero(
                unmeasured.to_numpy() & (reason_labels.to_numpy() == reason_name)
            )
            entries = _entries_for(frame, [int(i) for i in matched[:30]])
            if entries:
                reason_sections.append((reason_name, entries))

    # Every PSA 10 listing worse than 60/40 (capped at 100), drawn on its chosen photo.
    bad = psa_listings(frame, eligible)
    bad = bad.loc[(bad["grade"] == 10) & (bad["off"] > 0.10)]
    by_photo = (
        frame.set_index(frame["photo_id"].astype(str))
        if "photo_id" in frame.columns
        else None
    )
    psa_entries: list[dict] = []
    for _, listing in bad.head(100).iterrows():
        photo_id = listing["chosen_photo_id"]
        if photo_id is None or by_photo is None or photo_id not in by_photo.index:
            continue
        row = by_photo.loc[photo_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        caption = (
            f"{listing['item_id']} — off {listing['off']:.3f} "
            f"(lr {listing['front_lr']:.3f} / tb {listing['front_tb']:.3f})"
        )
        entry = _overlay_entry(row, caption)
        if entry is not None:
            psa_entries.append(entry)

    sections: list[str] = [
        "<h2>Targets</h2>" + _targets_table(summary["targets"]),
        "<h2>By holder</h2>" + _holder_table(holders),
        f"<h2>Measured fronts ({len(front_entries)})</h2>" + _figures(front_entries),
        f"<h2>Measured backs ({len(back_entries)})</h2>" + _figures(back_entries),
    ]
    for reason_name, entries in reason_sections:
        sections.append(f"<h2>Unmeasured: {html.escape(reason_name)} ({len(entries)})</h2>" + _figures(entries))
    sections.append(
        f"<h2>PSA 10 worse than 60/40 ({len(psa_entries)})</h2>" + _figures(psa_entries)
    )

    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<title>centering check</title><style>"
        "body{font:14px system-ui;margin:2rem;color:#1a1a1a;max-width:1280px}"
        "h1,h2{border-bottom:1px solid #ccc;padding-bottom:4px}"
        "table{border-collapse:collapse;margin:0.5rem 0}"
        "th,td{border:1px solid #ccc;padding:0.3rem 0.6rem;text-align:right}"
        "th{background:#f2f2f2}td:first-child,th:first-child{text-align:left}"
        ".grid{display:flex;flex-wrap:wrap;gap:1rem}.grid figure{margin:0}"
        ".grid img{max-width:320px;max-height:460px;border:1px solid #ddd}"
        ".grid figcaption{font-size:0.8rem;margin-top:0.25rem;word-break:break-all}"
        ".pill{display:inline-block;padding:1px 9px;border-radius:9px;color:#fff;font-weight:600}"
        ".pill.pass{background:#2a9d4b}.pill.fail{background:#d33}"
        ".note{color:#555}</style></head><body>"
        "<h1>Centering check</h1>"
        f"<p class='note'>seed {seed}, overlay sample {n} per side, failure reasons capped at 30 each, "
        "PSA 10 worse-than-60/40 listings capped at 100. Images are base64-embedded JPEGs.</p>"
        + "".join(sections)
        + "</body></html>"
    )


def _json_safe(value):
    """Plain JSON-safe Python values; non-finite floats become null."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def run(settings: Settings, n: int = 50, seed: int = 0) -> tuple[Path, dict]:
    """Write ``dataset/centering_check.json``, ``centering_by_holder.json`` and ``.html``.

    Returns ``(html path, summary)``. ``centering_audit.html`` (the stage 2 report) is
    never touched.
    """
    from cardlab.centering_holders import centering_by_holder

    measured = pd.read_parquet(settings.measured_path)
    refs = load_centering_refs(settings)
    if refs is None:
        raise RuntimeError("no centering references: run `cardlab centering-refs` first")
    card_refs = pipeline._load_pristine_refs(measured, settings)

    summary = summarize(measured, settings)
    eligible_frame = measured.reset_index(drop=True)
    holders = centering_by_holder(
        eligible_frame.loc[_eligible_mask(eligible_frame, settings)]
    )
    payload = {
        **summary,
        "precision_check_align": precision_check_align(30),
        "refs_report": refs.report,
    }

    out_dir = settings.guard_write(settings.dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = settings.guard_write(settings.dataset_dir / "centering_check.json")
    json_path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n")

    holder_path = settings.guard_write(settings.dataset_dir / "centering_by_holder.json")
    holder_path.write_text(
        json.dumps(_json_safe(holders.to_dict("records")), indent=2, sort_keys=True) + "\n"
    )

    html_path = settings.guard_write(settings.dataset_dir / "centering_check.html")
    html_path.write_text(
        _render_html(measured, settings, summary, n, seed, holders), encoding="utf-8"
    )
    return html_path, summary
