"""Registration correctness check and the owner's audit page.

``registration_check`` is the adoption gate: a relaxed rule or the segmentation
fallback may only become the default when the photos it newly registers look like
the right card as often as the photos that already registered. ``write_registration_audit``
renders ``dataset/registration_audit.html`` — thumbnails (at most 400 px across, the
found outline drawn on) for every ``register_method`` among the new successes and for
every remaining failure reason, plus the check's table.
"""
from __future__ import annotations

import base64
import html
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings

#: the spec's registration gate; a photo at or above it counts as registered.
REGISTER_QUALITY_MIN = 0.6
#: a newly registered photo must score at least this to look like the right card.
IDENTITY_FLOOR = 0.3
#: the median identity of new successes must stay within this of the baseline median.
MEDIAN_TOL = 0.05
#: at most this share of new successes may score below ``IDENTITY_FLOOR``.
SHARE_BELOW_TOL = 0.05

#: longest side of an audit thumbnail, in pixels (thumbnails stay <= 400 px across).
THUMB_MAX_PX = 400

_SUMMARY_KEYS = (
    "n_baseline",
    "n_new",
    "median_baseline",
    "median_new",
    "share_new_below_0_3",
    "passes",
)


def _success(df: pd.DataFrame) -> pd.Series:
    """Whether each row registers (quality >= the gate; missing quality never does)."""
    return df["register_quality"].fillna(0.0) >= REGISTER_QUALITY_MIN


def _front_identity(df: pd.DataFrame) -> pd.Series:
    """Front photos (``is_back`` false) whose ``identity_score`` is known."""
    if "is_back" in df.columns:
        front = df["is_back"] == False  # noqa: E712 - NaN must not count as front
    else:
        front = pd.Series(True, index=df.index)
    if "identity_score" in df.columns:
        known = df["identity_score"].notna()
    else:
        known = pd.Series(False, index=df.index)
    return front & known


def _aligned(baseline: pd.DataFrame, candidate: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both frames reindexed to the union of their (string) ``photo_id`` values."""
    b = baseline.drop_duplicates("photo_id").copy()
    c = candidate.drop_duplicates("photo_id").copy()
    b.index = b["photo_id"].astype(str)
    c.index = c["photo_id"].astype(str)
    ids = b.index.union(c.index)
    return b.reindex(ids), c.reindex(ids)


def _passes(median_baseline: float | None, median_new: float | None, share: float) -> bool:
    if median_new is None:  # no new successes: nothing to reject
        return True
    if median_baseline is None:  # new successes but no reference to compare against
        return False
    return bool(abs(median_new - median_baseline) <= MEDIAN_TOL and share <= SHARE_BELOW_TOL)


def _summary(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    baseline_success: pd.Series,
    new: pd.Series,
) -> dict:
    n_baseline = int(baseline_success.sum())
    n_new = int(new.sum())
    median_baseline = (
        float(baseline.loc[baseline_success, "identity_score"].median()) if n_baseline else None
    )
    median_new = float(candidate.loc[new, "identity_score"].median()) if n_new else None
    share_new_below_0_3 = (
        float((candidate.loc[new, "identity_score"] < IDENTITY_FLOOR).mean()) if n_new else 0.0
    )
    return {
        "n_baseline": n_baseline,
        "n_new": n_new,
        "median_baseline": median_baseline,
        "median_new": median_new,
        "share_new_below_0_3": share_new_below_0_3,
        "passes": _passes(median_baseline, median_new, share_new_below_0_3),
    }


def _single_mask(df: pd.DataFrame) -> pd.Series:
    """Fetched, non-duplicate rows (the same definition the CLI reports)."""
    ingest = (
        df["ingest_ok"].fillna(False).astype(bool)
        if "ingest_ok" in df.columns
        else pd.Series(True, index=df.index)
    )
    duplicate_null = (
        pd.isna(df["duplicate_of"])
        if "duplicate_of" in df.columns
        else pd.Series(True, index=df.index)
    )
    return ingest & duplicate_null


def _focus_mask(df: pd.DataFrame) -> pd.Series:
    """Focus photos (rev 3): ``position == 0`` and not flagged ``mismatch``."""
    mask = pd.Series(True, index=df.index)
    if "position" in df.columns:
        mask &= df["position"] == 0
    if "match_confidence" in df.columns:
        mask &= df["match_confidence"] != "mismatch"
    return mask


def _share(mask: pd.Series) -> float:
    total = len(mask)
    return float(mask.sum()) / total if total else 0.0


def _share_within(base: pd.Series, registered: pd.Series) -> float:
    """Share of ``base`` rows that register (0.0 on an empty base)."""
    n = int(base.sum())
    return float((base & registered).sum()) / n if n else 0.0


def _registration_shares(candidate: pd.DataFrame) -> dict:
    single = _single_mask(candidate)
    registered = _success(candidate)

    by_holder: dict[str, float] = {}
    if "holder" in candidate.columns:
        for holder, sub in candidate.loc[single].groupby("holder", dropna=False):
            by_holder[str(holder)] = float(
                (sub["register_quality"].fillna(0.0) >= REGISTER_QUALITY_MIN).mean()
            )

    slabs_by_grader: dict[str, float] = {}
    if "holder" in candidate.columns and "grader" in candidate.columns:
        slabs = candidate.loc[single & (candidate["holder"] == "slab")]
        for grader, sub in slabs.groupby("grader", dropna=False):
            slabs_by_grader[str(grader)] = float(
                (sub["register_quality"].fillna(0.0) >= REGISTER_QUALITY_MIN).mean()
            )

    return {
        "overall": _share_within(single, registered),
        "focus": _share_within(single & _focus_mask(candidate), registered),
        "by_holder": by_holder,
        "slabs_by_grader": slabs_by_grader,
    }


def registration_check(baseline: pd.DataFrame, candidate: pd.DataFrame) -> dict:
    """The adoption gate. Both inputs are measured tables keyed by ``photo_id``.

    "New" means ``register_quality >= 0.6`` in ``candidate`` but not in ``baseline``.
    The identity comparison uses front photos with a non-null ``identity_score``.
    """
    b, c = _aligned(baseline, candidate)

    baseline_success = _success(b) & _front_identity(b)
    candidate_success = _success(c) & _front_identity(c)
    new = candidate_success & ~baseline_success

    result = _summary(b, c, baseline_success, new)

    # The same summary per register_method: the baseline side stays the overall
    # existing successes (the reference every new method is compared against), and
    # the "new" side is restricted to that method's newly registered photos.
    by_method: dict[str, dict] = {}
    methods = sorted(str(m) for m in c.loc[new, "register_method"].dropna().unique())
    for method in methods:
        method_new = new & (c["register_method"].astype(str) == method)
        by_method[method] = _summary(b, c, baseline_success, method_new)

    result["by_method"] = by_method
    result["registration"] = _registration_shares(candidate)
    return result


# ---------------------------------------------------------------------------
# Audit page
# ---------------------------------------------------------------------------

def _read_image(local_path: object) -> np.ndarray | None:
    if not isinstance(local_path, str) or not Path(local_path).exists():
        return None
    data = np.fromfile(local_path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _with_quad(img: np.ndarray, quad_xy: object) -> np.ndarray:
    out = img.copy()
    if quad_xy is None:
        return out
    try:
        points = np.asarray(quad_xy, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return out
    if points.shape[0] != 4 or not np.isfinite(points).all():
        return out
    thickness = max(2, int(round(max(img.shape[:2]) / 250)))
    cv2.polylines(out, [np.round(points).astype(np.int32)], True, (0, 255, 0), thickness, cv2.LINE_AA)
    return out


def _thumbnail(img: np.ndarray) -> np.ndarray:
    longest = max(img.shape[:2])
    if longest <= THUMB_MAX_PX:
        return img
    scale = THUMB_MAX_PX / float(longest)
    size = (max(1, int(round(img.shape[1] * scale))), max(1, int(round(img.shape[0] * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _data_uri(img: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def _fmt(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, float):
        return f"{value:.3f}"
    return html.escape(str(value))


def _check_tables(result: dict) -> str:
    header = "".join(f"<th>{html.escape(key)}</th>" for key in _SUMMARY_KEYS)
    top_cells = "".join(f"<td>{_fmt(result[key])}</td>" for key in _SUMMARY_KEYS)
    top = f'<table class="check"><tr><th></th>{header}</tr><tr><td>overall</td>{top_cells}</tr></table>'

    by_method = result.get("by_method", {})
    method_rows: list[str] = []
    for method, summary in by_method.items():
        method_rows.append(
            f"<tr><td>{html.escape(method)}</td>"
            + "".join(f"<td>{_fmt(summary[key])}</td>" for key in _SUMMARY_KEYS)
            + "</tr>"
        )
    methods_table = (
        f'<table class="check"><tr><th>method</th>{header}</tr>{"".join(method_rows)}</table>'
    )

    registration = result.get("registration", {})
    reg_rows = [
        "<tr><th>share</th><th>value</th></tr>",
        f"<tr><td>overall</td><td>{_fmt(registration.get('overall'))}</td></tr>",
        f"<tr><td>focus</td><td>{_fmt(registration.get('focus'))}</td></tr>",
        f"<tr><td>by_holder</td><td>{html.escape(json.dumps(registration.get('by_holder', {}), sort_keys=True))}</td></tr>",
        f"<tr><td>slabs_by_grader</td><td>{html.escape(json.dumps(registration.get('slabs_by_grader', {}), sort_keys=True))}</td></tr>",
    ]
    registration_table = f'<table class="check">{"".join(reg_rows)}</table>'
    return top + methods_table + registration_table


def _bucket(
    photo_ids: list[str],
    records: pd.DataFrame,
    quads: pd.Series,
    seed: int,
    per_bucket: int,
) -> str:
    picked = random.Random(seed).sample(sorted(photo_ids), min(per_bucket, len(photo_ids)))
    cards: list[str] = []
    for photo_id in picked:
        if photo_id not in records.index:
            continue
        record = records.loc[photo_id]
        img = _read_image(record.get("local_path"))
        if img is None:
            continue
        quad = quads.get(photo_id) if photo_id in quads.index else None
        thumb = _thumbnail(_with_quad(img, quad))
        uri = _data_uri(thumb)
        if not uri:
            continue
        cards.append(
            f'<figure><img src="{uri}" alt="{html.escape(photo_id)}">'
            f"<figcaption>{html.escape(photo_id)}</figcaption></figure>"
        )
    if not cards:
        return '<p class="empty">no readable photos</p>'
    return f'<div class="grid">{"".join(cards)}</div>'


def write_registration_audit(
    settings: Settings,
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    per_bucket: int = 20,
    seed: int = 0,
) -> Path:
    """Render ``dataset/registration_audit.html`` and return its path."""
    result = registration_check(baseline, candidate)
    b, c = _aligned(baseline, candidate)

    records = candidate.drop_duplicates("photo_id").copy()
    records.index = records["photo_id"].astype(str)

    quads = pd.Series(dtype=object)
    if settings.registered_path.exists():
        registered = pd.read_parquet(settings.registered_path)
        if "quad_xy" in registered.columns:
            quads = registered.drop_duplicates("photo_id").set_index("photo_id")["quad_xy"]
            quads.index = quads.index.astype(str)

    rng = random.Random(seed)

    # New successes grouped by register_method.
    baseline_success = _success(b) & _front_identity(b)
    candidate_success = _success(c) & _front_identity(c)
    new = candidate_success & ~baseline_success
    method_sections: list[str] = []
    for method in sorted(str(m) for m in c.loc[new, "register_method"].dropna().unique()):
        ids = [str(i) for i in c.index[new & (c["register_method"].astype(str) == method)]]
        method_sections.append(
            f"<h3>register_method: {html.escape(method)} ({len(ids)} new)</h3>"
            + _bucket(ids, records, quads, rng.randrange(1 << 30), per_bucket)
        )

    # Remaining failures grouped by register_reason.
    remaining = c["register_reason"].notna()
    failure_sections: list[str] = []
    for reason in sorted(str(r) for r in c.loc[remaining, "register_reason"].dropna().unique()):
        ids = [str(i) for i in c.index[remaining & (c["register_reason"].astype(str) == reason)]]
        failure_sections.append(
            f"<h3>reason: {html.escape(reason)} ({len(ids)})</h3>"
            + _bucket(ids, records, quads, rng.randrange(1 << 30), per_bucket)
        )

    html_doc = "\n".join(
        [
            '<!doctype html><html><head><meta charset="utf-8">',
            "<title>registration audit</title>",
            "<style>",
            "body { font-family: -apple-system, system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }",
            "h1, h2 { border-bottom: 1px solid #ccc; }",
            "h3 { margin: 1.5rem 0 0.5rem; }",
            "table.check { border-collapse: collapse; margin: 1rem 0; }",
            "table.check th, table.check td { border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: right; }",
            "table.check th { background: #f2f2f2; }",
            "table.check td:first-child { text-align: left; }",
            ".grid { display: flex; flex-wrap: wrap; gap: 0.75rem; }",
            ".grid figure { margin: 0; }",
            ".grid img { max-width: 400px; max-height: 400px; border: 1px solid #ddd; }",
            ".grid figcaption { font-size: 0.75rem; word-break: break-all; max-width: 400px; }",
            ".empty { color: #888; }",
            "</style></head><body>",
            "<h1>Registration audit</h1>",
            "<h2>Correctness check</h2>",
            _check_tables(result),
            "<h2>New successes by register_method</h2>",
            *method_sections,
            "<h2>Remaining failures by reason</h2>",
            *failure_sections,
            "</body></html>",
        ]
    )

    path = settings.guard_write(settings.dataset_dir / "registration_audit.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_doc, encoding="utf-8")
    return path
