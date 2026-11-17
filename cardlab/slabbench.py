"""Task 5b: benchmark the direct slab search against photos that fail rules v1."""
from __future__ import annotations

import base64
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.pristine import PristineRef, load_pristine
from cardlab.register import register_photo

#: a benchmark thumbnail is at most this many pixels wide.
_THUMB_W = 300


def sample_failed_slabs(measured: pd.DataFrame, n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Rows that are failed PSA title-graded slabs and can be retried by the direct search."""
    mask = (
        measured["ingest_ok"].fillna(False).astype(bool)
        & measured["duplicate_of"].isna()
        & (measured["grader"] == "PSA")
        & (measured["grade_source"] == "title")
        & (measured["holder"] == "slab")
        & measured["register_reason"].notna()
        & (measured["match_confidence"] != "mismatch")
    )
    subset = measured.loc[mask]
    return subset.sample(min(n, len(subset)), random_state=seed)


def _read_image(local_path: object) -> np.ndarray | None:
    if not isinstance(local_path, str):
        return None
    path = Path(local_path)
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _pristine_for(row: pd.Series, settings: Settings) -> PristineRef | None:
    set_id = row.get("card_set_id")
    local_id = row.get("card_local_id")
    if set_id is None or local_id is None or pd.isna(set_id) or pd.isna(local_id):
        return None
    path = settings.pristine_dir / str(set_id) / f"{local_id}.webp"
    if path.exists():
        return load_pristine(path)
    return None


def _thumbnail(img: np.ndarray, quad: np.ndarray | None, found: bool, reason: str | None) -> np.ndarray:
    """A JPEG-ready BGR thumbnail with the found quad drawn in green (or nothing)."""
    h, w = img.shape[:2]
    scale = _THUMB_W / w
    th = cv2.resize(img, (_THUMB_W, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    if quad is not None:
        pts = np.round(np.asarray(quad, dtype=np.float32) * scale).astype(np.int32).reshape(-1, 1, 2)
        colour = (0, 220, 0) if found else (0, 0, 220)
        cv2.polylines(th, [pts], True, colour, max(2, th.shape[0] // 150))
    return th


def _thumb_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _write_html(out_path: Path, rows: list[dict]) -> None:
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>slab bench</title>",
        "<style>body{font-family:system-ui;background:#111;color:#ddd;margin:2em}",
        "figure{display:inline-block;margin:8px;text-align:center;max-width:320px}",
        "figcaption{font-size:12px;margin-top:4px}.found{color:#6f6} .miss{color:#f66}</style>",
        "</head><body><h1>slab bench</h1>",
    ]
    for r in rows:
        cls = "found" if r["found"] else "miss"
        label = "found" if r["found"] else f"miss: {r['reason']}"
        parts.append(
            f"<figure><img src='data:image/jpeg;base64,{r['b64']}' width='{_THUMB_W}'>"
            f"<figcaption class='{cls}'>{label}</figcaption></figure>"
        )
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts))


def run_slab_bench(settings: Settings, baseline: Path, n: int = 200, seed: int = 0) -> dict:
    """Run the direct search over ``n`` failed PSA slabs and write ``dataset/slab_bench.html``."""
    settings = settings.model_copy(update={"registration_rules": "v2"})
    measured = pd.read_parquet(baseline)
    sample = sample_failed_slabs(measured, n=n, seed=seed)

    found = 0
    identity_fronts: list[float] = []
    reason_counts: Counter = Counter()
    rows: list[dict] = []
    found_rows: list[dict] = []

    for _, row in sample.iterrows():
        img = _read_image(row.get("local_path"))
        if img is None:
            reg = None
            reason = "unreadable"
        else:
            pristine = _pristine_for(row, settings)
            grader_hint = row.get("grader")
            reg = register_photo(img, pristine, "slab", settings, grader_hint=grader_hint)
            reason = reg.register_reason
        is_found = reg is not None and reg.quad is not None and reg.register_quality >= 0.6
        if is_found:
            found += 1
            if reg.is_back is False and reg.identity_score is not None:
                identity_fronts.append(float(reg.identity_score))
        key = "ok" if reason is None else (reason if isinstance(reason, str) else str(reason))
        reason_counts[key] += 1
        entry = {
            "found": is_found,
            "reason": None if is_found else key,
            "b64": _thumb_b64(_thumbnail(img, reg.quad if reg is not None else None, is_found, key)),
        }
        (found_rows if is_found else rows).append(entry)

    rows = found_rows + rows
    out_path = settings.guard_write(settings.dataset_dir / "slab_bench.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_html(out_path, rows)

    n_rows = int(len(sample))
    median_front = float(np.median(identity_fronts)) if identity_fronts else None
    return {
        "n": n_rows,
        "found": found,
        "share": found / n_rows if n_rows else 0.0,
        "median_identity_found_fronts": median_front,
        "reasons": dict(reason_counts),
    }
