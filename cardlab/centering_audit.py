"""Task 8: audit the centering edge search on real photos.

``write_centering_audit`` renders ``dataset/centering_audit.html`` — for a sample
of registered front photos of plain-border cards whose centering is not measurable
(``centering_reason == "frame_occluded"``) it re-runs the centering edge search,
draws each side's search band and every scanline's chosen step, and gives a
per-side table of where the strongest step fell: inside the band, at the band's
inner limit, at its outer limit, or none (no step strong enough to matter).
"""
from __future__ import annotations

import base64
import html
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.measure import _native_warp, centering_scanline_diagnostics
from cardlab.pristine import PristineRef, load_pristine
from cardlab.register import from_row

#: a LAB delta-E step at or below this is "none" — no frame edge seen on that line.
_STRENGTH_MIN = 2.0
#: native px within which a chosen step counts as sitting *on* a band limit.
_LIMIT_EPS = 1.0
#: longest side of an embedded warp thumbnail, in pixels.
_THUMB_MAX = 480

_SIDES = ("l", "r", "t", "b")
_SIDE_LABELS = {"l": "left", "r": "right", "t": "top", "b": "bottom"}
_CLASSES = ("inside", "at_inner", "at_outer", "none", "glare")
_CLASS_COLOURS = {
    "inside": (0, 200, 0),      # green: the strongest step is inside the band
    "at_inner": (0, 140, 255),  # orange: pinned to the band's inner limit
    "at_outer": (255, 0, 255),  # magenta: pinned to the band's outer limit
    "none": (150, 150, 150),    # grey: no step above the strength floor
    "glare": (255, 255, 0),     # cyan: scanline rejected (L > 250)
}
_BAND_INNER_COLOUR = (0, 0, 255)   # red: inner limit
_BAND_OUTER_COLOUR = (255, 0, 0)   # blue: outer limit
_CARD_EDGE_COLOUR = (0, 255, 255)  # yellow: card edge


def _read_image(local_path: object) -> np.ndarray | None:
    if not isinstance(local_path, str) or not Path(local_path).exists():
        return None
    data = np.fromfile(local_path, dtype=np.uint8)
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


def _classify(offset: float, strength: float, band_lo: float, band_hi: float) -> str:
    """Where one scanline's strongest step fell relative to its search band."""
    if strength < _STRENGTH_MIN:
        return "none"
    if offset <= band_lo + _LIMIT_EPS:
        return "at_inner"
    if offset >= band_hi - _LIMIT_EPS:
        return "at_outer"
    return "inside"


def _classify_side(diag: dict) -> tuple[list[str], list[float]]:
    """Per-scanline classes and scanline positions for one side's diagnostics."""
    band_lo, band_hi = diag["band_lo"], diag["band_hi"]
    classes = [
        "glare" if bool(g) else _classify(float(o), float(s), band_lo, band_hi)
        for o, s, g in zip(diag["offsets"], diag["strengths"], diag["glare"])
    ]
    return classes, [float(v) for v in diag["scanlines"]]


def _step_xy(side: str, scan: float, offset: float, margin: int, native_w: int, native_h: int) -> tuple[float, float]:
    """The chosen step's (x, y) in the native-warp image."""
    if side == "l":
        return margin + offset, scan
    if side == "r":
        return margin + native_w - 1 - offset, scan
    if side == "t":
        return scan, margin + offset
    return scan, margin + native_h - 1 - offset


def _band_lines(side: str, band_lo: float, band_hi: float, margin: int, native_w: int, native_h: int) -> list[tuple[tuple, tuple]]:
    """The two band-limit segments (inner, outer) in native-warp coordinates."""
    if side == "l":
        inner = (margin + band_lo, margin, margin + band_lo, margin + native_h - 1)
        outer = (margin + band_hi, margin, margin + band_hi, margin + native_h - 1)
    elif side == "r":
        inner = (margin + native_w - 1 - band_lo, margin, margin + native_w - 1 - band_lo, margin + native_h - 1)
        outer = (margin + native_w - 1 - band_hi, margin, margin + native_w - 1 - band_hi, margin + native_h - 1)
    elif side == "t":
        inner = (margin, margin + band_lo, margin + native_w - 1, margin + band_lo)
        outer = (margin, margin + band_hi, margin + native_w - 1, margin + band_hi)
    else:
        inner = (margin, margin + native_h - 1 - band_lo, margin + native_w - 1, margin + native_h - 1 - band_lo)
        outer = (margin, margin + native_h - 1 - band_hi, margin + native_w - 1, margin + native_h - 1 - band_hi)
    return [inner, outer]


def _draw_debug(warped: np.ndarray, diags: dict, margin: int, native_w: int, native_h: int) -> np.ndarray:
    """Draw the card edge, each side's band limits and every scanline's chosen step."""
    out = warped.copy()
    h, w = out.shape[:2]
    thickness = max(1, h // 400)
    # Card edge rectangle (the region the distances are measured from).
    cv2.rectangle(
        out,
        (margin, margin),
        (margin + native_w - 1, margin + native_h - 1),
        _CARD_EDGE_COLOUR,
        thickness,
        cv2.LINE_AA,
    )
    for side in _SIDES:
        diag = diags[side]
        classes, scanlines = _classify_side(diag)
        inner, outer = _band_lines(side, diag["band_lo"], diag["band_hi"], margin, native_w, native_h)
        cv2.line(out, (int(round(inner[0])), int(round(inner[1]))), (int(round(inner[2])), int(round(inner[3]))), _BAND_INNER_COLOUR, thickness, cv2.LINE_AA)
        cv2.line(out, (int(round(outer[0])), int(round(outer[1]))), (int(round(outer[2])), int(round(outer[3]))), _BAND_OUTER_COLOUR, thickness, cv2.LINE_AA)
        for cls, scan, offset in zip(classes, scanlines, diag["offsets"]):
            x, y = _step_xy(side, scan, float(offset), margin, native_w, native_h)
            colour = _CLASS_COLOURS[cls]
            cv2.circle(out, (int(round(x)), int(round(y))), max(1, thickness), colour, -1, cv2.LINE_AA)
    return out


def _thumbnail(img: np.ndarray) -> np.ndarray:
    longest = max(img.shape[:2])
    if longest <= _THUMB_MAX:
        return img
    scale = _THUMB_MAX / float(longest)
    size = (max(1, int(round(img.shape[1] * scale))), max(1, int(round(img.shape[0] * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _data_uri(img: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def sample_rows(measured: pd.DataFrame, n: int = 50, seed: int = 0) -> pd.DataFrame:
    """Registered front photos of plain-border cards whose centering is ``frame_occluded``."""
    mask = (
        (measured["register_quality"].fillna(0.0) >= 0.6)
        & (measured["is_back"] == False)  # noqa: E712 - NaN must not count as front
        & (measured["border_kind"] == "plain")
        & (measured["centering_reason"] == "frame_occluded")
    )
    subset = measured.loc[mask]
    return subset.sample(min(n, len(subset)), random_state=seed)


def _audit_rows(settings: Settings, n: int, seed: int) -> tuple[list[dict], Counter]:
    """Run the diagnostics over the sample; return per-photo dicts and the side table."""
    measured = pd.read_parquet(settings.measured_path)
    registered = pd.read_parquet(settings.registered_path)
    need = ["photo_id", "quad_xy", "warp_matrix", "native_w", "native_h", "orientation"]
    merged = measured.merge(registered[need], on="photo_id", how="inner")
    sample = sample_rows(merged, n=n, seed=seed)

    table: Counter = Counter()
    rows: list[dict] = []
    for _, row in sample.iterrows():
        entry = _audit_photo(row, settings)
        if entry is not None:
            rows.append(entry)
            for side in _SIDES:
                for cls in entry["classes"][side]:
                    table[(side, cls)] += 1
    return rows, table


def _audit_photo(row: pd.Series, settings: Settings) -> dict | None:
    img = _read_image(row.get("local_path"))
    if img is None:
        return None
    pristine = _pristine_for(row, settings)
    if pristine is None:
        return None
    reg = from_row(row)
    if reg.quad is None or reg.native_w is None or reg.native_h is None:
        return None

    warped, margin = _native_warp(img, reg)
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    diags = centering_scanline_diagnostics(lab, margin, reg.native_w, reg.native_h, pristine)

    classes: dict[str, list[str]] = {}
    counts: dict[str, Counter] = {}
    for side in _SIDES:
        side_classes, _ = _classify_side(diags[side])
        classes[side] = side_classes
        counts[side] = Counter(side_classes)

    debug = _draw_debug(warped, diags, margin, reg.native_w, reg.native_h)
    uri = _data_uri(_thumbnail(debug))
    if not uri:
        return None
    return {
        "photo_id": str(row["photo_id"]),
        "uri": uri,
        "classes": classes,
        "counts": counts,
        "diags": {s: {k: diags[s][k] for k in ("frame_px", "band_lo", "band_hi")} for s in _SIDES},
    }


def _summary_table(table: Counter) -> str:
    header = "<tr><th>side</th>" + "".join(f"<th>{cls}</th>" for cls in _CLASSES) + "<th>total</th></tr>"
    rows = []
    for side in _SIDES:
        cells = "".join(f"<td>{table[(side, cls)]}</td>" for cls in _CLASSES)
        total = sum(table[(side, cls)] for cls in _CLASSES)
        rows.append(f"<tr><td>{_SIDE_LABELS[side]}</td>{cells}<td>{total}</td></tr>")
    return f'<table class="summary">{header}{"".join(rows)}</table>'


def _photo_figure(entry: dict) -> str:
    counts = entry["counts"]
    caption = entry["photo_id"]
    per_side = []
    for side in _SIDES:
        c = counts[side]
        parts = ", ".join(f"{cls}:{c[cls]}" for cls in _CLASSES)
        band = entry["diags"][side]
        per_side.append(
            f"<tr><td>{_SIDE_LABELS[side]}</td><td>{html.escape(parts)}</td>"
            f"<td>{band['frame_px']:.1f}</td><td>{band['band_lo']:.1f}–{band['band_hi']:.1f}</td></tr>"
        )
    per_side_html = (
        "<table><tr><th>side</th><th>inside / at_inner / at_outer / none / glare</th>"
        "<th>frame px</th><th>band</th></tr>" + "".join(per_side) + "</table>"
    )
    return (
        f'<figure><img src="{entry["uri"]}" alt="{html.escape(caption)}">'
        f"<figcaption>{html.escape(caption)}</figcaption>{per_side_html}</figure>"
    )


def _write_html(out_path: Path, rows: list[dict], table: Counter) -> None:
    doc = "\n".join(
        [
            '<!doctype html><html><head><meta charset="utf-8">',
            "<title>centering audit</title>",
            "<style>",
            "body { font-family: -apple-system, system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }",
            "h1, h2 { border-bottom: 1px solid #ccc; }",
            "table { border-collapse: collapse; margin: 0.5rem 0; }",
            "th, td { border: 1px solid #ccc; padding: 0.3rem 0.6rem; text-align: right; }",
            "th { background: #f2f2f2; }",
            "td:first-child, th:first-child { text-align: left; }",
            ".grid { display: flex; flex-wrap: wrap; gap: 1rem; }",
            ".grid figure { margin: 0; }",
            ".grid img { max-width: 360px; max-height: 520px; border: 1px solid #ddd; }",
            ".grid figcaption { font-size: 0.8rem; margin-top: 0.25rem; word-break: break-all; }",
            ".legend span { margin-right: 1.5rem; }",
            "</style></head><body>",
            "<h1>Centering audit</h1>",
            "<p>Sampled registered front photos of plain-border cards with "
            "centering_reason = frame_occluded. The yellow box is the card edge; the "
            "red and blue lines are each side's search-band inner and outer limits; "
            "each dot is one scanline's chosen step (green = inside, orange = at the "
            "inner limit, magenta = at the outer limit, grey = no step, "
            "cyan = glare-rejected).</p>",
            '<p class="legend">'
            "<span>green: inside</span><span>orange: at inner limit</span>"
            "<span>magenta: at outer limit</span><span>grey: none</span>"
            "<span>cyan: glare-rejected</span></p>",
            "<h2>Per-side table (scanlines across the whole sample)</h2>",
            _summary_table(table),
            "<h2>Photos</h2>",
            f'<div class="grid">{"".join(_photo_figure(r) for r in rows)}</div>',
            "</body></html>",
        ]
    )
    out_path.write_text(doc, encoding="utf-8")


def run_centering_audit(settings: Settings, n: int = 50, seed: int = 0) -> tuple[Path, dict]:
    """Run the audit, write ``dataset/centering_audit.html`` and return ``(path, summary)``."""
    rows, table = _audit_rows(settings, n=n, seed=seed)
    out_path = settings.guard_write(settings.dataset_dir / "centering_audit.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_html(out_path, rows, table)
    summary = {
        "photos_rendered": len(rows),
        "by_side": {
            side: {cls: table[(side, cls)] for cls in _CLASSES}
            for side in _SIDES
        },
        "totals": {
            cls: sum(table[(side, cls)] for side in _SIDES) for cls in _CLASSES
        },
    }
    return out_path, summary


def write_centering_audit(settings: Settings, n: int = 50, seed: int = 0) -> Path:
    """Render ``dataset/centering_audit.html`` and return its path."""
    path, _ = run_centering_audit(settings, n=n, seed=seed)
    return path
