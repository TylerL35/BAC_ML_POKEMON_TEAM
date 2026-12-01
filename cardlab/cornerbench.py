"""Step 1, Task 1: the hand-labelled real benchmark and its corner-error report.

The benchmark is the only real-photo ground truth the corner network is judged on: a
stratified sample of ``measured.parquet`` (including photos registration rejects), a
static click page the team labels, and the mm error between a predicted quad and the
clicked one. Nothing here trains anything; it measures.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cardlab.geometry import order_quad, px_per_mm

#: photos per holder for the ~300-photo benchmark (spec 4.3).
BENCH_STRATA: dict[str, int] = {"slab": 100, "toploader": 70, "sleeve": 70, "none": 60}

_COLUMNS = ["photo_id", "sha256", "local_path", "holder", "register_reason"]


def _holder(value: object) -> str:
    """A measured holder as one of the benchmark strata (unknown falls back to bare)."""
    text = "" if value is None or pd.isna(value) else str(value)
    return text if text in BENCH_STRATA else "none"


def _take(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """``n`` rows from ``pool`` in a seeded random order (all of them when short)."""
    if len(pool) <= n:
        return pool
    order = rng.permutation(len(pool))[:n]
    return pool.iloc[np.sort(order)]


def _labelable(frame: pd.DataFrame) -> pd.Series:
    """Rows the click page can show: a photo on disk that registration did not reject as unreadable."""

    def present(local_path: object) -> bool:
        return isinstance(local_path, str) and bool(local_path) and Path(local_path).exists()

    return frame["local_path"].map(present) & (frame["register_reason"] != "unreadable")


def sample_benchmark(
    measured: pd.DataFrame,
    strata: dict[str, int] = BENCH_STRATA,
    failed_share: float = 0.3,
    seed: int = 0,
) -> pd.DataFrame:
    """A deterministic, stratified sample of ``measured`` with a share of failures.

    Each stratum contributes its target count, split into rows registration rejected
    (``register_reason`` not null, but never ``multi_card``) and rows it accepted. Rows
    without a photo on disk, or that registration called ``unreadable``, are dropped before
    the split so the page never shows a broken image. The same frame and seed always give
    the same sample.
    """
    if measured is None or len(measured) == 0:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in _COLUMNS})
    frame = measured.reset_index(drop=True).copy()
    frame["holder"] = frame["holder"].map(_holder) if "holder" in frame.columns else "none"
    if "register_reason" not in frame.columns:
        frame["register_reason"] = None
    for column in _COLUMNS:
        if column not in frame.columns:
            frame[column] = None

    frame = frame[_labelable(frame)].reset_index(drop=True)
    if len(frame) == 0:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in _COLUMNS})

    rng = np.random.default_rng(seed)
    picked: list[pd.DataFrame] = []
    for holder, target in strata.items():
        target = int(target)
        if target <= 0:
            continue
        pool = frame[frame["holder"] == holder]
        failed = pool[
            pool["register_reason"].notna() & (pool["register_reason"] != "multi_card")
        ]
        accepted = pool[pool["register_reason"].isna()]
        n_failed = min(int(round(failed_share * target)), target, len(failed))
        n_accepted = min(target - n_failed, len(accepted))
        n_failed = min(target - n_accepted, len(failed))
        chosen = pd.concat(
            [_take(failed, n_failed, rng), _take(accepted, n_accepted, rng)]
        )
        picked.append(chosen)
    if not picked:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in _COLUMNS})
    out = pd.concat(picked, ignore_index=True)[_COLUMNS]
    return out.sort_values(["holder", "photo_id"], kind="stable").reset_index(drop=True)[_COLUMNS]


def _src(local_path: object) -> str:
    """A local photo as a ``file://`` URL (the page is local use only), else empty."""
    if not isinstance(local_path, str) or not local_path:
        return ""
    path = Path(local_path)
    return path.resolve().as_uri() if path.exists() else ""


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>cardlab corner labels</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 0; background: #111; color: #eee; }
 header { position: sticky; top: 0; background: #1b1b1b; padding: .6rem 1rem; z-index: 2;
          display: flex; gap: 1rem; align-items: center; }
 header button { font-size: 1rem; padding: .4rem .9rem; }
 main { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: .8rem; padding: .8rem; }
 figure { margin: 0; background: #222; border-radius: .4rem; overflow: hidden; }
 .wrap { position: relative; }
 img { display: block; width: 100%; cursor: crosshair; }
 svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
 figcaption { padding: .35rem .5rem; font-size: .8rem; color: #bbb; display: flex;
              justify-content: space-between; align-items: center; gap: .5rem; }
 .skip { background: #444; color: #eee; border: 0; border-radius: .25rem; padding: .2rem .5rem; cursor: pointer; }
 .done { outline: 2px solid #4caf50; }
 .done .skip, figure[data-skip="1"] .skip { background: #b71c1c; }
</style></head>
<body>
<header>
 <strong>Corner labels</strong>
 <span id="progress">0 / 0</span>
 <button id="export">Download labels.json</button>
 <button id="clear">Clear all</button>
 <span>Click the four card corners in any order. The card edge, not the slab.</span>
</header>
<main id="grid"></main>
<script>
const PHOTOS = __PHOTOS__;
const ORDER_KEY = "cardlab-corner-labels-v1";
const state = JSON.parse(localStorage.getItem(ORDER_KEY) || "{}");
const grid = document.getElementById("grid");

function save() { localStorage.setItem(ORDER_KEY, JSON.stringify(state)); update(); }
function update() {
  const done = Object.values(state).filter(v => v && (v.skip || v.points.length === 4)).length;
  document.getElementById("progress").textContent = done + " / " + PHOTOS.length;
}
function draw(fig, svg, entry) {
  svg.innerHTML = "";
  if (!entry) return;
  fig.dataset.skip = entry.skip ? "1" : "0";
  fig.classList.toggle("done", entry.skip || entry.points.length === 4);
  if (entry.skip) return;
  const pts = entry.points;
  const poly = pts.length === 4 ? '<polygon points="' + pts.map(p => p.join(",")).join(" ") + '" fill="rgba(76,175,80,.15)" stroke="#4caf50" stroke-width="3"/>' : "";
  svg.innerHTML = poly + pts.map((p, i) =>
    '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="6" fill="#fff" stroke="#4caf50" stroke-width="3"/>' +
    '<text x="' + (p[0] + 10) + '" y="' + (p[1] - 10) + '" fill="#fff" font-size="18">' + (i + 1) + '</text>'
  ).join("");
}
PHOTOS.forEach(photo => {
  const fig = document.createElement("figure");
  const wrap = document.createElement("div"); wrap.className = "wrap";
  const img = document.createElement("img"); img.src = photo.src; img.alt = photo.photo_id;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.setAttribute("preserveAspectRatio", "none");
  wrap.append(img, svg);
  img.addEventListener("load", () => svg.setAttribute("viewBox", "0 0 " + img.naturalWidth + " " + img.naturalHeight));
  const cap = document.createElement("figcaption");
  const name = document.createElement("span"); name.textContent = photo.photo_id;
  const skip = document.createElement("button"); skip.className = "skip"; skip.textContent = "skip";
  skip.onclick = () => { state[photo.photo_id] = {points: [], skip: true}; save(); draw(fig, svg, state[photo.photo_id]); };
  cap.append(name, skip);
  fig.append(wrap, cap); grid.append(fig);
  draw(fig, svg, state[photo.photo_id]);
  img.addEventListener("click", ev => {
    if (!img.naturalWidth) return;
    const rect = img.getBoundingClientRect();
    const x = (ev.clientX - rect.left) * img.naturalWidth / rect.width;
    const y = (ev.clientY - rect.top) * img.naturalHeight / rect.height;
    let entry = state[photo.photo_id];
    if (!entry || entry.skip || entry.points.length >= 4) entry = {points: [], skip: false};
    entry.points.push([Math.round(x * 100) / 100, Math.round(y * 100) / 100]);
    state[photo.photo_id] = entry; save(); draw(fig, svg, entry);
  });
});
document.getElementById("clear").onclick = () => {
  if (!confirm("Clear every label?")) return;
  Object.keys(state).forEach(k => delete state[k]); save(); location.reload();
};
document.getElementById("export").onclick = () => {
  const labels = PHOTOS.map(photo => {
    const entry = state[photo.photo_id] || {points: [], skip: false};
    return {photo_id: photo.photo_id, points: entry.points, skip: !!entry.skip};
  });
  const blob = new Blob([JSON.stringify({labels}, null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "labels.json";
  document.body.append(a); a.click(); a.remove();
};
update();
</script>
</body></html>
"""


def write_label_page(sample: pd.DataFrame, out_html: Path) -> Path:
    """Write the static click-label page; photos are ``file://`` URLs (local use only)."""
    photos = [
        {"photo_id": str(row["photo_id"]), "src": _src(row.get("local_path"))}
        for row in sample.to_dict("records")
    ]
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(
        _PAGE.replace("__PHOTOS__", json.dumps(photos, ensure_ascii=False)), encoding="utf-8"
    )
    return out_html


def _image_shape(local_path: object) -> tuple[int, int] | None:
    """``(height, width)`` of the sample photo, or ``None`` when it cannot be read."""
    import cv2

    if not isinstance(local_path, str) or not Path(local_path).exists():
        return None
    image = cv2.imread(local_path, cv2.IMREAD_COLOR)
    return None if image is None else image.shape[:2]


def import_labels(json_path: Path, sample: pd.DataFrame) -> pd.DataFrame:
    """Read the page's JSON into ``photo_id, sha256, holder, quad`` (skipped rows dropped).

    Points are source-image pixels. A row with fewer or more than four points, or a point
    outside its photo, raises ``ValueError`` naming the photo.
    """
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    entries = payload.get("labels", []) if isinstance(payload, dict) else []
    known = sample.set_index("photo_id").to_dict("index")
    rows: list[dict] = []
    for entry in entries:
        photo_id = str(entry.get("photo_id"))
        if entry.get("skip"):
            continue
        points = entry.get("points") or []
        if len(points) != 4:
            raise ValueError(f"{photo_id}: expected 4 corner points, got {len(points)}")
        points = np.asarray(points, dtype=np.float64).reshape(4, 2)
        row = known.get(photo_id)
        if row is None:
            raise ValueError(f"{photo_id}: not in the benchmark sample")
        shape = _image_shape(row.get("local_path"))
        if shape is not None:
            height, width = shape
            inside = (
                (points[:, 0] >= 0)
                & (points[:, 0] <= width)
                & (points[:, 1] >= 0)
                & (points[:, 1] <= height)
            )
            if not bool(inside.all()):
                raise ValueError(f"{photo_id}: a corner point is outside the {width}x{height} image")
        rows.append(
            {
                "photo_id": photo_id,
                "sha256": row.get("sha256"),
                "holder": row.get("holder", "none"),
                "quad": [float(v) for v in order_quad(points).reshape(-1)],
            }
        )
    return pd.DataFrame(rows, columns=["photo_id", "sha256", "holder", "quad"])


def corner_error_mm(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-corner distance (mm) between a predicted and a true quad, both reordered."""
    p = order_quad(np.asarray(pred, dtype=np.float32))
    t = order_quad(np.asarray(truth, dtype=np.float32))
    return np.linalg.norm(p - t, axis=1) / px_per_mm(t)


def _summary(errors: list[np.ndarray], n: int, registered: int) -> dict:
    if errors:
        flat = np.array([float(np.mean(e)) for e in errors])
        median = float(np.median(flat))
        p90 = float(np.percentile(flat, 90))
    else:
        median = p90 = None
    return {"n": int(n), "registered": int(registered), "median_mm": median, "p90_mm": p90}


def bench_report(bench: pd.DataFrame, predictions: dict[str, np.ndarray | None]) -> dict:
    """Corner-error statistics overall and per holder; unregistered photos count in ``n``."""
    by_holder: dict[str, list[np.ndarray]] = {}
    counts: dict[str, list[int]] = {}
    all_errors: list[np.ndarray] = []
    n_all = registered_all = 0
    truth = {
        str(row["photo_id"]): np.asarray(row["quad"], dtype=np.float32).reshape(4, 2)
        for row in bench.to_dict("records")
        if row.get("quad") is not None and not (isinstance(row.get("quad"), float) and np.isnan(row["quad"]))
    }
    for row in bench.to_dict("records"):
        photo_id = str(row["photo_id"])
        holder = str(row.get("holder", "none"))
        errors = by_holder.setdefault(holder, [])
        count = counts.setdefault(holder, [0, 0])
        count[0] += 1
        n_all += 1
        pred = predictions.get(photo_id)
        truth_quad = truth.get(photo_id)
        if pred is None:
            continue
        count[1] += 1
        registered_all += 1
        if truth_quad is None:
            continue
        error = corner_error_mm(np.asarray(pred, dtype=np.float32), truth_quad)
        errors.append(error)
        all_errors.append(error)
    report: dict = {
        holder: _summary(errors, counts[holder][0], counts[holder][1])
        for holder, errors in by_holder.items()
    }
    report["all"] = _summary(all_errors, n_all, registered_all)
    return report


def _mm_text(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_report(report: dict) -> str:
    """The benchmark report as plain text, one holder per line."""
    lines = [f"{'holder':<12}{'n':>6}{'reg':>6}{'median mm':>12}{'p90 mm':>10}"]
    for holder in sorted(report, key=lambda h: (h == "all", h)):
        row = report[holder]
        lines.append(
            f"{holder:<12}{row['n']:>6}{row['registered']:>6}"
            f"{_mm_text(row['median_mm']):>12}{_mm_text(row['p90_mm']):>10}"
        )
    return "\n".join(lines)


def _read_photo(path: object) -> np.ndarray | None:
    import cv2

    if not isinstance(path, str) or not Path(path).exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _measured_paths(settings) -> dict[str, dict]:
    """``photo_id -> {local_path, card_id}`` from ``measured.parquet`` when it exists."""
    path = settings.measured_path
    if not path.exists():
        return {}
    measured = pd.read_parquet(path)
    out: dict[str, dict] = {}
    for row in measured.to_dict("records"):
        out[str(row.get("photo_id"))] = {
            "local_path": row.get("local_path"),
            "card_id": row.get("card_id"),
        }
    return out


def _identity_parity(
    bench: pd.DataFrame, rules: dict[str, object], net: dict[str, object]
) -> dict:
    holders = sorted({str(h) for h in bench["holder"].tolist()})
    out: dict[str, dict] = {}
    for holder in holders:
        ids = [
            str(row["photo_id"])
            for row in bench.to_dict("records")
            if str(row.get("holder")) == holder
        ]
        def mean(scores: dict[str, object]) -> float | None:
            values = [
                float(scores[p]) for p in ids
                if scores.get(p) is not None and np.isfinite(float(scores[p]))
            ]
            return float(np.mean(values)) if values else None
        rules_mean, net_mean = mean(rules), mean(net)
        out[holder] = {
            "rules": rules_mean,
            "net": net_mean,
            "delta": (
                None if rules_mean is None or net_mean is None else net_mean - rules_mean
            ),
        }
    return out


def run_bench(settings, finder, mode: str) -> dict:
    """Register every benchmark photo in ``rules``, ``fallback`` or ``first`` mode.

    Returns the corner-error report plus per-holder identity parity (the network run
    against a rules-only run on the same photos) and how many rules failures it rescued.
    """
    from cardlab.config import Settings
    from cardlab.pristine import load_pristine
    from cardlab.register import register_photo

    if mode not in ("rules", "fallback", "first"):
        raise ValueError(f"mode must be rules, fallback or first, got {mode!r}")
    bench = pd.read_parquet(settings.corner_bench_path)
    paths = _measured_paths(settings)
    rules_settings = (
        settings if mode == "rules" else settings.model_copy(update={"corner_net": "off"})
    )
    net_settings = settings.model_copy(update={"corner_net": mode})
    pristines: dict[str, object] = {}

    predictions: dict[str, np.ndarray | None] = {}
    rules_identity: dict[str, object] = {}
    net_identity: dict[str, object] = {}
    rules_registered = 0
    rescued = 0
    for row in bench.to_dict("records"):
        photo_id = str(row["photo_id"])
        info = paths.get(photo_id, {})
        local_path = info.get("local_path", row.get("local_path"))
        image = _read_photo(local_path)
        if image is None:
            predictions[photo_id] = None
            rules_identity[photo_id] = None
            net_identity[photo_id] = None
            continue
        card_id = info.get("card_id")
        pristine = None
        if card_id is not None:
            if str(card_id) not in pristines:
                set_id = str(card_id).split("-")[0]
                local_id = str(card_id).split("-")[-1]
                path = settings.pristine_dir / set_id / f"{local_id}.webp"
                pristines[str(card_id)] = load_pristine(path) if path.exists() else None
            pristine = pristines[str(card_id)]
        rules = register_photo(image, pristine, "unknown", rules_settings)
        rules_identity[photo_id] = rules.identity_score
        rules_registered += int(rules.quad is not None)
        if mode == "rules":
            predictions[photo_id] = rules.quad
            net_identity[photo_id] = rules.identity_score
            continue
        net = register_photo(
            image, pristine, "unknown", net_settings, corner_finder=finder
        )
        net_identity[photo_id] = net.identity_score
        predictions[photo_id] = net.quad
        rescued += int(rules.quad is None and net.quad is not None)

    report = bench_report(bench, predictions)
    report["parity"] = _identity_parity(bench, rules_identity, net_identity)
    report["rescued"] = int(rescued)
    report["rules_registered"] = int(rules_registered)
    report["mode"] = mode
    return report
