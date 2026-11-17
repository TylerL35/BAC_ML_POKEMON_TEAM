"""Slice-1 QC report: the page a human reads before trusting the corpus.

The report is deliberately built from the Parquet files the pipeline wrote, not from
values copied into a document, so every number on the page can be re-derived by
re-running ``cardlab qc``. It answers five questions:

1. Funnel — how many candidate photos were discovered, fetched, registered and graded,
   split by holder, with the failure reason counts for every stage.
2. Centering — the ``centering_lr`` / ``centering_tb`` distribution as 20-bin bar rows
   next to the reason so many rows have no value, and the synthetic precision check
   from ``measure.precision_check`` measured against the +/- 0.5 % target.
3. Duplicates — the share of rows flagged ``duplicate_of``.
4. Sample — a random grid of real photos with the found quad drawn on a copy of the
   image, captioned with the photo id, holder, register quality, centering and the
   gradable regions. This is the human audit.
5. Leaks — ``dataset.find_leaks`` over the manifest: PASS, or the offending keys.

Everything is plain HTML with inline CSS and no plotting library: bar widths are
inline styles. Images are written under ``dataset/qc_assets/`` and are always
thumbnails drawn from a fresh decode of the source file; the source photos are never
modified.
"""
from __future__ import annotations

import html
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.dataset import find_leaks, physical_groups
from cardlab.measure import precision_check

#: the spec's registration gate; a photo at or above it counts as registered.
REGISTER_QUALITY_MIN = 0.6

#: centering precision target, +/- 0.5 % of the card width on the 0-1 scale.
CENTERING_TARGET = 0.005

#: bins over [0, 1] for the two centering histograms.
HIST_BINS = 20

#: longest side of a sample thumbnail, in pixels.
SAMPLE_MAX_PX = 400

#: funnel stages, in order.
STAGES = ("discovered", "downloaded", "registered", "gradable")

#: ``(stage, column)`` pairs ``reasons`` counts.
REASON_COLUMNS = (
    ("ingest", "ingest_reason"),
    ("register", "register_reason"),
    ("gradable", "gradable_reason"),
)

_CSS = (
    "body{font:13px system-ui;margin:24px;background:#f4f4f4;color:#111;max-width:1180px}"
    "h1{font-size:20px;margin:0 0 6px}h2{font-size:16px;margin:30px 0 8px;"
    "border-bottom:1px solid #ccc;padding-bottom:4px}"
    "h3{font-size:13px;margin:16px 0 4px}"
    "table{border-collapse:collapse;background:#fff;margin:8px 0}"
    "th,td{padding:3px 9px;border-bottom:1px solid #e6e6e6;text-align:left;"
    "font-variant-numeric:tabular-nums}th{background:#ececec;font-weight:600}"
    "tr.total td{font-weight:600;background:#f7f7f7}"
    ".note{color:#555;max-width:92ch;line-height:1.45}"
    ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}"
    ".card{background:#fff;padding:6px;border-left:4px solid #2a9d4b;font-size:11px;"
    "line-height:1.35;overflow-wrap:anywhere}.card.bad{border-color:#d33}"
    ".card img{width:100%;background:#ddd;display:block;margin-bottom:4px}"
    ".card p{margin:2px 0}.card .id{color:#555}"
    ".bar{display:flex;align-items:center;gap:6px;margin:1px 0;"
    "font-variant-numeric:tabular-nums}.bar b{width:80px;font-weight:400;color:#555}"
    ".bar span{height:12px;background:#4a78c2;display:inline-block}.bar i{font-style:normal}"
    ".pill{display:inline-block;padding:1px 9px;border-radius:9px;background:#2a9d4b;"
    "color:#fff;font-weight:600}.pill.fail{background:#d33}"
    ".num{font-weight:600}.cols{display:flex;gap:48px;flex-wrap:wrap}"
)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _flags(series: pd.Series | None, n: int) -> pd.Series:
    """A boolean mask of length `n`; an absent column is all-False."""
    if series is None:
        return pd.Series([False] * n)
    return series.fillna(False).astype(bool).reset_index(drop=True)


def funnel(corpus: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame:
    """Rows surviving each stage, counted per holder.

    ``discovered`` is every corpus row, ``downloaded`` the rows whose fetch succeeded,
    ``registered`` the rows whose ``register_quality`` reached the spec gate, and
    ``gradable`` the rows with at least one gradable region. The stage masks and the
    holder label are read from `measured` (joined on ``photo_id``), so a photo that
    never reached registration is counted under holder ``missing`` rather than being
    silently attributed to a card case.
    """
    n = len(corpus)
    extra = measured.drop_duplicates("photo_id").set_index("photo_id")
    ids = pd.Series(corpus["photo_id"].tolist())

    def column(name: str) -> pd.Series | None:
        return ids.map(extra[name]).reset_index(drop=True) if name in extra.columns else None

    holder_values = column("holder")
    holder = (
        holder_values.fillna("missing")
        if holder_values is not None
        else pd.Series(["missing"] * n)
    )

    if "ingest_ok" in corpus.columns:
        downloaded = _flags(corpus["ingest_ok"], n)
    else:
        downloaded = _flags(column("ingest_ok"), n)

    quality = column("register_quality")
    registered = (
        quality.fillna(-np.inf) >= REGISTER_QUALITY_MIN
        if quality is not None
        else pd.Series([False] * n)
    )
    gradable = _flags(column("gradable"), n)

    masks = {
        "discovered": pd.Series([True] * n),
        "downloaded": downloaded,
        "registered": registered,
        "gradable": gradable,
    }

    rows: list[dict] = []
    for stage in STAGES:
        counts = holder[masks[stage].to_numpy()].value_counts()
        for name, count in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            rows.append({"stage": stage, "holder": name, "count": int(count)})
    return pd.DataFrame(rows, columns=["stage", "holder", "count"])


def reasons(measured: pd.DataFrame) -> pd.DataFrame:
    """Failure-reason counts for the ingest, register and gradable columns.

    A null reason means the stage passed, so those rows are counted as ``ok``. Call
    this with a frame whose rows all reached the stage in question: on the full corpus
    a duplicate row has no ``register_reason`` because it was never processed, and
    counting that as ``ok`` would overstate the pass rate.
    """
    rows: list[dict] = []
    for stage, column in REASON_COLUMNS:
        if column not in measured.columns:
            continue
        for reason, count in measured[column].value_counts(dropna=False).items():
            rows.append(
                {
                    "stage": stage,
                    "reason": "ok" if pd.isna(reason) else str(reason),
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows, columns=["stage", "reason", "count"])


def _table(headers: list[str], rows: list[list], totals: list | None = None) -> str:
    """A minimal HTML table; `totals` renders as a bold final row."""

    def cell(value: object) -> str:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return f"{int(value):,}"
        return html.escape(str(value))

    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell(value)}</td>" for value in row) + "</tr>"
        for row in rows
    )
    footer = ""
    if totals is not None:
        footer = (
            '<tr class="total">'
            + "".join(f"<td>{cell(value)}</td>" for value in totals)
            + "</tr>"
        )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}{footer}</tbody></table>"


def _bar_rows(values: pd.Series, bins: int = HIST_BINS) -> str:
    """20-bin histogram of `values` over [0, 1] as HTML bar rows."""
    present = pd.to_numeric(values, errors="coerce").dropna().to_numpy()
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts = (
        np.histogram(present, bins=edges)[0]
        if present.size
        else np.zeros(bins, dtype=int)
    )
    peak = max(int(counts.max()), 1)
    rows = []
    for i in range(bins):
        width = int(round(300 * int(counts[i]) / peak))
        rows.append(
            f'<div class="bar"><b>{edges[i]:.2f}&ndash;{edges[i + 1]:.2f}</b>'
            f'<span style="width:{width}px"></span><i>{int(counts[i])}</i></div>'
        )
    return "".join(rows)


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "n/a"


# ---------------------------------------------------------------------------
# Sample grid
# ---------------------------------------------------------------------------

def _single_mask(measured: pd.DataFrame) -> pd.Series:
    """Fetched, not flagged as a duplicate: the photos a stage may speak about."""
    ok = (
        _flags(measured["ingest_ok"], len(measured))
        if "ingest_ok" in measured.columns
        else pd.Series([True] * len(measured))
    )
    not_duplicate = (
        measured["duplicate_of"].isna()
        if "duplicate_of" in measured.columns
        else pd.Series([True] * len(measured))
    )
    return (ok & not_duplicate.reset_index(drop=True)).reset_index(drop=True)


def _slug(photo_id: str) -> str:
    """A filesystem-safe token for a photo id (it may contain ``:``)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(photo_id)).strip("_")


def _read_image(local_path: object) -> np.ndarray | None:
    """Decode a source photo, or `None` when it is absent or unreadable."""
    if not isinstance(local_path, str) or not Path(local_path).exists():
        return None
    data = np.fromfile(local_path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _with_quad(img: np.ndarray, quad_xy: object) -> np.ndarray:
    """A copy of `img` with the found quad drawn on it."""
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
    cv2.polylines(
        out, [np.round(points).astype(np.int32)], True, (0, 255, 0), thickness, cv2.LINE_AA
    )
    return out


def _thumbnail(img: np.ndarray, max_px: int = SAMPLE_MAX_PX) -> np.ndarray:
    """`img` scaled so its longest side is at most `max_px` (never upscaled)."""
    longest = max(img.shape[:2])
    if longest <= max_px:
        return img
    scale = max_px / float(longest)
    size = (max(1, int(round(img.shape[1] * scale))), max(1, int(round(img.shape[0] * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _details(record: dict) -> str:
    """The per-row detail lines of one sample card."""
    quality = record.get("register_quality")
    reason = record.get("register_reason")
    if pd.isna(quality):
        register = "register: not attempted"
    else:
        text = f"register: {float(quality):.3f}"
        register = text if pd.isna(reason) else f"{text} ({html.escape(str(reason))})"

    lr, tb = record.get("centering_lr"), record.get("centering_tb")
    if pd.isna(lr) or pd.isna(tb):
        centering_reason = record.get("centering_reason")
        why = "no value" if pd.isna(centering_reason) else str(centering_reason)
        centering = f"centering: {html.escape(why)}"
    else:
        centering = f"centering: lr {float(lr):.3f} / tb {float(tb):.3f}"

    regions = record.get("gradable_regions") or []
    if regions:
        gradable = f"gradable: {html.escape(', '.join(regions))}"
    else:
        why = record.get("gradable_reason")
        gradable = "gradable: none" if pd.isna(why) else f"gradable: none ({html.escape(str(why))})"

    return (
        f'<p class="id">{html.escape(str(record["photo_id"]))}</p>'
        f"<p>holder: <b>{html.escape(str(record.get('holder')))}</b></p>"
        f"<p>{register}</p><p>{centering}</p><p>{gradable}</p>"
    )


def _sample(
    measured: pd.DataFrame,
    registered: pd.DataFrame,
    tiles: pd.DataFrame,
    asset_dir: Path,
    sample: int,
    seed: int,
) -> tuple[str, int, int]:
    """``(html grid, rows written, candidates skipped)``.

    The pool is every fetched, non-duplicate photo whose source file is readable; the
    draw is ``random.Random(seed).sample`` over the sorted photo ids, so the same seed
    picks the same photos. Photos whose registration failed are kept in the pool and
    shown without a quad: the failures are part of what the audit is for.
    """
    pool = measured.loc[_single_mask(measured)]
    pool = pool.loc[pool["local_path"].notna()]
    ids = sorted(str(photo_id) for photo_id in pool["photo_id"].tolist())
    picked = random.Random(seed).sample(ids, min(sample, len(ids)))

    records = measured.drop_duplicates("photo_id").set_index("photo_id")
    quads = (
        registered.drop_duplicates("photo_id").set_index("photo_id")["quad_xy"]
        if "quad_xy" in registered.columns
        else pd.Series(dtype=object)
    )
    gradable_tiles: dict[str, list[str]] = {}
    if not tiles.empty and {"photo_id", "tile_name", "gradable"} <= set(tiles.columns):
        region_rows = tiles.loc[tiles["gradable"].fillna(False).astype(bool)]
        for photo_id, group in region_rows.groupby("photo_id", sort=False):
            gradable_tiles[str(photo_id)] = group["tile_name"].astype(str).tolist()

    cards: list[str] = []
    written = 0
    skipped = 0
    for position, photo_id in enumerate(picked):
        record = (
            {**records.loc[photo_id].to_dict(), "photo_id": photo_id}
            if photo_id in records.index
            else {"photo_id": photo_id}
        )
        img = _read_image(record.get("local_path"))
        if img is None:
            skipped += 1
            continue
        quad = quads.get(photo_id) if photo_id in quads.index else None
        thumb = _thumbnail(_with_quad(img, quad))
        name = f"{position:03d}_{_slug(photo_id)}.jpg"
        path = asset_dir / name
        ok, buffer = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            skipped += 1
            continue
        buffer.tofile(str(path))
        written += 1

        record["gradable_regions"] = gradable_tiles.get(photo_id, [])
        quality = record.get("register_quality")
        bad = " bad" if pd.isna(quality) or float(quality) < REGISTER_QUALITY_MIN else ""
        cards.append(
            f'<div class="card{bad}"><img src="qc_assets/{html.escape(name)}" alt="">'
            f"{_details(record)}</div>"
        )
    return f'<div class="grid">{"".join(cards)}</div>', written, skipped


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_qc(settings: Settings, sample: int = 100, seed: int = 0) -> Path:
    """Build ``dataset/qc.html`` and its thumbnails; return the HTML path.

    Reads ``corpus``, ``measured``, ``registered``, ``tiles`` and the dataset
    ``manifest`` from the paths `settings` names, so the page reports what the
    pipeline actually wrote. Every write goes through ``settings.guard_write``.
    """
    corpus = pd.read_parquet(settings.corpus_path).reset_index(drop=True)
    measured = pd.read_parquet(settings.measured_path).reset_index(drop=True)
    registered = pd.read_parquet(settings.registered_path).reset_index(drop=True)
    tiles = pd.read_parquet(settings.tiles_path).reset_index(drop=True)
    manifest = pd.read_parquet(settings.dataset_dir / "manifest.parquet").reset_index(drop=True)

    single = _single_mask(measured)
    n_rows = len(measured)
    n_single = int(single.sum())
    quality = measured["register_quality"] if "register_quality" in measured.columns else pd.Series(dtype=float)
    n_registered = int(
        (single & (quality.fillna(-np.inf).reset_index(drop=True) >= REGISTER_QUALITY_MIN)).sum()
    )
    measurable = (
        measured["centering_measurable"].fillna(False).astype(bool).reset_index(drop=True)
        if "centering_measurable" in measured.columns
        else pd.Series([False] * n_rows)
    )
    n_measurable = int((single & measurable).sum())
    n_gradable = int((single & _flags(measured.get("gradable"), n_rows)).sum())
    n_duplicates = int(measured["duplicate_of"].notna().sum()) if "duplicate_of" in measured.columns else 0
    n_originals = int(measured["duplicate_of"].dropna().nunique()) if "duplicate_of" in measured.columns else 0

    # 1. Funnel and reasons
    stages = funnel(corpus, measured)
    stage_rows = []
    for stage in STAGES:
        subset = stages.loc[stages["stage"] == stage]
        for record in subset.to_dict("records"):
            stage_rows.append([stage, record["holder"], record["count"]])
        stage_rows.append(["", "total", int(subset["count"].sum())])

    ingest_reasons = reasons(measured[["ingest_reason"]]) if "ingest_reason" in measured.columns else pd.DataFrame()
    stage_reasons = reasons(
        measured.loc[
            single,
            [column for _, column in REASON_COLUMNS if column != "ingest_reason" and column in measured.columns],
        ]
    )
    reason_rows = [
        [record["stage"], record["reason"], record["count"]]
        for record in [*ingest_reasons.to_dict("records"), *stage_reasons.to_dict("records")]
    ]

    denominators = _table(
        ["stage", "count", "share of fetched single photos"],
        [
            ["corpus rows", n_rows, ""],
            ["fetched photos", int(measured.get("ingest_ok", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()), ""],
            ["duplicates flagged", n_duplicates, ""],
            ["fetched single photos", n_single, "100.0%"],
            [f"registered (register_quality >= {REGISTER_QUALITY_MIN})", n_registered, _pct(n_registered, n_single)],
            ["measurable centering", n_measurable, _pct(n_measurable, n_single)],
            ["gradable", n_gradable, _pct(n_gradable, n_single)],
        ],
    )

    funnel_html = (
        '<h2 id="funnel">1 &middot; Funnel and failure reasons</h2>'
        '<p class="note">The denominator for every percentage in this report is the '
        f'<span class="num">{n_single:,}</span> fetched single photos (fetched, not a '
        "flagged duplicate). The funnel below counts every corpus row by the holder the "
        "registrar found; <code>missing</code> means the photo was never processed (a "
        "duplicate or an unfetched row), so it carries no holder.</p>"
        + denominators
        + "<h3>Rows surviving each stage, by holder</h3>"
        + _table(["stage", "holder", "count"], stage_rows)
        + '<p class="note">Reason counts: <code>ingest</code> over every corpus row, '
        "<code>register</code> and <code>gradable</code> over the fetched single photos "
        "(a duplicate has no register attempt, so counting its null reason as "
        f"<code>ok</code> would overstate the pass rate). <code>ok</code> = the stage "
        "passed.</p>"
        + _table(["stage", "reason", "count"], reason_rows)
    )

    # 2. Centering
    lr = measured.loc[single, "centering_lr"] if "centering_lr" in measured.columns else pd.Series(dtype=float)
    tb = measured.loc[single, "centering_tb"] if "centering_tb" in measured.columns else pd.Series(dtype=float)
    if "centering_reason" in measured.columns:
        reason_counts = measured.loc[
            single & ~measurable.reset_index(drop=True), "centering_reason"
        ].value_counts(dropna=False)
        centering_rows = [["measurable", "", n_measurable]]
        centering_rows += [
            ["not measurable", "not measured" if pd.isna(reason) else str(reason), int(count)]
            for reason, count in sorted(
                reason_counts.items(), key=lambda kv: (-kv[1], str(kv[0]))
            )
        ]
    else:
        centering_rows = [["measurable", "", n_measurable]]

    check = precision_check(n=50)
    mean_err = float(check["mean_abs_err"])
    p95_err = float(check["p95_abs_err"])
    passed = mean_err <= CENTERING_TARGET
    pill = (
        '<span class="pill">PASS</span>'
        if passed
        else '<span class="pill fail">FAIL</span>'
    )
    tail = (
        "the p95 tail clears it too"
        if p95_err <= CENTERING_TARGET
        else f"the p95 tail is over it at {p95_err:.2%}, reported rather than rounded away"
    )

    centering_html = (
        '<h2 id="centering">2 &middot; Centering distribution and the precision check</h2>'
        + f'<p class="note"><b>The finding:</b> only <span class="num">{n_measurable:,}</span> of '
        f'{n_single:,} fetched single photos ({_pct(n_measurable, n_single)}) have a measurable '
        "centering value. The centering stage is not broken &mdash; it refuses rather than "
        "guessing &mdash; but on this corpus the pristine frame positions do not line up with "
        "the seller photos, so centering cannot be trained on yet. All twenty histogram "
        "rows are shown for both axes, empty bins included, rather than skipped or "
        "rescaled.</p>"
        + _table(["centering", "reason", "count"], centering_rows, ["total", "", n_single])
        + '<div class="cols"><div><h3>centering_lr (20 bins)</h3>'
        + _bar_rows(lr)
        + "</div><div><h3>centering_tb (20 bins)</h3>"
        + _bar_rows(tb)
        + "</div></div>"
        + '<p class="note">Each row is one bin of [0, 1] over the fetched single photos; '
        f"a missing value is not in any bin, so the bars sum to the {n_measurable} measurable "
        "photo(s), not to the corpus. Bar length is proportional to the largest bin.</p>"
        + "<h3>Synthetic precision check</h3>"
        + _table(
            ["check", "value", "target", "result"],
            [
                ["mean absolute centering error", f"{mean_err:.2%}", "± 0.50 %", "PASS" if passed else "FAIL"],
                ["p95 absolute centering error", f"{p95_err:.2%}", "± 0.50 %", "PASS" if p95_err <= CENTERING_TARGET else "over"],
                ["scenes rendered", str(int(check["n"])), "", ""],
            ],
        )
        + f'<p class="note">Meaning of the result: {pill} the measurement code is accurate on '
        "synthetic scenes whose centering is known exactly (borders 1.5&ndash;4.5 mm, angles "
        "&plusmn; 12&deg;, warped through the same register/measure path the pipeline uses). "
        f"The mean error is {mean_err:.2%} against the &plusmn; 0.50 % target; {tail}. "
        "The precision check covers the method; the missing values in the "
        "histograms above are a scene problem, not an arithmetic one. Note the check renders "
        "a pristine ref from the same rendering, so it is optimistic about the "
        "pristine-to-photo mismatch that costs the real corpus its centering.</p>"
    )

    # 3. Duplicates
    duplicate_html = (
        '<h2 id="duplicates">3 &middot; Duplicate rate</h2>'
        + f'<p class="note"><span class="num">{n_duplicates:,}</span> of {n_rows:,} corpus rows '
        f'carry a <code>duplicate_of</code> ({_pct(n_duplicates, n_rows)}), pointing at '
        f'<span class="num">{n_originals:,}</span> distinct originals. Duplicates are flagged, '
        "never dropped: they are excluded from processing, from the audit sample and from the "
        "manifest, but they stay in <code>corpus.parquet</code> so the rate is auditable.</p>"
        + _table(
            ["measure", "value"],
            [
                ["corpus rows", n_rows],
                ["duplicate rows", n_duplicates],
                ["duplicate rate", _pct(n_duplicates, n_rows)],
                ["distinct originals", n_originals],
                ["fetched single photos", n_single],
            ],
        )
    )

    # 4. Sample grid
    asset_dir = settings.guard_write(settings.dataset_dir / "qc_assets")
    asset_dir.mkdir(parents=True, exist_ok=True)
    grid, written, skipped = _sample(measured, registered, tiles, asset_dir, sample, seed)
    sample_html = (
        '<h2 id="sample">4 &middot; Sample grid (human audit)</h2>'
        + f'<p class="note">A random draw of <span class="num">{written}</span> photos from the '
        f'{n_single:,} fetched single photos (seed {seed}). The green outline is the quad the '
        "registrar found, drawn on a copy of the thumbnail; captions carry the photo id, the "
        "holder, the register quality (with the refusal reason when registration failed), the "
        "centering value or the reason it is missing, and the gradable regions. Cards with a "
        "red edge failed or only partly passed registration. Thumbnails are at most "
        f"{SAMPLE_MAX_PX} px on the long side; the source files are untouched."
        + (f" {skipped} sampled photo(s) could not be decoded and are not shown." if skipped else "")
        + "</p>"
        + grid
    )

    # 5. Leaks
    leaks = find_leaks(manifest)
    n_groups = int(physical_groups(measured, settings.phash_max_hamming).nunique())
    if leaks.empty:
        leak_body = (
            '<p><span class="pill">PASS</span> no group, sha256 or phash cluster '
            "appears in more than one fold.</p>"
        )
    else:
        leak_body = (
            '<p><span class="pill fail">FAIL</span> the split leaks through '
            f"{len(leaks)} key(s):</p>"
            + _table(
                ["kind", "key", "folds"],
                [
                    [record["kind"], record["key"], ", ".join(str(f) for f in record["folds"])]
                    for record in leaks.to_dict("records")
                ],
            )
        )
    leaked = sorted(set(leaks["kind"].tolist())) if not leaks.empty else []
    leaks_html = (
        '<h2 id="leaks">5 &middot; Split leak check</h2>'
        + '<p class="note">A physical card must sit in exactly one fold. '
        f'{len(manifest):,} manifest rows, {manifest["photo_id"].nunique():,} photos, '
        f'{n_groups:,} physical groups (over the whole corpus) and '
        f'{manifest["fold"].nunique():,} folds were checked for a shared <code>group</code>, '
        "<code>sha256</code> or <code>phash_cluster</code> across folds. A group whose "
        "photos never registered contributes no manifest row, which is why "
        f'{manifest["group"].nunique():,} groups appear in the manifest itself.</p>'
        + leak_body
        + (f'<p class="note">Leaking kinds: {html.escape(", ".join(leaked))}.</p>' if leaked else "")
    )

    html_doc = (
        "<!doctype html><meta charset=utf-8><title>cardlab slice-1 QC</title>"
        f"<style>{_CSS}</style>"
        "<h1>cardlab slice-1 &mdash; corpus QC</h1>"
        '<p class="note">Every number on this page is recomputed from '
        "<code>data/cardlab</code> when <code>cardlab qc</code> runs; sections link by "
        "<code>#funnel</code>, <code>#centering</code>, <code>#duplicates</code>, "
        "<code>#sample</code> and <code>#leaks</code>.</p>"
        + funnel_html
        + centering_html
        + duplicate_html
        + sample_html
        + leaks_html
    )

    path = settings.guard_write(settings.dataset_dir / "qc.html")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html_doc)
    return path
