"""Stage 1: join B's candidates to the fetch log and write `corpus.parquet`.

Every candidate becomes exactly one corpus row, whatever happened to its photo, so later
stages can flag rather than drop. The fetch log supplies the bytes on disk, the content hash
and the source measures; `duplicate_of` turns repeated photos into one physical-card view;
`holder_seed`, `grade_bucket` and `label_source_rank` are the label columns the later stages
read. `psa_grade` and `psa_verified` stay empty here: only the PSA cert API may set them.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from cardlab.config import Settings
from cardlab.fetch import FETCH_LOG_COLUMNS
from cardlab.labels import grade_bucket, label_rank
from cardlab.sources import CANDIDATE_COLUMNS, read_b

# Fetch-log columns copied onto every corpus row.
FETCH_FIELDS = ["local_path", "sha256", "phash", "bytes", "src_w", "src_h"]

CORPUS_COLUMNS = [
    "photo_id",
    *CANDIDATE_COLUMNS,
    "local_path",
    "sha256",
    "phash",
    "duplicate_of",
    "bytes",
    "src_w",
    "src_h",
    "holder_seed",
    "is_slab",
    "grade_bucket",
    "psa_grade",
    "psa_verified",
    "label_source_rank",
    "ingest_ok",
    "ingest_reason",
]

TOP_LOADER = re.compile(r"top\s*loader", re.IGNORECASE)
SLEEVE = re.compile(r"sleeve", re.IGNORECASE)


def seed_holder(title: str | None, grader: str | None) -> str:
    """How the card looks to be held: `slab`, `toploader`, `sleeve` or `unknown`.

    A grader on the row is the strongest signal (it is in a slab); otherwise the title's
    wording decides. This is the seed for the holder region, not a measurement.
    """
    if grader is not None and str(grader).strip():
        return "slab"
    text = "" if title is None else str(title)
    if TOP_LOADER.search(text):
        return "toploader"
    if SLEEVE.search(text):
        return "sleeve"
    return "unknown"


def _none(value: object) -> object:
    """Missing values as `None`, so the label helpers see a null rather than a NaN."""
    return None if value is None or pd.isna(value) else value


def _position_text(position: object) -> str:
    """`position` as the integer text the photo id uses: `0`, `1`, ..."""
    value = _none(position)
    if value is None:
        return "0"
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _photo_id(source: object, item_id: object, position: object) -> str:
    return f"{source}:{item_id}:{_position_text(position)}"


def _object_column(values: list[object]) -> pd.Series:
    """An object column that keeps `None` as `None`; a plain list assignment would infer `str`."""
    return pd.Series(values, dtype=object)


def _empty_fetch_log() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=object) for column in FETCH_LOG_COLUMNS})


def _fetched_rows(urls: list[str | None], fetch_log: pd.DataFrame) -> pd.DataFrame:
    """The fetch log aligned to `urls`, one row per candidate, `None` where a URL is missing."""
    if fetch_log is None or fetch_log.empty:
        return pd.DataFrame(
            {column: pd.Series([None] * len(urls), dtype=object) for column in FETCH_LOG_COLUMNS}
        )
    log = fetch_log[FETCH_LOG_COLUMNS].drop_duplicates(subset="url", keep="last").set_index("url")
    url_series = pd.Series(urls, dtype=object)
    aligned = {column: url_series.map(log[column]) for column in FETCH_LOG_COLUMNS if column != "url"}
    aligned["url"] = url_series
    return pd.DataFrame(aligned, columns=FETCH_LOG_COLUMNS)


def _ingest_reasons(urls: list[str | None], statuses: pd.Series) -> list[str | None]:
    """`None` when the photo is usable, else why not: `no_url`, `not_fetched` or the status."""
    reasons: list[str | None] = []
    for url, status in zip(urls, statuses):
        status = _none(status)
        if url is None:
            reasons.append("no_url")
        elif status is None:
            reasons.append("not_fetched")
        elif status != "ok":
            reasons.append(str(status))
        else:
            reasons.append(None)
    return reasons


def _duplicate_of(
    photo_ids: list[str],
    sha256s: list[object],
    sources: list[object],
    item_ids: list[object],
) -> list[str | None]:
    """Point repeats at the first photo of the same bytes in (`source`, `item_id`) order."""
    order = sorted(
        range(len(photo_ids)),
        key=lambda i: (str(sources[i]), str(item_ids[i]), i),
    )
    first: dict[str, str] = {}
    for i in order:
        sha = sha256s[i]
        if isinstance(sha, str) and sha:
            first.setdefault(sha, photo_ids[i])
    out: list[str | None] = []
    for photo_id, sha in zip(photo_ids, sha256s):
        owner = first.get(sha) if isinstance(sha, str) and sha else None
        out.append(owner if owner is not None and owner != photo_id else None)
    return out


def build_corpus(candidates: pd.DataFrame, fetch_log: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate: every candidate field plus the fetch log and the label columns.

    Row order follows `candidates`. A row is `ingest_ok` when its URL is non-null and fetched
    with status `ok`; a duplicate photo is still `ingest_ok`, it just names its first copy.
    """
    candidates = candidates.reset_index(drop=True)
    urls = [url if isinstance(url, str) and url else None for url in candidates["url"]]
    fetched = _fetched_rows(urls, fetch_log)

    sources = candidates["source"].tolist()
    item_ids = candidates["item_id"].tolist()
    photo_ids = [
        _photo_id(source, item_id, position)
        for source, item_id, position in zip(sources, item_ids, candidates["position"])
    ]
    reasons = _ingest_reasons(urls, fetched["status"])

    corpus = candidates.copy()
    corpus.insert(0, "photo_id", photo_ids)
    for field in FETCH_FIELDS:
        corpus[field] = _object_column([_none(value) for value in fetched[field]])
    corpus["duplicate_of"] = _object_column(
        _duplicate_of(photo_ids, corpus["sha256"].tolist(), sources, item_ids)
    )
    corpus["holder_seed"] = [
        seed_holder(_none(title), _none(grader))
        for title, grader in zip(candidates["title"], candidates["grader"])
    ]
    corpus["is_slab"] = [seed == "slab" for seed in corpus["holder_seed"]]
    corpus["grade_bucket"] = [
        grade_bucket(_none(grader), _none(grade))
        for grader, grade in zip(candidates["grader"], candidates["grade_raw"])
    ]
    corpus["psa_grade"] = _object_column([None] * len(corpus))
    corpus["psa_verified"] = False
    corpus["label_source_rank"] = [
        label_rank(source) for source in candidates["grade_source"].map(_none)
    ]
    corpus["ingest_ok"] = [reason is None for reason in reasons]
    corpus["ingest_reason"] = _object_column(reasons)
    return corpus[CORPUS_COLUMNS]


def _read_fetch_log(settings: Settings) -> pd.DataFrame:
    path = settings.fetch_log_path
    if not path.exists():
        return _empty_fetch_log()
    return pd.read_parquet(path)[FETCH_LOG_COLUMNS]


def relocate_local_paths(fetch_log: pd.DataFrame, photos_dir: Path) -> tuple[pd.DataFrame, int]:
    """Point each recorded ``local_path`` at this machine's photos dir when the recorded path is absent.

    The fetch log records the absolute path on the machine that downloaded the photo. A pod that
    receives a copy of the data root has the same files under its own ``photos_dir``, so a row whose
    recorded path does not exist here is re-pointed at ``photos_dir / <basename>`` **when that file
    exists**. Nothing else changes: a path that already exists, a path whose basename is nowhere, and a
    null path all stay exactly as recorded.
    """
    if "local_path" not in fetch_log.columns or fetch_log.empty:
        return fetch_log.copy(), 0
    photos_dir = Path(photos_dir)
    out: list[object] = []
    relocated = 0
    for value in fetch_log["local_path"]:
        if isinstance(value, str) and value and not Path(value).exists():
            candidate = photos_dir / Path(value).name
            if candidate.exists():
                out.append(str(candidate))
                relocated += 1
                continue
        out.append(value)
    if relocated == 0:
        return fetch_log.copy(), 0
    fixed = fetch_log.copy()
    fixed["local_path"] = pd.Series(out, index=fetch_log.index, dtype=object)
    return fixed, relocated


def _extra_candidates(settings: Settings) -> pd.DataFrame:
    """Browse rows from `collect`, once Task 14 exists; nothing otherwise.

    The import stays inside the function so this stage works before `collect.py` is written.
    """
    if not settings.raw_ebay_dir.exists():
        return pd.DataFrame({column: pd.Series(dtype=object) for column in CANDIDATE_COLUMNS})
    try:
        from cardlab.collect import read_ebay_raw
    except ImportError:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in CANDIDATE_COLUMNS})
    rows = read_ebay_raw(settings.raw_ebay_dir)
    if rows is None or rows.empty:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in CANDIDATE_COLUMNS})
    return rows[CANDIDATE_COLUMNS]


def _rematch(corpus: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Re-label ``mismatch`` rows whose title actually names a collected card.

    Rows are never dropped: a row that cannot be re-matched keeps ``mismatch`` and no label.
    """
    if "match_confidence" not in corpus.columns or "title" not in corpus.columns:
        return corpus
    from cardlab.sources import rematch_card
    from cardlab.tcgdex import read_scope_cards

    mask = corpus["match_confidence"] == "mismatch"
    if not bool(mask.any()):
        return corpus
    try:
        scope = read_scope_cards(settings)
    except Exception:  # noqa: BLE001 - no card list yet: nothing can be re-matched
        return corpus
    if scope is None or scope.empty:
        return corpus
    corpus = corpus.copy()
    for index in corpus.index[mask]:
        card_id = rematch_card(corpus.at[index, "title"], scope)
        if card_id is None:
            continue
        row = scope.loc[scope["card_id"].astype(str) == card_id].iloc[0]
        corpus.at[index, "card_id"] = card_id
        corpus.at[index, "card_set_id"] = row.get("set_id")
        corpus.at[index, "card_local_id"] = row.get("local_id")
        corpus.at[index, "match_confidence"] = "rematched"
    return corpus


def run(settings: Settings) -> Path:
    """Join B's candidates (plus any Browse rows) to the fetch log; write `corpus.parquet`."""
    candidates = pd.concat(
        [read_b(settings.silver_dir), _extra_candidates(settings)], ignore_index=True
    )
    fetch_log, relocated = relocate_local_paths(_read_fetch_log(settings), settings.photos_dir)
    print(f"relocated local paths: {relocated} (recorded under another data root)")
    corpus = _rematch(build_corpus(candidates, fetch_log), settings)
    path = settings.guard_write(settings.corpus_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(path, index=False)
    return path
