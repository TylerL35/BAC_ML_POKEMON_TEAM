"""Stage 0: turn every URL B holds into bytes on disk, plus a resumable fetch log.

`fetch.py` is one of only two modules (with `collect.py`) allowed to open network
connections. Every URL gets a row in `fetch_log.parquet` whatever happens to it -- a
dead listing, an HTML error page, a zero-byte body -- so later stages can join the log
onto every candidate row instead of silently losing photos.

Re-running is cheap: a URL already `ok` in the log with its file still on disk is never
requested again. Only `ok` counts as done, so a failure is retried on the next run.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import httpx
import numpy as np
import pandas as pd

from cardlab import phash
from cardlab.config import Settings
from cardlab.sources import read_b

FETCH_LOG_COLUMNS = [
    "url",
    "status",
    "bytes",
    "sha256",
    "phash",
    "ext",
    "local_path",
    "src_w",
    "src_h",
    "fetched_at",
]

PRISTINE_COLUMNS = ["card_id", "local_path", "status"]

# tcgdex rejects requests without a conventional User-Agent.
HEADERS = {"User-Agent": "cardlab/0.1 (condition corpus factory; python-httpx)"}

# Controller ruling 3: stop fetching when the data volume drops below this much free space.
# Kept as the default floor; the live value comes from ``free_space_min_gib``.
FREE_SPACE_MIN_BYTES = 5 * 1024**3

# Checkpoint the log every this many URLs, so a killed run keeps what it downloaded.
FETCH_CHUNK_SIZE = 500


def fetch_min_free_bytes(settings: Settings) -> int:
    """The disk floor in bytes, from ``settings.free_space_min_gib``."""
    return int(float(settings.free_space_min_gib) * 1024**3)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _image_ext(content: bytes) -> str | None:
    """`jpg`, `png` or `webp` from the magic bytes, else `None`."""
    if content.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "webp"
    return None


def _blank_row(url: str) -> dict:
    return {column: None for column in FETCH_LOG_COLUMNS} | {"url": url}


def _read_log(settings: Settings) -> pd.DataFrame:
    path = settings.fetch_log_path
    if not path.exists():
        return pd.DataFrame({column: pd.Series(dtype=object) for column in FETCH_LOG_COLUMNS})
    log = pd.read_parquet(path)
    return log[FETCH_LOG_COLUMNS]


def _write_log(log: pd.DataFrame, settings: Settings) -> None:
    """Write the log atomically: a kill mid-write keeps the previous log readable."""
    path = settings.guard_write(settings.fetch_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        log.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _already_ok(log: pd.DataFrame) -> set[str]:
    """URLs that need no request: logged `ok` and the file is still there."""
    if log.empty:
        return set()
    ok = log[log["status"] == "ok"]
    return {
        url
        for url, local_path in zip(ok["url"], ok["local_path"])
        if isinstance(local_path, str) and Path(local_path).exists()
    }


def _free_bytes(path: Path) -> int:
    """Free bytes on the volume holding `path`; 0 when it cannot be measured (stop)."""
    try:
        return shutil.disk_usage(str(path)).free
    except OSError:
        return 0


class _DiskGuard:
    """Latched stop once free space on the data volume drops below `minimum`."""

    def __init__(self, anchor: Path, minimum: int):
        self.anchor = Path(anchor)
        self.minimum = int(minimum)
        self._full = False

    def block(self) -> bool:
        """True once free space is below the minimum; the stop latches on."""
        if self._full:
            return True
        if _free_bytes(self.anchor) < self.minimum:
            self._full = True
        return self._full


async def _get(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    disk_guard: "_DiskGuard | None" = None,
) -> tuple[str, bytes, np.ndarray | None]:
    """One request: `(status, content, decoded image or None)`."""
    try:
        async with sem:
            if disk_guard is not None and disk_guard.block():
                return "error", b"", None
            response = await client.get(url)
    except Exception:  # timeout, DNS, TLS, a truncated body: the row still needs a status
        return "error", b"", None
    if response.status_code >= 400:
        return f"http_{response.status_code}", response.content, None
    content = response.content
    if not content:
        return "zero_bytes", content, None
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return "not_image", content, None
    return "ok", content, image


async def _fetch_photo(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    settings: Settings,
    disk_guard: "_DiskGuard | None" = None,
) -> dict:
    row = _blank_row(url)
    status, content, image = await _get(client, sem, url, disk_guard)
    row["status"] = status
    row["bytes"] = len(content)
    row["fetched_at"] = _now()
    if status != "ok" or image is None:
        return row

    ext = _image_ext(content)
    if ext is None:  # decodable but not a format the rest of the pipeline reads
        row["status"] = "not_image"
        return row

    sha = hashlib.sha256(content).hexdigest()
    path = settings.guard_write(settings.photos_dir / f"{sha}.{ext}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    row.update(
        sha256=sha,
        phash=phash.to_hex(phash.phash64(image)),
        ext=ext,
        local_path=str(path),
        src_w=int(image.shape[1]),
        src_h=int(image.shape[0]),
    )
    return row


async def _fetch_all(
    urls: list[str], settings: Settings, disk_guard: "_DiskGuard | None" = None
) -> list[dict]:
    sem = asyncio.Semaphore(settings.download_concurrency)
    if disk_guard is None:
        disk_guard = _DiskGuard(settings.photos_dir, fetch_min_free_bytes(settings))
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers=HEADERS) as client:
        return await asyncio.gather(
            *(_fetch_photo(client, sem, url, settings, disk_guard) for url in urls)
        )


def fetch_urls(urls: Iterable[str], settings: Settings) -> pd.DataFrame:
    """Download each URL not already `ok`, then return the whole fetch log.

    `status` is `"ok"`, `"http_<code>"`, `"not_image"`, `"zero_bytes"` or `"error"`.

    URLs are fetched in chunks of `FETCH_CHUNK_SIZE` and the log is written after each
    chunk, so a run killed part-way keeps the rows (and photos) of every finished chunk.
    """
    wanted = list(dict.fromkeys(url for url in urls if isinstance(url, str) and url))
    log = _read_log(settings)
    done = _already_ok(log)
    todo = [url for url in wanted if url not in done]
    if todo:
        settings.guard_write(settings.photos_dir).mkdir(parents=True, exist_ok=True)
        disk_guard = _DiskGuard(settings.photos_dir, fetch_min_free_bytes(settings))
        for start in range(0, len(todo), FETCH_CHUNK_SIZE):
            chunk = todo[start : start + FETCH_CHUNK_SIZE]
            rows = pd.DataFrame(
                asyncio.run(_fetch_all(chunk, settings, disk_guard)),
                columns=FETCH_LOG_COLUMNS,
            )
            log = pd.concat([log, rows], ignore_index=True)
            log = log.drop_duplicates(subset="url", keep="last").reset_index(drop=True)
            _write_log(log, settings)
    return log


def _browse_rows(settings: Settings) -> pd.DataFrame:
    """Collected Browse rows, or an empty frame when the directory or module is absent."""
    if not settings.raw_ebay_dir.exists():
        return pd.DataFrame()
    try:
        from cardlab.collect import read_ebay_raw
    except ImportError:
        return pd.DataFrame()
    return read_ebay_raw(settings.raw_ebay_dir)


def _item_sort_key(item_id: object) -> tuple[int, int | str]:
    """Sort key: numeric item ids ascending (lowest first), non-numeric last by text."""
    text = str(item_id)
    try:
        return (0, int(text))
    except (TypeError, ValueError):
        return (1, text)


def _limit_browse(
    browse: pd.DataFrame,
    limit_per_card: int | None,
    keep: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """At most `limit_per_card` distinct Browse `item_id`s per `card_id`, lowest id first.

    Every URL (position) of a kept listing is retained. The `(card_id, item_id)` pairs in
    `keep` are always retained and do not count against the cap.
    """
    if browse.empty:
        return browse
    if limit_per_card is None or limit_per_card <= 0:
        return browse
    keep_pairs = {(str(card_id), str(item_id)) for card_id, item_id in (keep or set())}
    card_ids = browse["card_id"].tolist()
    item_ids = browse["item_id"].tolist()
    pinned = [
        (str(card_id), str(item_id)) in keep_pairs
        for card_id, item_id in zip(card_ids, item_ids)
    ]
    kept: set[tuple[object, object]] = {
        (card_id, item_id)
        for card_id, item_id, is_pinned in zip(card_ids, item_ids, pinned)
        if is_pinned
    }
    rest = browse[[not is_pinned for is_pinned in pinned]]
    for card_id, group in rest.groupby("card_id", sort=False):
        ids = sorted(
            (value for value in group["item_id"].dropna().unique() if value is not None),
            key=_item_sort_key,
        )[:limit_per_card]
        kept.update((card_id, item_id) for item_id in ids)
    mask = [
        (card_id, item_id) in kept
        for card_id, item_id in zip(card_ids, item_ids)
    ]
    return browse[mask].reset_index(drop=True)


def graded_item_ids(
    browse: pd.DataFrame, grades: tuple[float, ...]
) -> set[tuple[str, str]]:
    """`(card_id, item_id)` pairs whose title carries a PSA grade in `grades`.

    The listing must name the right card number: `match_confidence != "mismatch"`.
    """
    if browse.empty:
        return set()
    grade_raw = pd.to_numeric(browse["grade_raw"], errors="coerce")
    mask = (
        (browse["grader"] == "PSA")
        & (browse["match_confidence"] != "mismatch")
        & grade_raw.isin(list(grades))
    )
    return {
        (str(card_id), str(item_id))
        for card_id, item_id in zip(browse.loc[mask, "card_id"], browse.loc[mask, "item_id"])
    }


def candidate_urls(
    settings: Settings, limit_per_card: int | None = None, graded_first: bool = True
) -> list[str]:
    """Every candidate URL in fetch order: B's silver URLs first, then collected Browse URLs.

    Browse URLs are de-duplicated after B's. `limit_per_card` bounds how many distinct
    Browse `item_id`s per `card_id` contribute (lowest id first, every URL of a kept
    listing); B's rows are never limited. `None` means no limit. With `graded_first`,
    listings carrying a PSA grade in `settings.graded_grades` are always kept and do not
    count against the cap.
    """
    urls: list[str] = [
        value
        for value in read_b(settings.silver_dir)["url"].tolist()
        if isinstance(value, str) and value
    ]
    browse = _browse_rows(settings)
    if not browse.empty:
        keep = graded_item_ids(browse, settings.graded_grades) if graded_first else None
        browse = _limit_browse(browse, limit_per_card, keep=keep)
        urls.extend(
            value for value in browse["url"].tolist() if isinstance(value, str) and value
        )
    return list(dict.fromkeys(urls))


def _pristine_target(card: pd.Series, settings: Settings) -> Path:
    return settings.guard_write(settings.pristine_dir / str(card["set_id"]) / f"{card['local_id']}.webp")


async def _fetch_pristine_one(
    client: httpx.AsyncClient, sem: asyncio.Semaphore, url: str, card_id: object, target: Path
) -> dict:
    status, content, _ = await _get(client, sem, url)
    if status == "ok":
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return {"card_id": card_id, "local_path": str(target) if status == "ok" else None, "status": status}


async def _fetch_pristine_all(pending: list[tuple[str, object, Path]], settings: Settings) -> list[dict]:
    sem = asyncio.Semaphore(settings.download_concurrency)
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers=HEADERS) as client:
        return await asyncio.gather(
            *(_fetch_pristine_one(client, sem, url, card_id, target) for url, card_id, target in pending)
        )


def fetch_pristine(cards: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Download each card's `image_url_hi` to `pristine/<set_id>/<local_id>.webp`.

    Returns `card_id, local_path, status`; an asset already on disk is `ok` and is not
    requested again. Cards without a URL are kept with status `"error"`.
    """
    rows: list[dict] = []
    pending: list[tuple[str, object, Path]] = []
    for _, card in cards.iterrows():
        url = card.get("image_url_hi")
        target = _pristine_target(card, settings)
        if isinstance(url, str) and url:
            if target.exists():
                rows.append({"card_id": card["card_id"], "local_path": str(target), "status": "ok"})
                continue
            pending.append((url, card["card_id"], target))
        else:
            rows.append({"card_id": card["card_id"], "local_path": None, "status": "error"})
    if pending:
        rows.extend(asyncio.run(_fetch_pristine_all(pending, settings)))
    return pd.DataFrame(rows, columns=PRISTINE_COLUMNS)
