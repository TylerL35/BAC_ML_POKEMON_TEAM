"""Concurrent image download with validation and duplicate-photo detection."""

import asyncio
import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image

from cardprep.soldcomps import Listing

log = logging.getLogger(__name__)


@dataclass
class DownloadResult:
    item_id: str
    image_url: str | None
    raw_path: Path | None
    sha256: str | None
    duplicate_of: str | None = None
    error: str | None = None


async def _fetch_one(
    client: httpx.AsyncClient, sem: asyncio.Semaphore, listing: Listing, out_dir: Path
) -> DownloadResult:
    urls = [u for u in (listing.fullResThumbnailUrl, listing.thumbnailUrl) if u]
    if not urls:
        return DownloadResult(listing.itemId, None, None, None, error="no image url")

    path = out_dir / f"{listing.itemId}.jpg"
    if path.exists():
        content = path.read_bytes()
        return DownloadResult(listing.itemId, urls[0], path, hashlib.sha256(content).hexdigest())

    last_error = None
    async with sem:
        for url in urls:
            try:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.content
                with Image.open(io.BytesIO(content)) as img:
                    img.verify()
            except Exception as e:  # bad status, network, or not an image: try fallback url
                last_error = f"{type(e).__name__}: {e}"
                continue
            path.write_bytes(content)
            return DownloadResult(listing.itemId, url, path, hashlib.sha256(content).hexdigest())
    return DownloadResult(listing.itemId, urls[-1], None, None, error=last_error)


async def _download_all(listings: list[Listing], out_dir: Path, concurrency: int) -> list[DownloadResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        results = await asyncio.gather(*(_fetch_one(client, sem, l, out_dir) for l in listings))

    seen: dict[str, str] = {}
    for r in results:
        if r.sha256 is None:
            continue
        if r.sha256 in seen:
            r.duplicate_of = seen[r.sha256]
        else:
            seen[r.sha256] = r.item_id
    return results


def download_images(listings: list[Listing], out_dir: Path, concurrency: int = 8) -> list[DownloadResult]:
    return asyncio.run(_download_all(listings, out_dir, concurrency))
