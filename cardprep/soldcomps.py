"""Client for the SoldComps eBay sold-listings API (GET /v1/scrape)."""

import hashlib
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

log = logging.getLogger(__name__)


class QuotaExceeded(RuntimeError):
    pass


class Listing(BaseModel):
    model_config = ConfigDict(extra="allow")  # keep every API field for later stages

    itemId: str
    title: str | None = None
    url: str | None = None
    thumbnailUrl: str | None = None
    fullResThumbnailUrl: str | None = None
    soldPrice: float | None = None
    soldCurrency: str | None = None
    shippingPrice: float | None = None
    totalPrice: float | None = None
    endedAt: str | None = None
    condition: str | None = None

    @property
    def image_url(self) -> str | None:
        return self.fullResThumbnailUrl or self.thumbnailUrl


class SoldCompsClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.sold-comps.com",
        cache_dir: Path | None = None,
        requests_per_minute: int = 60,
        max_retries: int = 5,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
    ):
        if not api_key:
            raise ValueError("SOLDCOMPS_API_KEY is not set")
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
            transport=transport,
        )
        self.cache_dir = cache_dir
        self.min_interval = 60.0 / requests_per_minute
        self.max_retries = max_retries
        self._sleep = sleep
        self._last_request = 0.0

    def close(self) -> None:
        self._http.close()

    def _cache_path(self, params: dict) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            self._sleep(wait)
        self._last_request = time.monotonic()

    def _get(self, params: dict) -> dict:
        cache = self._cache_path(params)
        if cache and cache.exists():
            return json.loads(cache.read_text())

        for attempt in range(self.max_retries + 1):
            self._throttle()
            resp = self._http.get("/v1/scrape", params=params)
            if resp.status_code == 200:
                data = resp.json()
                if cache:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps(data))
                return data

            code = _error_code(resp)
            if resp.status_code == 429 and code == "quota_exceeded":
                raise QuotaExceeded(resp.text)
            if resp.status_code in (429, 500, 503) and attempt < self.max_retries:
                delay = _retry_after(resp) or min(2**attempt, 60)
                log.warning("SoldComps %s %s, retrying in %.1fs", resp.status_code, code, delay)
                self._sleep(delay)
                continue
            resp.raise_for_status()
        raise RuntimeError("unreachable")

    def search(
        self,
        keyword: str,
        sold_after: str | None = None,
        sold_before: str | None = None,
        category_id: str | None = None,
        max_pages: int = 1,
        count: int = 240,
    ) -> Iterator[Listing]:
        params: dict = {"keyword": keyword, "count": count, "sold": "true"}
        if sold_after:
            params["soldAfter"] = sold_after
        if sold_before:
            params["soldBefore"] = sold_before
        if category_id:
            params["categoryId"] = category_id

        for page in range(1, max_pages + 1):
            data = self._get({**params, "page": page})
            for item in data.get("items", []):
                yield Listing.model_validate(item)
            if not data.get("hasNextPage") or data.get("code") == "past_last_page":
                break


def _error_code(resp: httpx.Response) -> str | None:
    try:
        return resp.json().get("code")
    except ValueError:
        return None


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None
