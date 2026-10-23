"""The adapter contract.

An adapter is one file that declares its config form, auth, limits, capabilities
and field mapping, then yields records. The GUI builds its forms from these
declarations, so adding a source never touches GUI or pipeline code.

See masterplan.md §7.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator

from .. import config
from ..ops import Budget, new_id, now


@dataclass
class Field:
    """One config input. The GUI renders these automatically."""

    name: str
    type: str = "str"  # str | int | float | bool | list
    default: Any = None
    required: bool = True
    help: str = ""
    choices: list[str] | None = None


@dataclass
class Record:
    entity: str  # cards | listings | images | sales | ...
    data: dict[str, Any]


class Adapter:
    """Base class. Subclasses set the declarations and implement fetch()."""

    name: str = "base"
    capabilities: set[str] = set()  # search | item_details | images | sold_prices | catalog
    auth_keys: tuple[str, ...] = ()
    config_schema: tuple[Field, ...] = ()
    field_map: dict[str, str] = {}

    def __init__(self, store, job=None):
        self.store = store
        self.job = job
        self.budget = Budget(store, self.name, self.limits)

    # ---- declarations subclass must provide ----
    @property
    def limits(self):
        from ..ops import Limit

        return Limit()

    # ---- lifecycle ----
    def preflight(self) -> tuple[bool, str]:
        missing = [k for k in self.auth_keys if not config.secret(k)]
        if missing:
            return False, f"missing credentials: {', '.join(missing)}"
        return True, ("credentials present: " + ", ".join(self.auth_keys)) if self.auth_keys else "no credentials required"

    def estimate(self, cfg: dict[str, Any]) -> int:
        """Rough call count for a dry run. Adapters override when they can do better."""
        cards = cfg.get("card_ids") or []
        return max(1, len(cards))

    def fetch(self, cfg: dict[str, Any]) -> Iterator[Record]:
        raise NotImplementedError

    # ---- helpers ----
    def http_json(
        self,
        url: str,
        *,
        endpoint: str | None = None,
        headers: dict[str, str] | None = None,
        retries: int = 3,
        backoff: float = 1.5,
        charge: bool = True,
    ) -> Any:
        """GET a JSON document, charging the budget ledger for the call.

        `charge=False` is for endpoints the provider does not meter (sold-comps
        `/usage`), so the ledger stays comparable to the provider's own counter.
        """
        endpoint = endpoint or urllib.parse.urlparse(url).path
        last: Exception | None = None
        for attempt in range(retries):
            if not self.budget.can_afford():
                raise RuntimeError(f"{self.name}: budget exhausted ({self.budget})")
            req = urllib.request.Request(url, headers={"User-Agent": "ml-scraper/0.1", **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    raw = resp.read()
                    if charge:
                        self.budget.charge(endpoint, job_id=self.job.job_id if self.job else None, status=resp.status)
                    # bronze is named from the real path, not the ledger template
                    self._bronze(urllib.parse.urlparse(url).path, raw)
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                if charge:
                    self.budget.charge(endpoint, job_id=self.job.job_id if self.job else None, status=exc.code)
                if exc.code in (400, 401, 403, 404):
                    raise
                last = exc
            except Exception as exc:  # noqa: BLE001 - network/DNS/timeout
                last = exc
            time.sleep(backoff ** attempt)
        raise RuntimeError(f"{self.name}: GET {url} failed after {retries} attempts: {last}")

    def _bronze(self, endpoint: str, raw: bytes) -> None:
        """Keep the raw response untouched, per masterplan.md §8 (bronze is immutable)."""
        day = now()[:10]
        folder = config.BRONZE / self.name / day
        folder.mkdir(parents=True, exist_ok=True)
        safe = endpoint.strip("/").replace("/", "_")[:80] or "root"
        (folder / f"{safe}-{uuid_suffix()}.json").write_bytes(raw)

def uuid_suffix() -> str:
    return new_id("r").split("_")[1]
