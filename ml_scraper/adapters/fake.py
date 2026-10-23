"""A local adapter with no network access.

Used to exercise the whole pipeline — queue, budget, dedupe, runs, tables —
before spending a single real API call. It is also the reference implementation
of the contract for anyone adding a source.
"""

from __future__ import annotations

from typing import Any, Iterator

from ..ops import Limit
from .base import Adapter, Field, Record


class FakeAdapter(Adapter):
    name = "fake"
    capabilities = {"search"}
    auth_keys = ()

    config_schema = (
        Field("count", "int", 5, help="how many fake records to emit"),
        Field("fail", "bool", False, required=False, help="simulate a failure"),
    )

    @property
    def limits(self) -> Limit:
        return Limit(per_period=1000, period="day", rpm=600)

    def estimate(self, cfg: dict[str, Any]) -> int:
        return int(cfg.get("count", 5))

    def fetch(self, cfg: dict[str, Any]) -> Iterator[Record]:
        if cfg.get("fail"):
            raise RuntimeError("simulated adapter failure")
        for i in range(int(cfg.get("count", 5))):
            yield Record(
                "listings",
                {
                    "item_id": f"fake-{i:04d}",
                    "title": f"Fake Listing {i}",
                    "price": 10.0 + i,
                    "card_id": "sv01-253",
                    "grade_bucket": "raw",
                    "is_graded": False,
                    "status": "active",
                    "source": self.name,
                },
            )
