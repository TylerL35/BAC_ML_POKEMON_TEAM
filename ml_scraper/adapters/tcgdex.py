"""tcgdex.dev — card catalog, rarity, official scans. No auth, no cost.

Two hard-won facts drive this adapter (masterplan.md §5, verified 2026-10-23):

1. The set roster endpoint (`/sets/{id}`) returns every card but **no rarity**.
2. The rarity *filter* endpoint (`/cards?rarity=`) under-reports and silently
   mismatches on casing (`Ultra Rare` vs `Ultra rare`). It returned 82 rare+
   cards for sv01 where the truth is 93.

Therefore: roster from the set endpoint, rarity from per-card detail. Never the
filter.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator

from ..ops import Limit
from .base import Adapter, Field, Record

API = "https://api.tcgdex.net/v2/en"
ASSETS = "https://assets.tcgdex.net"

# canonical rarity -> aliases seen in tcgdex (casing is inconsistent upstream)
RARITY_ALIASES: dict[str, str] = {
    "common": "common",
    "uncommon": "uncommon",
    "rare": "rare",
    "double rare": "double_rare",
    "ultra rare": "ultra_rare",
    "illustration rare": "illustration_rare",
    "special illustration rare": "special_illustration_rare",
    "hyper rare": "hyper_rare",
    "rare holo": "rare_holo",
    "promo": "promo",
    "amazing rare": "amazing_rare",
    "radiant rare": "radiant_rare",
}

RARE_PLUS = {
    "rare",
    "double_rare",
    "ultra_rare",
    "illustration_rare",
    "special_illustration_rare",
    "hyper_rare",
    "amazing_rare",
    "radiant_rare",
}

SCOPES = {
    "all": None,  # every card in the set
    "rare_plus": RARE_PLUS,
    "hyper": {"hyper_rare"},
    "sir": {"special_illustration_rare", "hyper_rare"},
}

RARITY_ORDER = [
    "common",
    "uncommon",
    "rare",
    "double_rare",
    "ultra_rare",
    "illustration_rare",
    "special_illustration_rare",
    "hyper_rare",
]


def normalize_rarity(raw: str | None) -> str:
    if not raw:
        return "unknown"
    key = re.sub(r"\s+", " ", raw).strip().lower()
    return RARITY_ALIASES.get(key, key.replace(" ", "_"))


class TcgdexAdapter(Adapter):
    """Builds the `cards` entity from a set roster plus per-card detail."""

    name = "tcgdex"
    capabilities = {"catalog"}
    auth_keys = ()

    config_schema = (
        Field("set_ids", "list", ["sv01"], help="tcgdex set ids, e.g. sv01 sv02"),
        Field("scope", "str", "rare_plus", help="all | rare_plus | sir | hyper", choices=list(SCOPES)),
        Field("exclude_sets", "list", [], required=False, help="set ids to exclude (e.g. sve)"),
        Field("workers", "int", 6, required=False, help="concurrent detail fetches"),
        Field("refresh", "bool", False, required=False, help="re-fetch cards already in the store"),
    )

    field_map = {
        "id": "card_id",
        "localId": "local_id",
        "name": "name",
        "rarity": "rarity_raw -> rarity_norm",
        "set.id": "set_id",
        "set.name": "set_name",
        "image": "image_url (+ /high.webp)",
    }

    @property
    def limits(self) -> Limit:
        # tcgdex publishes no quota; stay polite.
        return Limit(per_period=None, period="day", rpm=120)

    def estimate(self, cfg: dict[str, Any]) -> int:
        sets = cfg.get("set_ids") or ["sv01"]
        # one roster call per set, plus one detail call per card not yet stored
        if cfg.get("refresh") or self.store is None:
            return len(sets) * 300 + 1
        known_sets = {c.get("set_id") for c in self.store.read("cards")}
        if set(sets) <= known_sets:
            return len(sets)  # roster only: everything else is skipped
        return len(sets) * 300 + 1

    def fetch(self, cfg: dict[str, Any]) -> Iterator[Record]:
        set_ids = cfg.get("set_ids") or ["sv01"]
        scope = cfg.get("scope", "rare_plus")
        allowed = SCOPES.get(scope, RARE_PLUS)
        workers = int(cfg.get("workers") or 6)
        # skip cards already stored unless explicitly refreshing: idempotency at the
        # network layer, not just the store layer
        known: set[str] = set()
        if not cfg.get("refresh") and self.store is not None:
            known = {c["card_id"] for c in self.store.read("cards")}
        self.skipped_existing = 0

        for set_id in set_ids:
            roster = self._roster(set_id)
            ids = [c["id"] for c in roster]
            if known:
                fresh = [i for i in ids if i not in known]
                self.skipped_existing += len(ids) - len(fresh)
                ids = fresh
            if not ids:
                continue
            details = self._details(ids, workers)
            for card in details:
                yield Record("cards", self._card_record(card, scope=scope, allowed=allowed))

    # ---- internals ----
    def _roster(self, set_id: str) -> list[dict[str, Any]]:
        data = self.http_json(f"{API}/sets/{set_id}", endpoint=f"/sets/{set_id}")
        self._set_meta = getattr(self, "_set_meta", {})
        self._set_meta[set_id] = data.get("name")
        return data.get("cards") or []

    def _details(self, card_ids: list[str], workers: int) -> list[dict[str, Any]]:
        def one(cid: str) -> dict[str, Any] | None:
            try:
                return self.http_json(f"{API}/cards/{cid}", endpoint="/cards/{id}")
            except Exception:  # noqa: BLE001 - one bad card must not kill the build
                return None

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(one, card_ids))
        return [r for r in results if r]

    def _card_record(self, card: dict[str, Any], *, scope: str, allowed: set[str] | None) -> dict[str, Any]:
        rarity_norm = normalize_rarity(card.get("rarity"))
        set_info = card.get("set") or {}
        set_id = set_info.get("id")
        image = card.get("image")
        sets_meta = getattr(self, "_set_meta", {})
        in_scope = allowed is None or rarity_norm in allowed
        return {
            "card_id": card.get("id"),
            "set_id": set_id,
            "set_name": set_info.get("name") or sets_meta.get(set_id),
            "local_id": card.get("localId"),
            "name": card.get("name"),
            "rarity_raw": card.get("rarity"),
            "rarity_norm": rarity_norm,
            "rarity_rank": RARITY_ORDER.index(rarity_norm) if rarity_norm in RARITY_ORDER else None,
            "image_url": image,
            "image_url_hi": f"{image}/high.webp" if image else None,
            "image_url_lo": f"{image}/low.webp" if image else None,
            "illustrator": card.get("illustrator"),
            "regulation_mark": card.get("regulationMark"),
            "selection_rule": f"scope={scope}",
            "in_scope": in_scope,
            "source": self.name,
            "job_id": self.job.job_id if self.job else None,
            "fetched_at": None,  # stamped by the worker
        }
