"""Step 2, Task 8: card lists and pristine URLs from tcgdex for every collected set.

B's ``silver/cards.jsonl`` stays authoritative for sv01. For other sets (and any sv01
card missing from B) this module fetches the set's card list from tcgdex, reads each
card's rarity from its own endpoint, and caches the rows in
``cardlab/cards_extra.jsonl``. ``read_scope_cards`` merges the two with B winning a
duplicate ``card_id``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pandas as pd

from cardlab.config import Settings
from cardlab.fetch import HEADERS
from cardlab.sets import SetInfo
from cardlab.sources import CARD_COLUMNS, read_cards, scope_cards

API_ROOT = "https://api.tcgdex.net/v2/en"

#: tcgdex throttles bursts of requests with 429/503; retry those with exponential backoff.
MAX_ATTEMPTS = 5
BACKOFF_START = 1.0

#: tcgdex rarity -> rank. Align the values with B's sv01 ranks: Common 0, Uncommon 1,
#: every rare-or-above string at least 2 (the scope filter is ``rank >= 2``).
RARITY_RANK: dict[str, int] = {
    "Common": 0,
    "Uncommon": 1,
    "Rare": 2,
    "Promo": 2,
    "Rare Holo": 3,
    "Rare Holo GX": 4,
    "Rare Holo V": 4,
    "Rare Holo VMAX": 5,
    "Rare Holo VSTAR": 5,
    "Rare Holo LV.X": 5,
    "Rare Prime": 5,
    "Rare ACE": 5,
    "Rare BREAK": 5,
    "Amazing Rare": 5,
    "Radiant Rare": 5,
    "Trainer Gallery Rare Holo": 5,
    "Rare Ultra": 6,
    "Ultra Rare": 6,
    "Double Rare": 4,
    "Illustration Rare": 6,
    "Illustration rare": 6,
    "Special Illustration Rare": 7,
    "Special illustration rare": 7,
    "Rare Secret": 7,
    "Rare Rainbow": 7,
    "Rare Shiny": 6,
    "Rare Shiny GX": 7,
    "Hyper Rare": 7,
}


def rarity_rank(rarity: object) -> int:
    """A tcgdex rarity string as the corpus's numeric rank (unknown rares stay in scope)."""
    if rarity is None or (isinstance(rarity, float) and pd.isna(rarity)):
        return 0
    text = str(rarity).strip()
    if text in RARITY_RANK:
        return RARITY_RANK[text]
    folded = text.casefold()
    for name, rank in RARITY_RANK.items():
        if name.casefold() == folded:
            return rank
    if "common" in folded and "uncommon" not in folded:
        return 0
    if "uncommon" in folded:
        return 1
    return 2


def rarity_norm(rarity: object) -> str:
    """The corpus's snake-case rarity name (``Special illustration rare`` -> ``special_illustration_rare``)."""
    if rarity is None or (isinstance(rarity, float) and pd.isna(rarity)):
        return ""
    return "_".join(str(rarity).strip().casefold().replace("&", " and ").split())


def _get_json(
    client: httpx.Client,
    path: str,
    *,
    attempts: int = MAX_ATTEMPTS,
    backoff: float = BACKOFF_START,
    sleep=time.sleep,
) -> dict:
    """``GET`` a tcgdex path, retrying throttling (429/5xx) and transport errors.

    tcgdex answers bursts of card requests with 503 and recovers seconds later, so a
    single failure must not abort a whole set: retry with exponential backoff, then
    let the last status error through. A 4xx other than 429 means the card is not
    there, so it is raised immediately.
    """
    url = f"{API_ROOT}/{path}"
    for attempt in range(attempts):
        last_attempt = attempt == attempts - 1
        try:
            response = client.get(url, headers=HEADERS)
        except httpx.TransportError:
            if last_attempt:
                raise
        else:
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.json()
            if last_attempt:
                response.raise_for_status()
        sleep(backoff * 2**attempt)
    raise AssertionError("unreachable: attempts must be >= 1")  # pragma: no cover


def _image_url(image: object) -> str | None:
    if not isinstance(image, str) or not image.strip():
        return None
    return f"{image.rstrip('/')}/high.webp"


def fetch_set_cards(info: SetInfo, client: httpx.Client) -> pd.DataFrame:
    """One ``CARD_COLUMNS`` row per card in the set, with tcgdex's rarity rank."""
    payload = _get_json(client, f"sets/{info.tcgdex_id}")
    rows: list[dict] = []
    for entry in payload.get("cards") or []:
        if not isinstance(entry, dict):
            continue
        local_id = entry.get("localId")
        if local_id is None:
            continue
        local_id = str(local_id)
        card_id = f"{info.set_id}-{local_id}"
        card_payload = _get_json(client, f"cards/{info.tcgdex_id}-{local_id}")
        rarity = card_payload.get("rarity", entry.get("rarity"))
        image = card_payload.get("image", entry.get("image"))
        rows.append(
            {
                "card_id": card_id,
                "set_id": info.set_id,
                "local_id": local_id,
                "name": card_payload.get("name", entry.get("name")),
                "rarity_norm": rarity_norm(rarity),
                "rarity_rank": rarity_rank(rarity),
                "image_url_hi": _image_url(image),
            }
        )
    frame = pd.DataFrame(rows, columns=CARD_COLUMNS)
    frame["rarity_rank"] = pd.to_numeric(frame["rarity_rank"], errors="coerce").astype("Int64")
    return frame


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""), encoding="utf-8"
    )


def sync_cards(
    settings: Settings, set_ids: list[str], client: httpx.Client | None = None
) -> Path:
    """Replace ``set_ids``' rows in ``cards_extra.jsonl`` with fresh tcgdex rows."""
    from cardlab.sets import SETS

    owned = client is not None
    client = client or httpx.Client(timeout=30, follow_redirects=True)
    try:
        frames = [fetch_set_cards(SETS[set_id], client) for set_id in set_ids]
    finally:
        if owned:
            client.close()
    wanted = set(set_ids)
    kept = [row for row in _read_jsonl(settings.cards_extra_path) if row.get("set_id") not in wanted]
    fresh = [
        row for frame in frames for row in frame.to_dict("records")
    ]
    path = settings.guard_write(settings.cards_extra_path)
    _write_jsonl(path, kept + fresh)
    return path


def read_scope_cards(settings: Settings) -> pd.DataFrame:
    """B's cards plus the extras, filtered to ``collect_sets`` and the rarity scope.

    B wins on a duplicate ``card_id``: it is the verified source for sv01.
    """
    mine = read_cards(settings.silver_dir)
    extras = pd.DataFrame(_read_jsonl(settings.cards_extra_path), columns=CARD_COLUMNS)
    if len(extras):
        extras = extras[~extras["card_id"].isin(set(mine["card_id"]))]
        extras["rarity_rank"] = pd.to_numeric(extras["rarity_rank"], errors="coerce").astype("Int64")
        cards = pd.concat([mine, extras[CARD_COLUMNS]], ignore_index=True)
    else:
        cards = mine
    sets = tuple(settings.collect_sets) or (settings.test_set_id,)
    cards = cards[cards["set_id"].isin(sets)]
    return scope_cards(cards, settings.scope_min_rarity_rank)
