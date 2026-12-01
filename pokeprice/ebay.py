"""eBay Browse API collector (official API, application token).

Credentials come from the environment:
    EBAY_CLIENT_ID      App ID from https://developer.ebay.com/my/keys (Production keyset)
    EBAY_CLIENT_SECRET  Cert ID from the same page

The Browse API returns *active* listings, so prices are asking prices (Buy It Now by
default), not final sale prices.  See README "Data caveats".
"""
from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

from . import config
from .catalog import load_catalog

TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search"
SCOPE = "https://api.ebay.com/oauth/api_scope"


class EbayError(RuntimeError):
    pass


class EbayClient:
    def __init__(self, client_id: str | None = None, client_secret: str | None = None, marketplace: str = "EBAY_US"):
        self.client_id = client_id or os.environ.get("EBAY_CLIENT_ID")
        self.client_secret = client_secret or os.environ.get("EBAY_CLIENT_SECRET")
        if not (self.client_id and self.client_secret):
            raise EbayError(
                "Put EBAY_CLIENT_ID and EBAY_CLIENT_SECRET in the .env file in the project folder "
                "(Production App ID / Cert ID from https://developer.ebay.com/my/keys)."
            )
        self.marketplace = marketplace
        self.session = requests.Session()
        self._token: str | None = None
        self._token_expiry = 0.0
        self.calls = 0

    def _auth(self) -> str:
        if self._token and time.time() < self._token_expiry - 60:
            return self._token
        r = self.session.post(
            TOKEN_URL,
            auth=(self.client_id, self.client_secret),
            data={"grant_type": "client_credentials", "scope": SCOPE},
            timeout=30,
        )
        if r.status_code != 200:
            raise EbayError(f"eBay token request failed ({r.status_code}): {r.text[:300]}")
        body = r.json()
        self._token = body["access_token"]
        self._token_expiry = time.time() + float(body.get("expires_in", 7200))
        return self._token

    def search(self, q: str, *, limit: int = 200, offset: int = 0, filters: str | None = None) -> dict:
        params = {"q": q, "limit": limit, "offset": offset, "category_ids": config.EBAY_CATEGORY_ID}
        if filters:
            params["filter"] = filters
        for attempt in range(5):
            headers = {"Authorization": f"Bearer {self._auth()}", "X-EBAY-C-MARKETPLACE-ID": self.marketplace}
            r = self.session.get(SEARCH_URL, params=params, headers=headers, timeout=30)
            self.calls += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code == 401:
                self._token = None
            elif r.status_code == 429 and "limit" in r.text.lower() and attempt >= 1:
                raise EbayError("eBay daily call limit reached; re-run `pokeprice collect` tomorrow to resume.")
            elif r.status_code not in (429, 500, 502, 503, 504):
                raise EbayError(f"eBay search failed ({r.status_code}): {r.text[:300]}")
            time.sleep(2**attempt)
        raise EbayError(f"eBay search kept failing for query {q!r}")


def card_query(name: str, number: str, printed_total: int, set_id: str) -> str:
    """Search string that pins down one printing, e.g. 'Charizard ex 199/165'."""
    if set_id == "svp":
        return f"{name} SVP {number} promo"
    return f"{name} {number}/{printed_total:03d}" if str(number).isdigit() else f"{name} {number}"


def _simplify(item: dict, card_id: str, query: str) -> dict:
    price = item.get("price") or {}
    ship = (item.get("shippingOptions") or [{}])[0].get("shippingCost") or {}
    seller = item.get("seller") or {}
    image = (item.get("image") or {}).get("imageUrl") or ((item.get("thumbnailImages") or [{}])[0].get("imageUrl"))
    return {
        "item_id": item.get("itemId"),
        "card_id": card_id,
        "query": query,
        "title": item.get("title"),
        "price": float(price["value"]) if price.get("value") else None,
        "currency": price.get("currency"),
        "shipping": float(ship["value"]) if ship.get("value") else None,
        "condition": item.get("condition"),
        "condition_id": item.get("conditionId"),
        "buying_options": item.get("buyingOptions"),
        "bid_count": item.get("bidCount"),
        "seller_feedback_score": seller.get("feedbackScore"),
        "seller_feedback_pct": float(seller["feedbackPercentage"]) if seller.get("feedbackPercentage") else None,
        "country": (item.get("itemLocation") or {}).get("country"),
        "created": item.get("itemCreationDate"),
        "image_url": image,
        "n_extra_images": len(item.get("additionalImages") or []),
        "url": item.get("itemWebUrl"),
        "collected": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def load_state() -> dict:
    """Collection state.  Files written before rounds existed ({"done": [...]}) are round 0."""
    if not config.COLLECT_STATE_PATH.exists():
        return {"version": 2, "round": 0, "round_started": _now(), "finished": False, "done": []}
    st = json.loads(config.COLLECT_STATE_PATH.read_text())
    if "version" not in st:
        st = {"version": 2, "round": 0, "round_started": None, "finished": False, "done": st.get("done", [])}
    return st


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def collect(
    max_calls: int = 4500,
    per_card: int = 200,
    graded_pass: bool = True,
    min_rarity_for_graded: tuple[str, ...] = (
        "Double Rare", "Ultra Rare", "Illustration Rare", "Special Illustration Rare", "Hyper Rare",
        "Shiny Rare", "Shiny Ultra Rare", "ACE SPEC Rare", "Promo", "Black White Rare",
    ),
    client: EbayClient | None = None,
    new_round: bool = False,
) -> dict:
    """Query Buy-It-Now listings for every catalog card.  Resumable; respects a per-run call budget.

    For each card: one general query, plus (for rarities people actually grade) one query
    with "PSA" appended so graded examples are well represented.

    Each full pass over the catalog is a numbered *round* (a dated price snapshot).  Running
    again continues the current round; new_round=True starts the next one, which is only
    allowed once the current round has finished.  A listing still live in a later round is
    recorded again with its price at that time.
    """
    config.ensure_dirs()
    state = load_state()
    if new_round:
        if not state["finished"]:
            raise EbayError(
                f"Round {state['round']} is not finished yet. Run `collect` without --new-round until it "
                "reports \"finished\": true, then start a new round."
            )
        state = {"version": 2, "round": state["round"] + 1, "round_started": _now(), "finished": False, "done": []}
        _save_state(state)
    client = client or EbayClient()
    cat = load_catalog()
    rnd = state["round"]
    done = set(state["done"])
    seen: set[str] = set()
    if config.LISTINGS_PATH.exists():
        with open(config.LISTINGS_PATH) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get("round", 0) == rnd:
                        seen.add(row["item_id"])

    # Chase cards first: they carry most of the price variance.
    order = cat.assign(_p=cat.rarity.isin(min_rarity_for_graded)).sort_values("_p", ascending=False)
    new_rows = 0
    filters = "buyingOptions:{FIXED_PRICE},priceCurrency:USD"

    def result(finished: bool) -> dict:
        state["done"], state["finished"] = sorted(done), finished
        _save_state(state)
        return {"round": rnd, "new_listings": new_rows, "calls": client.calls, "finished": finished}

    with open(config.LISTINGS_PATH, "a") as out:
        for r in tqdm(order.itertuples(), total=len(order), desc=f"round {rnd} cards"):
            base = card_query(r.name, r.number, r.printed_total, r.set_id)
            queries = [base] + ([base + " PSA"] if graded_pass and r.rarity in min_rarity_for_graded else [])
            for q in queries:
                key = f"{r.card_id}::{q}"
                if key in done:
                    continue
                if client.calls >= max_calls:
                    out.flush()
                    return result(False)
                body = client.search(q, limit=min(per_card, 200), filters=filters)
                for item in body.get("itemSummaries", []) or []:
                    row = _simplify(item, r.card_id, q)
                    if row["item_id"] and row["item_id"] not in seen and row["price"]:
                        seen.add(row["item_id"])
                        row["round"] = rnd
                        out.write(json.dumps(row) + "\n")
                        new_rows += 1
                done.add(key)
            if client.calls % 50 == 0:
                out.flush()
                state["done"] = sorted(done)
                _save_state(state)
    return result(True)


def _save_state(state: dict) -> None:
    tmp = config.COLLECT_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(config.COLLECT_STATE_PATH)


def listing_image_path(item_id: str) -> Path:
    return config.LISTING_IMAGE_DIR / (item_id.replace("|", "_") + ".jpg")


def hires_url(url: str, size: int = 800) -> str:
    """eBay image URLs end in s-l<size>.jpg; ask for a larger rendition."""
    import re

    return re.sub(r"s-l\d+\.(jpg|jpeg|png|webp)", f"s-l{size}.jpg", url)


def download_listing_images(workers: int = 16, size: int = 800) -> int:
    config.ensure_dirs()
    todo = []
    with open(config.LISTINGS_PATH) as f:
        for line in f:
            row = json.loads(line)
            if row.get("image_url") and not listing_image_path(row["item_id"]).exists():
                todo.append((row["item_id"], hires_url(row["image_url"], size)))

    def fetch(item):
        item_id, url = item
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            Image.open(io.BytesIO(r.content)).convert("RGB").save(listing_image_path(item_id), quality=90)
            return 1
        except Exception:
            return 0

    with ThreadPoolExecutor(workers) as ex:
        return sum(tqdm(ex.map(fetch, todo), total=len(todo), desc="listing images"))
