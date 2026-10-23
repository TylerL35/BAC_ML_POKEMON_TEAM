"""sold-comps.com — the single source of every eBay-derived field.

Three modes, one quota (100 requests/month on the free plan):

  active   GET /v1/scrape?sold=false  -> listings + one s-l1600 image each (free)
  comps    GET /v1/scrape?sold=true   -> individual sales, all grades in one call
  item     GET /v1/item/{itemId}      -> galleries + item specifics (1 call per item)

Facts from the schema spike (docs/spikes/soldcomps-schema.md):
  * one scrape call returns ~60 sales regardless of `count`
  * grade is encoded in `condition` ("Graded - Other 10"), title is the cross-check
  * `bestOfferAccepted` means the price is not the asking price
  * /v1/item returns a different shape for shipping/dates/seller than /v1/scrape
"""

from __future__ import annotations

import re
from typing import Any, Iterator

from .. import config
from ..ops import Limit, new_id, now
from .base import Adapter, Field, Record

API = "https://api.sold-comps.com"
CATEGORY_CCG = "183454"  # eBay "CCG Individual Cards"

GRADERS = ("PSA", "BGS", "CGC", "SGC", "TAG", "ACE", "ARS")

_COND_GRADED = re.compile(
    r"graded\s*-\s*(?P<grader>[A-Za-z]+)?\s*(?P<grade>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_TITLE_GRADED = re.compile(
    r"\b(?P<grader>" + "|".join(GRADERS) + r")\s*[- ]?\s*(?P<grade>\d{1,2}(?:\.\d)?)\b",
    re.IGNORECASE,
)
# "PSA 10 candidate" / "PSA ready" must never be read as graded
_TITLE_REJECT = re.compile(r"\b(candidate|ready|bound|worthy|looks?)\b", re.IGNORECASE)


def parse_grade(condition: str | None, title: str | None) -> dict[str, Any]:
    """Grade from `condition` first; title only as a cross-check/fallback."""
    out: dict[str, Any] = {
        "grader": None,
        "grade": None,
        "grade_source": None,
        "grade_bucket": "unknown",
        "title_grade": None,
    }

    if condition:
        m = _COND_GRADED.search(condition)
        if m:
            grader = (m.group("grader") or "OTHER").upper()
            out["grader"] = grader
            out["grade"] = float(m.group("grade"))
            out["grade_source"] = "condition"

    if title and not _TITLE_REJECT.search(title):
        m = _TITLE_GRADED.search(title)
        if m:
            out["title_grade"] = f"{m.group('grader').upper()} {m.group('grade')}"
            if out["grade"] is None:
                out["grader"] = m.group("grader").upper()
                out["grade"] = float(m.group("grade"))
                out["grade_source"] = "title"
            elif out["grader"] == "OTHER":
                # eBay says "Graded - Other"; the title often names the real grader
                out["grader"] = m.group("grader").upper()
                out["grade_source"] = "condition+title"

    grader, grade = out["grader"], out["grade"]
    if grade is None:
        out["grade_bucket"] = "raw" if condition else "unknown"
    elif grader == "PSA" and grade == 10:
        out["grade_bucket"] = "psa_10"
    elif grader == "PSA" and grade == 9:
        out["grade_bucket"] = "psa_9"
    elif grader == "PSA":
        out["grade_bucket"] = "psa_other"
    else:
        out["grade_bucket"] = f"{str(grader).lower()}_other"

    # disagreement between condition and title is a data-quality flag, not an error
    if out["title_grade"] and out["grade_source"] == "condition":
        out["grade_disagrees"] = out["title_grade"].split()[-1] != str(grade).rstrip("0").rstrip(".")
    return out


_GRADE_TOKENS = set(GRADERS) | {"10", "9", "9.5", "8", "8.5", "7"}


def build_keyword(card: dict[str, Any]) -> str:
    """Card name + collector number is the tightest query that still matches."""
    name = (card.get("name") or "").strip()
    local = str(card.get("local_id") or "").lstrip("0") or "0"
    return f"{name} {local}"


_TITLE_NUMBER = re.compile(r"#?\s*\b(\d{1,3})\s*/\s*(\d{1,3})\b")


def title_number(title: str | None) -> tuple[str, str] | None:
    """Extract a collector number like `253/198` or `#244/198`.

    The denominator must look like a set size (>= 30) so text like "1/2 off" or
    "3/4 sleeves" is not mistaken for a card number.
    """
    for m in _TITLE_NUMBER.finditer(title or ""):
        if int(m.group(2)) >= 30:
            return (m.group(1).lstrip("0") or "0", m.group(2))
    return None


def match_confidence(card: dict[str, Any] | None, title: str | None) -> dict[str, Any]:
    """Cheap identity check until DINOv2/FAISS exists (masterplan stage 5 is deferred).

    The eBay keyword search is loose: a search for `Miraidon ex 253` returns the much
    pricier SIR `244/198` too. Flagging that now keeps it out of price stats later.
    """
    local_id = (card or {}).get("local_id")
    found = title_number(title)
    if not local_id:
        return {"title_number": found[0] if found else None, "title_number_total": found[1] if found else None,
                "title_number_matches": None, "match_confidence": "unknown"}
    want = str(int(local_id))
    if not found:
        return {"title_number": None, "title_number_total": None,
                "title_number_matches": None, "match_confidence": "no_number"}
    got, total = found
    return {
        "title_number": got,
        "title_number_total": total,
        "title_number_matches": got == want,
        "match_confidence": "high" if got == want else "mismatch",
    }


def normalise_shipping(value: Any) -> str | None:
    """`/v1/item` returns "US $9.99"; `/v1/scrape` returns numeric strings."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    m = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return m.group(1) if m else None


class SoldCompsAdapter(Adapter):
    name = "soldcomps"
    capabilities = {"search", "sold_prices", "item_details", "images"}
    auth_keys = ("SOLDCOMPS_API_KEY",)

    config_schema = (
        Field("mode", "str", "comps", help="comps | active | item", choices=["comps", "active", "item"]),
        Field("card_ids", "list", [], required=False, help="empty = every in_scope card in the catalog"),
        Field("item_ids", "list", [], required=False, help="for mode=item"),
        Field("sold_after", "str", None, required=False, help="YYYY-MM-DD; incremental comps refresh"),
        Field("max_items", "int", 100, required=False, help="hard cap on item-detail calls"),
        Field("language", "str", "English", required=False, help="drop listings whose item specifics disagree"),
    )

    field_map = {
        "/v1/scrape.itemId": "listings.item_id / sales.sale_id",
        "/v1/scrape.soldPrice": "sales.sold_price",
        "/v1/scrape.shippingPrice": "sales.shipping",
        "/v1/scrape.endedAt": "sales.ended_at",
        "/v1/scrape.condition": "sales.condition -> grade parsing",
        "/v1/scrape.fullResThumbnailUrl": "images.url",
        "/v1/item.itemSpecifics": "item_specifics (long format)",
        "/v1/item.images[]": "images.url",
        "/v1/item.shipping": "listings.shipping (parse 'US $9.99')",
    }

    @property
    def limits(self) -> Limit:
        per_month = int(config.secret("SOLDCOMPS_MONTHLY_LIMIT") or 100)
        return Limit(per_period=per_month, period="month", rpm=60)

    def preflight(self) -> tuple[bool, str]:
        ok, msg = super().preflight()
        if not ok:
            return ok, msg

        # /usage is free and unmetered: sync the real quota window instead of assuming
        # our calendar month matches the provider's billing cycle (it does not — the
        # free plan runs anchor-to-anchor, currently the 23rd).
        try:
            usage = self.http_json(f"{API}/usage", endpoint="/usage", headers=self._headers(), charge=False)
        except Exception as exc:  # noqa: BLE001 - never block a run on a usage check
            if not self.budget.can_afford():
                return False, f"budget exhausted — {self.budget} (usage check failed: {exc})"
            return True, f"ok (usage check failed: {exc})"

        info = usage.get("usage") or {}
        if info.get("period_start"):
            self.budget.limit.anchor = _parse_ts(info["period_start"])
        remaining = info.get("remaining")
        self.provider_remaining = remaining

        if remaining is not None and remaining <= 0:
            return False, f"sold-comps quota exhausted — resets {self.budget.limit.next_reset().date()}"
        if not self.budget.can_afford():
            return False, f"local ledger says exhausted — {self.budget}"

        reset = str(info.get("reset_at") or "")[:10]
        return True, f"ok — provider reports {remaining} requests remaining, resets {reset}"

    def estimate(self, cfg: dict[str, Any]) -> int:
        mode = cfg.get("mode", "comps")
        if mode == "item":
            return len(cfg.get("item_ids") or [])
        cards = cfg.get("card_ids")
        if cards:
            return len(cards)
        return len(self._scope_cards()) or 1

    # ---- fetch ----
    def fetch(self, cfg: dict[str, Any]) -> Iterator[Record]:
        mode = cfg.get("mode", "comps")
        self._sweep_id = new_id("sweep")
        self._seen_at = now()
        if mode == "item":
            yield from self._fetch_items(cfg)
        elif mode == "active":
            yield from self._fetch_scrape(cfg, sold=False)
        else:
            yield from self._fetch_scrape(cfg, sold=True)

    def _headers(self) -> dict[str, str]:
        key = config.secret("SOLDCOMPS_API_KEY")
        return {"Authorization": f"Bearer {key}"}

    def _scope_cards(self) -> list[dict[str, Any]]:
        if self.store is None:
            return []
        return [c for c in self.store.read("cards", in_scope=True)]

    def _fetch_scrape(self, cfg: dict[str, Any], *, sold: bool) -> Iterator[Record]:
        cards = cfg.get("card_ids") or [c["card_id"] for c in self._scope_cards()]
        by_id = {c["card_id"]: c for c in self.store.read("cards")}
        for card_id in cards:
            card = by_id.get(card_id)
            if not card:
                continue
            keyword = build_keyword(card)
            params = {"keyword": keyword, "sold": "true" if sold else "false", "categoryId": CATEGORY_CCG}
            if cfg.get("sold_after"):
                params["soldAfter"] = cfg["sold_after"]
            query = "&".join(f"{k}={_q(v)}" for k, v in params.items())
            data = self.http_json(
                f"{API}/v1/scrape?{query}",
                endpoint="/v1/scrape",
                headers=self._headers(),
            )
            self._last_keyword = keyword
            meta = {
                "search_total_results": data.get("totalResults"),
                "search_page": data.get("page"),
                "search_has_next_page": data.get("hasNextPage"),
                "search_returned": len(data.get("items") or []),
            }
            items = data.get("items") or []

            if not sold:
                # Every sweep writes a snapshot, even for items whose listing already
                # exists. `listings` dedupes on item_id, so without this a price move is
                # silently dropped and stage 8 (price history) is impossible.
                known = self._previously_seen(card_id, self._sweep_id)
                current: set[str] = set()

            for item in items:
                if sold:
                    yield Record("sales", self._sale_record(item, card, meta))
                else:
                    current.add(str(item.get("itemId")))
                    yield Record("listings", self._listing_record(item, card, meta))
                    yield Record("snapshots", self._snapshot_record(item, card, meta, self._sweep_id, "active"))
                    img = self._image_record(item)
                    if img:
                        yield Record("images", img)

            if not sold:
                # Absence is weak evidence: one call only returns ~240 of 337-544 matches,
                # so a missing item may simply not have been paged in.
                gone_conf = "strong" if not meta.get("search_has_next_page") else "weak"
                for item_id in known - current:
                    yield Record(
                        "snapshots",
                        {
                            "item_id": item_id,
                            "card_id": card_id,
                            "seen_at": self._seen_at,
                            "sweep_id": self._sweep_id,
                            "status": "gone",
                            "gone_confidence": gone_conf,
                            "price": None,
                            "search_returned": meta.get("search_returned"),
                            "search_total_results": meta.get("search_total_results"),
                            "source": self.name,
                            "job_id": self.job.job_id if self.job else None,
                            "fetched_at": None,
                        },
                    )

    def _fetch_items(self, cfg: dict[str, Any]) -> Iterator[Record]:
        cap = int(cfg.get("max_items") or 100)
        for i, item_id in enumerate((cfg.get("item_ids") or [])[:cap]):
            data = self.http_json(
                f"{API}/v1/item/{item_id}",
                endpoint="/v1/item/{itemId}",
                headers=self._headers(),
            )
            yield Record("listings", self._item_listing(data))
            for name, value in (data.get("itemSpecifics") or {}).items():
                yield Record(
                    "item_specifics",
                    {"item_id": item_id, "name": name, "value": value, "source": self.name,
                     "job_id": self.job.job_id if self.job else None, "fetched_at": None},
                )
            for i2, url in enumerate(data.get("images") or []):
                yield Record(
                    "images",
                    {
                        "image_hash": None,  # filled after download
                        "item_id": item_id,
                        "position": i2,
                        "url": url,
                        "source": self.name,
                        "job_id": self.job.job_id if self.job else None,
                        "fetched_at": None,
                    },
                )

    # ---- record builders ----
    def _previously_seen(self, card_id: str, sweep_id: str) -> set[str]:
        """Item ids seen active before, so a disappearance can be recorded."""
        if self.store is None:
            return set()
        return {
            str(s["item_id"])
            for s in self.store.read("snapshots", card_id=card_id, status="active")
            if s.get("sweep_id") != sweep_id
        }

    def _snapshot_record(
        self,
        item: dict[str, Any],
        card: dict[str, Any] | None,
        meta: dict,
        sweep_id: str,
        status: str,
    ) -> dict[str, Any]:
        grade = parse_grade(item.get("condition"), item.get("title"))
        price = _num(item.get("currentPrice")) or _num(item.get("buyItNowPrice")) or _num(item.get("soldPrice"))
        return {
            "item_id": str(item.get("itemId")),
            "card_id": (card or {}).get("card_id"),
            "seen_at": self._seen_at,
            "sweep_id": sweep_id,
            "status": status,
            "gone_confidence": None,
            "price": price,
            "shipping": _num(item.get("shippingPrice")),
            "total_price": _num(item.get("totalPrice")),
            "currency": item.get("currentCurrency") or item.get("soldCurrency"),
            "listing_type": item.get("buyingFormat"),
            "grade_bucket": grade["grade_bucket"],
            "bid_count": item.get("bidCount"),
            "time_left": item.get("timeLeft"),
            "search_returned": meta.get("search_returned"),
            "search_total_results": meta.get("search_total_results"),
            "source": self.name,
            "job_id": self.job.job_id if self.job else None,
            "fetched_at": None,
        }
    def _card_ref(self, card: dict[str, Any] | None) -> dict[str, Any]:
        return {"card_id": (card or {}).get("card_id"), "match_method": "keyword_search"}

    def _sale_record(self, item: dict[str, Any], card: dict[str, Any] | None, meta: dict | None = None) -> dict[str, Any]:
        grade = parse_grade(item.get("condition"), item.get("title"))
        return {
            "sale_id": item.get("itemId"),
            "url": item.get("url"),
            "title": item.get("title"),
            "card_id": (card or {}).get("card_id"),
            "keyword": getattr(self, "_last_keyword", None),
            "sold_price": _num(item.get("soldPrice")),
            "shipping": _num(item.get("shippingPrice")),
            "total_price": _num(item.get("totalPrice")),
            "currency": item.get("soldCurrency"),
            "ended_at": item.get("endedAt"),
            "condition": item.get("condition"),
            "condition_id": item.get("conditionId"),
            "buying_format": item.get("buyingFormat"),
            "best_offer_accepted": item.get("bestOfferAccepted"),
            "bid_count": item.get("bidCount"),
            "seller": item.get("sellerUsername"),
            "seller_feedback": item.get("sellerFeedbackScore"),
            "seller_positive_pct": item.get("sellerPositivePercent"),
            "seller_type": item.get("sellerType"),
            "item_location": item.get("itemLocation"),
            "epid": item.get("epid"),
            "image_url": item.get("fullResThumbnailUrl") or item.get("thumbnailUrl"),
            **grade,
            **match_confidence(card, item.get("title")),
            **(meta or {}),
            "source": self.name,
            "job_id": self.job.job_id if self.job else None,
            "fetched_at": None,
        }

    def _listing_record(self, item: dict[str, Any], card: dict[str, Any] | None, meta: dict | None = None) -> dict[str, Any]:
        grade = parse_grade(item.get("condition"), item.get("title"))
        # Active listings populate `currentPrice`; sold ones populate `soldPrice`.
        price = _num(item.get("currentPrice")) or _num(item.get("buyItNowPrice")) or _num(item.get("soldPrice"))
        return {
            "item_id": item.get("itemId"),
            "url": item.get("url"),
            "title": item.get("title"),
            "price": price,
            "currency": item.get("currentCurrency") or item.get("soldCurrency"),
            "shipping": _num(item.get("shippingPrice")),
            "total_price": _num(item.get("totalPrice")),
            "shipping_type": item.get("shippingType"),
            "seller": item.get("sellerUsername"),
            "listing_type": item.get("buyingFormat"),
            "accepts_offers": item.get("acceptsOffers"),
            "bid_count": item.get("bidCount"),
            "time_left": item.get("timeLeft"),
            "watcher_count": item.get("watcherCount"),
            "card_id": (card or {}).get("card_id"),
            "match_method": "keyword_search",
            **match_confidence(card, item.get("title")),
            "grade_bucket": grade["grade_bucket"],
            "grader": grade["grader"],
            "grade": grade["grade"],
            "cert_number": None,
            "condition_descriptor": item.get("condition"),
            "condition_id": item.get("conditionId"),
            "is_graded": grade["grade"] is not None,
            "epid": item.get("epid"),
            "image_url": item.get("fullResThumbnailUrl") or item.get("thumbnailUrl"),
            "status": "active",
            **(meta or {}),
            "source": self.name,
            "job_id": self.job.job_id if self.job else None,
            "fetched_at": None,
        }

    def _item_listing(self, data: dict[str, Any]) -> dict[str, Any]:
        specifics = data.get("itemSpecifics") or {}
        condition = data.get("condition") or specifics.get("Condition")
        grade = parse_grade(condition, data.get("title"))
        seller = data.get("seller") or {}
        return {
            "item_id": data.get("itemId"),
            "url": data.get("url"),
            "title": data.get("title"),
            "price": _num(data.get("price")),
            "currency": data.get("currency"),
            "shipping": normalise_shipping(data.get("shipping")),
            "seller": seller.get("username"),
            "listing_type": None,
            "card_id": None,
            "match_method": None,
            "grade_bucket": grade["grade_bucket"],
            "grader": grade["grader"],
            "grade": grade["grade"],
            "cert_number": specifics.get("Certification Number") or specifics.get("Cert Number"),
            "condition_descriptor": data.get("conditionDescription") or condition,
            "is_graded": grade["grade"] is not None,
            "language": specifics.get("Language"),
            "card_number": specifics.get("Card Number") or specifics.get("Card #"),
            "set_name_raw": specifics.get("Set"),
            "status": data.get("listingStatus"),
            "best_offer_accepted": data.get("bestOfferAccepted"),
            "ended_at": data.get("endedDate"),
            "image_url": (data.get("images") or [None])[0],
            "image_count": len(data.get("images") or []),
            "source": self.name,
            "job_id": self.job.job_id if self.job else None,
            "fetched_at": None,
        }

    def _image_record(self, item: dict[str, Any]) -> dict[str, Any] | None:
        url = item.get("fullResThumbnailUrl") or item.get("thumbnailUrl")
        if not url:
            return None
        return {
            "image_hash": None,  # filled by the download stage
            "item_id": item.get("itemId"),
            "position": 0,
            "url": url,
            "source": self.name,
            "job_id": self.job.job_id if self.job else None,
            "fetched_at": None,
        }


def _parse_ts(value: str):
    from datetime import datetime, timezone

    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _q(value: Any) -> str:
    from urllib.parse import quote_plus

    return quote_plus(str(value))
