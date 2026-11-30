"""Stage 0: the eBay Browse API collector, and the only other module that opens sockets.

`collect` asks the Browse API for listings of each in-scope card, turns every item summary into
one candidate row per image, and appends those rows to `raw_ebay/<set>.jsonl`; `ingest` then
reads them through `read_ebay_raw`. Every search and item request spends one unit of a persisted
daily ledger before it leaves, so a re-run after a crash cannot exceed the day's cap.

The API shapes here follow the plan's fixtures. They are exercised with respx only: the live
smoke test that confirms the real `conditionDescriptors` wording was deferred until the owner
supplies the eBay keys.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

from cardlab.config import Settings
from cardlab.labels import GRADE_MAX, GRADE_MIN, parse_title_grade
from cardlab.sets import SETS, foreign_set_title
from cardlab.sources import CANDIDATE_COLUMNS, item_group, other_set_title

TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search"
ITEM_URL = "https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id"
OAUTH_SCOPE = "https://api.ebay.com/oauth/api_scope"
MARKETPLACE = "EBAY_US"
CATEGORY_POKEMON = "183454"
TOKEN_MARGIN_S = 60
SEARCH_LIMIT = 200

#: eBay throttles bursts with 429 and occasionally answers 5xx; retry those with exponential
#: backoff. Matches `tcgdex._get_json`, so both collectors behave the same way.
MAX_ATTEMPTS = 5
BACKOFF_START = 1.0

SOURCE = "ebay_browse"
LEDGER_NAME = "call_ledger.json"
RAW_NAME = "sv01.jsonl"
SWEEPS_NAME = "sweeps.jsonl"
GALLERIES_NAME = "galleries.jsonl"
SMOKE_DIR = "smoke"

SWEEP_GENERAL = "general"
SWEEP_GRADED = "graded"
GRADED_QUERY_SUFFIX = "PSA"

#: sv01 holds 198 cards. A title's `NNN/198` number is the strongest identity signal eBay gives.
SET_TOTAL = 198
#: any `NNN/TTT` in a title; the total TTT is the set's printed total.
TITLE_FRACTION = re.compile(r"\b(\d{1,3})\s*/\s*(\d{1,3})\b")
TITLE_HASH = re.compile(r"#\s*(\d{1,3})\b")


def raw_name(set_id: str) -> str:
    """The raw Browse file for one set (sv01 keeps the original ``sv01.jsonl``)."""
    return f"{set_id}.jsonl"

# eBay serves one size per image; the largest is s-l1600.
IMAGE_SIZE = re.compile(r"s-l\d+(?=\.(?:jpe?g|png|webp)\b)", re.IGNORECASE)
FULL_SIZE = "s-l1600"

# Descriptor names, as the plan's fixtures spell them.
DESCRIPTOR_GRADER = "professional grader"
DESCRIPTOR_GRADE = "grade"
DESCRIPTOR_CERT = "certification number"
DESCRIPTOR_CONDITION = "card condition"

# A grader's content carries its abbreviation in brackets:
# "Professional Sports Authenticator (PSA)".
GRADER_ABBREVIATION = re.compile(r"\(([^)]+)\)")
# Full names that are reported without brackets.
GRADER_NAMES = {
    "professional sports authenticator": "PSA",
    "beckett grading services": "BGS",
    "certified guaranty company": "CGC",
    "sportscard guaranty": "SGC",
}


class DailyCapReached(RuntimeError):
    """The day's eBay call budget is spent; nothing further may be requested."""


def _utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CallLedger:
    """A daily count of eBay calls, persisted as `{"<UTC date>": count}`.

    `spend` writes the new count before it returns, so a process that dies between the
    reservation and the request still leaves the call spent.
    """

    def __init__(self, path: Path, daily_cap: int):
        self.path = Path(path)
        self.daily_cap = int(daily_cap)

    def _counts(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {
            str(day): int(count)
            for day, count in raw.items()
            if isinstance(count, (int, float))
        }

    def used_today(self) -> int:
        return self._counts().get(_utc_today(), 0)

    def spend(self, n: int = 1) -> None:
        """Reserve `n` calls for today, then persist; raise `DailyCapReached` without spending."""
        used = self.used_today()
        if used + n > self.daily_cap:
            raise DailyCapReached(
                f"eBay daily call cap reached: {used} of {self.daily_cap} used today"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps({_utc_today(): used + n}), encoding="utf-8")
        temporary.replace(self.path)


class EbayClient:
    """Browse API client: one cached OAuth token, one ledger unit per request."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        ledger: CallLedger,
        transport: httpx.BaseTransport | None = None,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.ledger = ledger
        self._transport = transport
        self._client: httpx.Client | None = None
        self._token: str | None = None
        self._token_expiry: datetime | None = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                transport=self._transport, timeout=30, follow_redirects=True
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "EbayClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def token(self) -> str:
        """The cached application token, refreshed 60 s before it expires."""
        now = datetime.now(timezone.utc)
        if (
            self._token is None
            or self._token_expiry is None
            or now >= self._token_expiry - timedelta(seconds=TOKEN_MARGIN_S)
        ):
            response = self.client.post(
                TOKEN_URL,
                auth=(self.client_id, self.client_secret),
                data={"grant_type": "client_credentials", "scope": OAUTH_SCOPE},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            response.raise_for_status()
            body = response.json()
            self._token = str(body["access_token"])
            self._token_expiry = now + timedelta(seconds=int(body.get("expires_in", 7200)))
        return self._token

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token()}",
            "X-EBAY-C-MARKETPLACE-ID": MARKETPLACE,
        }

    def search(
        self,
        q: str,
        limit: int = SEARCH_LIMIT,
        offset: int = 0,
        category_id: str = CATEGORY_POKEMON,
        fieldgroups: str | None = None,
        filter: str | None = None,
    ) -> dict:
        """One item-summary search; spends one ledger unit before the request."""
        self.ledger.spend(1)
        params: dict[str, object] = {
            "q": q,
            "category_ids": category_id,
            "limit": limit,
            "offset": offset,
        }
        if fieldgroups:
            params["fieldgroups"] = fieldgroups
        if filter:
            params["filter"] = filter
        response = self.client.get(SEARCH_URL, params=params, headers=self._headers())
        response.raise_for_status()
        return response.json()

    def get_item(
        self,
        legacy_item_id: str,
        *,
        attempts: int = MAX_ATTEMPTS,
        backoff: float = BACKOFF_START,
        sleep=time.sleep,
    ) -> dict:
        """One full item, retrying throttling (429/5xx) and transport errors.

        Same contract as `tcgdex._get_json`: a 429, any 5xx or a transport error is retried
        with exponential backoff and the last status error is raised; any other 4xx fails
        immediately. Each attempt spends one ledger unit, because each is a real call.
        """
        for attempt in range(attempts):
            last_attempt = attempt == attempts - 1
            self.ledger.spend(1)
            try:
                response = self.client.get(
                    ITEM_URL,
                    params={"legacy_item_id": str(legacy_item_id)},
                    headers=self._headers(),
                )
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


def _item_urls(item: dict) -> list[str]:
    """Every image URL the item carries, primary first, blank entries skipped."""
    urls = [str((item.get("image") or {}).get("imageUrl") or "")]
    urls.extend(
        str((entry or {}).get("imageUrl") or "") for entry in item.get("additionalImages") or []
    )
    return [url for url in urls if url]


def image_urls(item: dict) -> list[str]:
    """Primary image first, then `additionalImages`, each rewritten to `s-l1600`."""
    out: list[str] = []
    for url in _item_urls(item):
        full = IMAGE_SIZE.sub(FULL_SIZE, url)
        if full not in out:
            out.append(full)
    return out


def _descriptor_values(item: dict) -> dict[str, str]:
    """Descriptor name (lower-cased) -> its first value's content."""
    values: dict[str, str] = {}
    for descriptor in item.get("conditionDescriptors") or []:
        if not isinstance(descriptor, dict):
            continue
        name = str(descriptor.get("name") or "").strip().casefold()
        entries = descriptor.get("values") or []
        content = entries[0].get("content") if entries and isinstance(entries[0], dict) else None
        if name and content is not None and str(content).strip():
            values.setdefault(name, str(content).strip())
    return values


def _grader_name(content: str) -> str | None:
    """`"Professional Sports Authenticator (PSA)"` -> `"PSA"`; unknown services stay unknown."""
    bracketed = GRADER_ABBREVIATION.search(content)
    if bracketed:
        return bracketed.group(1).strip().upper() or None
    folded = content.casefold()
    for name, abbreviation in GRADER_NAMES.items():
        if folded.startswith(name):
            return abbreviation
    return None


def _grade_value(content: str) -> float | None:
    try:
        grade = float(str(content).strip())
    except (TypeError, ValueError):
        return None
    return grade if GRADE_MIN <= grade <= GRADE_MAX else None


def parse_descriptors(item: dict) -> dict:
    """`grader`, `grade`, `psa_cert` and `raw_condition` from `conditionDescriptors`."""
    values = _descriptor_values(item)
    grader_content = values.get(DESCRIPTOR_GRADER)
    grader = _grader_name(grader_content) if grader_content else None
    grade_content = values.get(DESCRIPTOR_GRADE)
    grade = _grade_value(grade_content) if grade_content and grader else None
    return {
        "grader": grader,
        "grade": grade,
        "psa_cert": values.get(DESCRIPTOR_CERT) or None,
        "raw_condition": values.get(DESCRIPTOR_CONDITION) or None,
    }


def _title_fraction(title: object) -> tuple[int, int] | None:
    match = TITLE_FRACTION.search("" if title is None else str(title))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _title_number(title: object, printed_total: int = SET_TOTAL) -> int | None:
    fraction = _title_fraction(title)
    if fraction is None or fraction[1] != int(printed_total):
        return None
    return fraction[0]


def _local_number(local_id: object) -> int | None:
    try:
        return int(str(local_id).lstrip("0") or "0")
    except (TypeError, ValueError):
        return None


def _match_confidence(title: object, local_id: object, set_id: str = "sv01") -> str:
    """`mismatch` when the title names another set; else `high` for the right `NNN/<total>` or
    `#NNN`, `mismatch` for another card's number, `no_number` when the title has none."""
    if foreign_set_title(title, set_id):
        return "mismatch"
    printed_total = SETS[set_id].printed_total if set_id in SETS else SET_TOTAL
    expected = _local_number(local_id)
    fraction = _title_fraction(title)
    if fraction is not None and fraction[1] != printed_total:
        return "mismatch"
    number = _title_number(title, printed_total)
    if number is not None:
        return "high" if expected is not None and number == expected else "mismatch"
    hashed = TITLE_HASH.search("" if title is None else str(title))
    if hashed and expected is not None and int(hashed.group(1)) == expected:
        return "high"
    return "no_number"


def _item_id(item: dict) -> str:
    legacy = item.get("legacyItemId")
    if legacy:
        return str(legacy)
    return item_group(str(item.get("itemId") or ""))


def _item_group(item: dict) -> str:
    raw = item.get("itemId")
    return item_group(str(raw)) if raw else _item_id(item)


def _price_value(item: dict) -> float | None:
    value = (item.get("price") or {}).get("value")
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _title_grade(title: object, descriptors: dict) -> tuple[str | None, float | None, str]:
    """Grade precedence: descriptor, then title, then none."""
    if descriptors["grade"] is not None:
        return descriptors["grader"], descriptors["grade"], "descriptor"
    from_title = parse_title_grade("" if title is None else str(title))
    if from_title is not None:
        return from_title[0], from_title[1], "title"
    return None, None, "none"


def parse_summary(item: dict, card: dict) -> list[dict]:
    """One `CANDIDATE_COLUMNS` row per image of one Browse item summary."""
    descriptors = parse_descriptors(item)
    title = item.get("title")
    grader, grade, grade_source = _title_grade(title, descriptors)
    price = _price_value(item)
    options = item.get("buyingOptions") or []
    shared = {
        "source": SOURCE,
        "item_id": _item_id(item),
        "item_group": _item_group(item),
        "card_id": card.get("card_id"),
        "card_set_id": card.get("set_id"),
        "card_local_id": card.get("local_id"),
        "match_confidence": _match_confidence(
            title, card.get("local_id"), str(card.get("set_id") or "sv01")
        ),
        "title": None if title is None else str(title),
        "price": price,
        "ended_at": None,
        "buying_format": options[0] if options else None,
        "best_offer_accepted": None,
        "seller": (item.get("seller") or {}).get("username"),
        "grader": grader,
        "grade_raw": grade,
        "grade_source": grade_source,
        "raw_condition": descriptors["raw_condition"],
        "psa_cert": descriptors["psa_cert"],
    }
    urls = image_urls(item)
    if not urls:
        return []
    return [{**shared, "position": position, "url": url} for position, url in enumerate(urls)]


def _card_query(card: dict) -> str:
    parts = [str(card.get(key) or "").strip() for key in ("name", "local_id")]
    return " ".join(part for part in parts if part)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def read_ebay_raw(raw_dir: Path) -> pd.DataFrame:
    """Every Browse row under `raw_dir`, de-duplicated on `(item_id, position)`.

    The sweep and gallery logs share the directory but carry no photo, so any line without
    both an `item_id` and a `position` is not a row and is skipped.
    """
    rows = [
        row
        for path in sorted(Path(raw_dir).glob("*.jsonl"))
        for row in _read_jsonl(path)
        if "item_id" in row and "position" in row
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in CANDIDATE_COLUMNS})
    for column in CANDIDATE_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[CANDIDATE_COLUMNS].drop_duplicates(subset=["item_id", "position"], keep="first")
    frame = frame.reset_index(drop=True)
    # Rows collected before the per-set flag existed still carry the old confidence; the
    # next `ingest` re-flags them here against the set the row was collected for.
    if "card_set_id" in frame.columns:
        foreign = [
            foreign_set_title(title, str(set_id) if isinstance(set_id, str) and set_id else "sv01")
            for title, set_id in zip(frame["title"].tolist(), frame["card_set_id"].tolist())
        ]
    else:
        foreign = frame["title"].map(other_set_title).fillna(False).tolist()
    foreign = pd.Series(foreign, index=frame.index).fillna(False).astype(bool)
    frame.loc[foreign, "match_confidence"] = "mismatch"
    return frame


def _row_key(row: dict) -> tuple[object, object]:
    return row.get("item_id"), row.get("position")


def _sweep_key(row: dict) -> tuple[object, object, object]:
    return row.get("card_id"), row.get("sweep"), row.get("offset")


def _int_or_none(value: object) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _append_jsonl(handle, row: dict) -> None:
    handle.write(json.dumps(row) + "\n")
    handle.flush()


def _sweep_query(card: dict, graded: bool, grade: float | None = None) -> str:
    """The Browse query for one card; sv01's wording is unchanged."""
    set_id = str(card.get("set_id") or "sv01")
    if set_id == "sv01" or set_id not in SETS:
        query = _card_query(card)
    else:
        name = SETS[set_id].names[0]
        parts = [str(card.get("name") or "").strip(), str(card.get("local_id") or "").strip(), name]
        query = " ".join(part for part in parts if part)
    if grade is not None:
        return f"{query} {GRADED_QUERY_SUFFIX} {int(grade)}" if query else query
    return f"{query} {GRADED_QUERY_SUFFIX}" if graded and query else query


def _page_done(n: int, total: int | None, offset: int) -> bool:
    """A short page, or a page that reaches eBay's reported total, ends the paging."""
    if n < SEARCH_LIMIT:
        return True
    return total is not None and offset + SEARCH_LIMIT >= total


def collect_scope(
    client: EbayClient,
    cards: pd.DataFrame,
    settings: Settings,
    pages: int | None = None,
    graded: bool = False,
    refresh: bool = False,
    grade: float | None = None,
) -> int:
    """Search each card, appending new Browse rows to `raw_ebay/<set>.jsonl`.

    `pages` defaults to `settings.collect_max_pages`; paging also stops as soon as eBay runs
    out of results. `graded` searches `"<name> <local_id> [<set name>] PSA"` with
    `settings.graded_search_filter`; `grade` narrows the query to `PSA 8` and gets its own
    sweep name (`graded8`), so it never shares a sweep-log key with the plain graded sweep.
    Every request is logged to `raw_ebay/sweeps.jsonl`, and without `refresh` a
    `(card_id, sweep, offset)` already in that log is not requested again, so a complete
    sweep makes no calls. Returns the number of rows written. A spent ledger stops the run
    with `DailyCapReached`; rows found before that are already on disk.
    """
    raw_dir = settings.raw_ebay_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    sweeps_path = settings.guard_write(raw_dir / SWEEPS_NAME)
    if grade is not None:
        sweep = f"graded{int(grade)}"
    else:
        sweep = SWEEP_GRADED if graded else SWEEP_GENERAL
    budget = settings.collect_max_pages if pages is None else int(pages)
    filter_value = (settings.graded_search_filter if graded or grade is not None else None) or None

    done = {} if refresh else {_sweep_key(row): row for row in _read_jsonl(sweeps_path)}
    seen = {_row_key(row) for row in read_ebay_raw(raw_dir).to_dict("records")}

    written = 0
    handles: dict[str, object] = {}
    with ExitStack() as stack:
        sweeps_handle = stack.enter_context(sweeps_path.open("a", encoding="utf-8"))
        for _, card in cards.iterrows():
            card = card.to_dict()
            query = _sweep_query(card, graded, grade)
            if not query:
                continue
            set_id = str(card.get("set_id") or "sv01")
            if set_id not in handles:
                path = settings.guard_write(raw_dir / raw_name(set_id))
                path.parent.mkdir(parents=True, exist_ok=True)
                handles[set_id] = stack.enter_context(path.open("a", encoding="utf-8"))
            handle = handles[set_id]
            for page in range(budget):
                offset = page * SEARCH_LIMIT
                key = (card.get("card_id"), sweep, offset)
                stored = done.get(key)
                if stored is not None:
                    # Already swept: its recorded page still decides whether paging goes on.
                    if _page_done(
                        _int_or_none(stored.get("n")) or 0,
                        _int_or_none(stored.get("total")),
                        offset,
                    ):
                        break
                    continue
                payload = client.search(
                    query,
                    offset=offset,
                    fieldgroups="EXTENDED",
                    filter=filter_value,
                )
                items = [
                    item
                    for item in payload.get("itemSummaries") or []
                    if isinstance(item, dict)
                ]
                for item in items:
                    for row in parse_summary(item, card):
                        row_key = _row_key(row)
                        if row_key in seen:
                            continue
                        seen.add(row_key)
                        handle.write(json.dumps(row) + "\n")
                        written += 1
                handle.flush()
                total = _int_or_none(payload.get("total"))
                record = {
                    "card_id": card.get("card_id"),
                    "sweep": sweep,
                    "offset": offset,
                    "n": len(items),
                    "total": total,
                    "at": _now(),
                }
                _append_jsonl(sweeps_handle, record)
                done[key] = record
                if _page_done(len(items), total, offset):
                    break
    return written


def _galleries_done(raw_dir: Path) -> set[str]:
    """Every `item_group` already recorded in `galleries.jsonl`, whatever its status."""
    return {
        str(row.get("item_group"))
        for row in _read_jsonl(Path(raw_dir) / GALLERIES_NAME)
        if row.get("item_group") is not None
    }


def _gallery_grade(row: dict, grades: set[float]) -> bool:
    """True when the row names a PSA grade in `grades` for a listing that is this card."""
    if row.get("grader") != "PSA" or row.get("match_confidence") == "mismatch":
        return False
    try:
        return float(row.get("grade_raw")) in grades
    except (TypeError, ValueError):
        return False


def _gallery_card(row: dict) -> dict:
    """The `parse_summary` card a stored row was collected for."""
    return {
        "card_id": row.get("card_id"),
        "set_id": row.get("card_set_id"),
        "local_id": row.get("card_local_id"),
    }


def _skippable_listing_error(error: httpx.HTTPStatusError) -> bool:
    """True for a per-listing 4xx that should be skipped, not retried or fatal.

    404 keeps its own `"missing"` record, and 401/403 mean the credentials are wrong
    rather than this one listing being dead. A 4xx from the token endpoint is never a
    listing failure, even though it reaches here through `get_item`.
    """
    status = error.response.status_code
    if not 400 <= status < 500 or status in (401, 403, 404, 429):
        return False
    return str(error.response.request.url).startswith(ITEM_URL)


def collect_galleries(
    client: EbayClient,
    settings: Settings,
    max_calls: int | None = None,
    *,
    summary: dict | None = None,
    sleep=time.sleep,
) -> int:
    """One `get_item` per graded Browse listing, adding its other photos.

    A listing is fetched when its rows are `ebay_browse`, carry a PSA grade in
    `settings.graded_grades`, are not a `mismatch`, and its `item_group` is not yet in
    `raw_ebay/galleries.jsonl`. The payload's rows go through `parse_summary`, skipping
    `(item_id, position)` keys already in `raw_ebay/`, and `{"item_group", "status": "ok"}`
    is recorded; an HTTP 404 records `"missing"`. A 4xx other than 429/401/403 on one
    listing records `"skipped"` with its item id and status, counts it in `summary`, and
    moves on, so one dead listing cannot abort the pass. A 429 that outlives `get_item`'s
    retries stops the pass cleanly, like `DailyCapReached`: rows already written stay,
    the throttled listing is not recorded, and `summary["rate_limited"]` says the pass was
    incomplete. Returns the number of listings attempted, stopping before any call the
    daily cap would refuse and after `max_calls` listings; `summary["attempts"]` is the
    real requests the ledger paid for, retries included, so it can exceed that return
    value, and `summary["completed"]` counts listings whose gallery was written.
    """
    raw_dir = settings.raw_ebay_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = settings.guard_write(raw_dir / GALLERIES_NAME)

    done = _galleries_done(raw_dir)
    rows = read_ebay_raw(raw_dir).to_dict("records")
    seen = {_row_key(row) for row in rows}
    grades = {float(grade) for grade in settings.graded_grades}

    wanted: dict[str, dict] = {}
    for row in rows:
        group = row.get("item_group")
        if row.get("source") != SOURCE or group is None or str(group) in done:
            continue
        if _gallery_grade(row, grades):
            wanted.setdefault(str(group), row)

    calls = 0
    skipped = 0
    attempts = 0
    completed = 0
    rate_limited = False
    handles: dict[str, object] = {}

    def attempts_spent(spent_before: int) -> int:
        """Ledger units this listing's `get_item` really spent: one per attempt."""
        return max(0, client.ledger.used_today() - spent_before)

    def handle_for(card: dict):
        set_id = str(card.get("set_id") or "sv01")
        path = settings.guard_write(raw_dir / raw_name(set_id))
        path.parent.mkdir(parents=True, exist_ok=True)
        return path.open("a", encoding="utf-8")

    with ExitStack() as stack:
        log = stack.enter_context(log_path.open("a", encoding="utf-8"))
        for group, row in wanted.items():
            if max_calls is not None and calls >= int(max_calls):
                break
            spent_before = client.ledger.used_today()
            try:
                payload = client.get_item(group, sleep=sleep)
            except DailyCapReached:
                attempts += attempts_spent(spent_before)
                break
            except httpx.HTTPStatusError as error:
                attempts += attempts_spent(spent_before)
                if error.response.status_code == 429:
                    # Retries are already exhausted; the day's quota is spent. Stop like
                    # `DailyCapReached` and leave the listing unrecorded so a resume redoes it.
                    rate_limited = True
                    break
                if error.response.status_code == 404:
                    calls += 1
                    _append_jsonl(log, {"item_group": group, "status": "missing"})
                    continue
                if not _skippable_listing_error(error):
                    raise
                calls += 1
                skipped += 1
                _append_jsonl(
                    log,
                    {
                        "item_group": group,
                        "status": "skipped",
                        "http_status": error.response.status_code,
                    },
                )
                continue
            attempts += attempts_spent(spent_before)
            calls += 1
            card = _gallery_card(row)
            set_id = str(card.get("set_id") or "sv01")
            if set_id not in handles:
                handles[set_id] = stack.enter_context(handle_for(card))
            handle = handles[set_id]
            for new in parse_summary(payload, card):
                new_key = _row_key(new)
                if new_key in seen:
                    continue
                seen.add(new_key)
                handle.write(json.dumps(new) + "\n")
            handle.flush()
            _append_jsonl(log, {"item_group": group, "status": "ok"})
            completed += 1
    if summary is not None:
        summary["calls"] = calls
        summary["attempts"] = attempts
        summary["skipped"] = skipped
        summary["completed"] = completed
        summary["rate_limited"] = rate_limited
    return calls


def _descriptor_names(*payloads: dict) -> list[str]:
    names: set[str] = set()
    for payload in payloads:
        for descriptor in payload.get("conditionDescriptors") or []:
            if isinstance(descriptor, dict) and descriptor.get("name"):
                names.add(str(descriptor["name"]))
        for summary in payload.get("itemSummaries") or []:
            if isinstance(summary, dict):
                names.update(_descriptor_names(summary))
    return sorted(names)


def smoke(client: EbayClient, card: dict, out_dir: Path) -> dict:
    """Three calls against the live API, saved under `out_dir`, answering four questions.

    Answers: whether a plain search, an `EXTENDED` search and a full item carry additional
    images, and which `conditionDescriptors` names the real API uses.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    query = _card_query(card)

    basic = client.search(query)
    (out_dir / "search.json").write_text(json.dumps(basic, indent=2), encoding="utf-8")
    extended = client.search(query, fieldgroups="EXTENDED")
    (out_dir / "search_extended.json").write_text(
        json.dumps(extended, indent=2), encoding="utf-8"
    )

    summaries = [
        item
        for payload in (basic, extended)
        for item in payload.get("itemSummaries") or []
        if isinstance(item, dict)
    ]
    item: dict = {}
    for summary in summaries:
        legacy = _item_id(summary)
        if legacy:
            item = client.get_item(legacy)
            break
    (out_dir / "get_item.json").write_text(json.dumps(item, indent=2), encoding="utf-8")

    def has_additional(payload: dict) -> bool:
        return any(
            item.get("additionalImages")
            for item in payload.get("itemSummaries") or []
            if isinstance(item, dict)
        )

    return {
        "search_has_additional_images": has_additional(basic),
        "extended_has_additional_images": has_additional(extended),
        "get_item_image_count": len(image_urls(item)) if item else 0,
        "descriptor_names": _descriptor_names(basic, extended, item),
    }
