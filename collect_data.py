"""
collect_data.py  —  Week 1 data plumbing for the Pokémon card grading project.

One file, copy-paste into VS Code. Only third-party dependency: `requests`.

    pip install requests

WHAT IT DOES
------------
  cards      Download the card list for our sets (SIR + Hyper Rare only) from the
             Pokémon TCG GitHub data, and save the official reference images.
  snapshot   Search eBay (Browse API) for every card, log each listing and today's
             price, download listing photos for new listings, and check listings
             that disappeared to record their outcome (sold / ended).
  psa        Look up PSA cert numbers found in graded listings (PSA Public API,
             stays under the 100 lookups/day limit).
  prices     Save today's TCGplayer raw prices for every card (pokemontcg.io).
  daily      snapshot + prices + psa  (this is what you schedule once a day)
  status     Print how much data has been collected so far.
  export     Write every table to CSV in data/exports/ for pandas / Excel.
  schedule   (macOS) Run `daily` automatically every day, e.g. --at 09:00
  unschedule (macOS) Remove that schedule.

    python collect_data.py cards
    python collect_data.py psa --cert 12345678     # test your PSA token
    python collect_data.py daily                    # skips eBay until keys are in .env
    python collect_data.py schedule --at 09:00
    python collect_data.py status

CREDENTIALS
-----------
Put a file called `.env` next to this script (never commit it to GitHub):

    EBAY_CLIENT_ID=your-ebay-app-id
    EBAY_CLIENT_SECRET=your-ebay-cert-id
    PSA_API_TOKEN=your-psa-token
    POKEMONTCG_API_KEY=optional-free-key

All data goes into ./data/  (SQLite database + images).
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests

# =============================================================================
# CONFIG — edit these
# =============================================================================

# Set IDs from the Pokémon TCG data (https://github.com/PokemonTCG/pokemon-tcg-data).
# e.g. sv3pt5 = 151, sv8pt5 = Prismatic Evolutions, sv2 = Paldea Evolved, sv4 = Paradox Rift
SETS = ["sv3pt5", "sv8pt5", "sv2", "sv4"]          # <-- CONFIRM WITH TEAM

RARITIES = ["Special Illustration Rare", "Hyper Rare"]

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "cards.db"
REF_IMG_DIR = DATA_DIR / "reference_images"
LISTING_IMG_DIR = DATA_DIR / "listing_photos"
EXPORT_DIR = DATA_DIR / "exports"

EBAY_ENV = "production"            # "production" or "sandbox"
EBAY_MARKETPLACE = "EBAY_US"
EBAY_CATEGORY_ID = "183454"        # CCG Individual Cards
EBAY_PAGE_SIZE = 200               # max allowed by Browse API
EBAY_MAX_PAGES_PER_CARD = 3        # up to 600 listings per card per day
EBAY_DAILY_LIMIT = 4800            # eBay's default Browse API limit is 5,000 calls/day

DOWNLOAD_PHOTOS = True
MAX_PHOTOS_PER_LISTING = 6
PHOTO_SIZE = "s-l1600"             # eBay's largest standard image size

PSA_DAILY_LIMIT = 95               # PSA free tier is 100/day; leave a buffer

GITHUB_DATA = "https://raw.githubusercontent.com/PokemonTCG/pokemon-tcg-data/master"
POKEMONTCG_API = "https://api.pokemontcg.io/v2"

# Titles containing any of these are not real single cards — skip them.
JUNK_WORDS = ["proxy", "custom", "orica", "fan art", "replica", "digital", "code card",
              "metal card", "gold card", "empty", "case only", "slab only", "sticker"]

# =============================================================================
# Helpers
# =============================================================================

def load_env(path: Path = Path(__file__).resolve().parent / ".env") -> None:
    """Minimal .env reader (no python-dotenv needed). Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


SESSION = requests.Session()
SESSION.headers["User-Agent"] = "nyu-card-grading-research/0.1"


def http(method: str, url: str, *, retries: int = 4, **kw) -> requests.Response:
    """HTTP with retry + backoff on rate limits and server errors."""
    kw.setdefault("timeout", 30)
    for attempt in range(retries):
        try:
            r = SESSION.request(method, url, **kw)
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            log(f"  network error ({e.__class__.__name__}), retrying...")
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            try:
                wait = int(r.headers.get("Retry-After", 2 ** (attempt + 1)))
            except ValueError:
                wait = 2 ** (attempt + 1)
            # Rate limits (429) deserve the full wait; a broken server (5xx) doesn't.
            wait = min(wait, 60 if r.status_code == 429 else 10)
            log(f"  HTTP {r.status_code}, waiting {wait}s...")
            time.sleep(wait)
            continue
        return r
    return r


# =============================================================================
# Database
# =============================================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    card_id        TEXT PRIMARY KEY,      -- e.g. sv3pt5-199
    set_id         TEXT, set_name TEXT, release_date TEXT,
    name           TEXT, number TEXT, printed_total INTEGER,
    rarity         TEXT, artist TEXT,
    image_url      TEXT, image_path TEXT,
    search_query   TEXT
);

CREATE TABLE IF NOT EXISTS listings (
    item_id        TEXT PRIMARY KEY,      -- eBay Browse id, e.g. v1|1234567890|0
    legacy_item_id TEXT,
    card_id        TEXT REFERENCES cards(card_id),
    title          TEXT, url TEXT,
    match_quality  TEXT,                  -- 'number' (title has 199/165) or 'name_only'
    is_lot         INTEGER, is_japanese INTEGER,
    condition      TEXT, condition_id TEXT,
    is_graded      INTEGER, grader TEXT, grade TEXT, cert_number TEXT,
    buying_options TEXT,                  -- FIXED_PRICE / AUCTION / BEST_OFFER
    seller         TEXT, seller_feedback_pct TEXT, seller_feedback_score INTEGER,
    item_location  TEXT,
    created_date   TEXT,                  -- when the seller listed it
    end_date       TEXT,                  -- auction end (if known)
    first_seen     TEXT, last_seen TEXT,
    status         TEXT DEFAULT 'active', -- active / ended / unavailable
    outcome        TEXT,                  -- sold / unsold / unknown (filled when it ends)
    final_price    REAL, final_currency TEXT,
    final_bid_count INTEGER, sold_quantity INTEGER,
    outcome_checked TEXT,
    details_fetched INTEGER DEFAULT 0,    -- 1 once we pulled item aspects
    aspects_json   TEXT,
    n_photos       INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS snapshots (       -- one row per listing per day
    item_id        TEXT, snap_date TEXT,
    price          REAL, currency TEXT,
    current_bid    REAL, bid_count INTEGER,
    shipping_cost  REAL,
    PRIMARY KEY (item_id, snap_date)
);

CREATE TABLE IF NOT EXISTS photos (
    item_id TEXT, idx INTEGER, url TEXT, path TEXT,
    PRIMARY KEY (item_id, idx)
);

CREATE TABLE IF NOT EXISTS psa_certs (
    cert_number    TEXT PRIMARY KEY,
    item_id        TEXT,                  -- listing where we found it
    status         TEXT,                  -- pending / found / not_found / error
    card_grade     TEXT, grade_description TEXT,
    subject        TEXT, card_number TEXT, year TEXT, brand TEXT, variety TEXT,
    total_population INTEGER, population_higher INTEGER,
    raw_json       TEXT, looked_up_at TEXT
);

CREATE TABLE IF NOT EXISTS raw_prices (      -- TCGplayer market prices, daily
    card_id TEXT, price_date TEXT, variant TEXT,
    low REAL, mid REAL, high REAL, market REAL, tcgplayer_updated TEXT,
    PRIMARY KEY (card_id, price_date, variant)
);

CREATE TABLE IF NOT EXISTS api_usage (
    api TEXT, usage_date TEXT, calls INTEGER,
    PRIMARY KEY (api, usage_date)
);

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    command TEXT, started TEXT, finished TEXT, summary TEXT
);
"""


def db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def count_api_call(conn, api: str, n: int = 1) -> None:
    conn.execute(
        "INSERT INTO api_usage VALUES (?,?,?) ON CONFLICT(api, usage_date) "
        "DO UPDATE SET calls = calls + excluded.calls", (api, today(), n))


def api_calls_today(conn, api: str) -> int:
    row = conn.execute("SELECT calls FROM api_usage WHERE api=? AND usage_date=?",
                       (api, today())).fetchone()
    return row["calls"] if row else 0


# =============================================================================
# 1. Card database + reference images
# =============================================================================

def build_search_query(name: str, number: str, printed_total: int) -> str:
    # e.g. "Charizard ex 199/165" — the number/total is what pins down the exact print
    return f"{name} {number}/{printed_total}"


def cmd_cards(conn) -> str:
    all_sets = http("GET", f"{GITHUB_DATA}/sets/en.json").json()
    set_info = {s["id"]: s for s in all_sets}
    missing = [s for s in SETS if s not in set_info]
    if missing:
        sv = [f"{s['id']} ({s['name']})" for s in all_sets if s["series"] == "Scarlet & Violet"]
        sys.exit(f"Unknown set id(s): {missing}\nScarlet & Violet sets:\n  " + "\n  ".join(sv))

    REF_IMG_DIR.mkdir(parents=True, exist_ok=True)
    total, img_ok, img_fail = 0, 0, 0
    for set_id in SETS:
        s = set_info[set_id]
        cards = http("GET", f"{GITHUB_DATA}/cards/en/{set_id}.json").json()
        keep = [c for c in cards if c.get("rarity") in RARITIES]
        by_rarity = ", ".join(
            "%s: %d" % (r, sum(1 for c in keep if c.get("rarity") == r)) for r in RARITIES)
        log(f"{s['name']} ({set_id}): {len(keep)} cards ({by_rarity})")

        for c in keep:
            img_url = c["images"].get("large") or c["images"].get("small")
            img_path = REF_IMG_DIR / set_id / f"{c['number']}.png"
            if not img_path.exists():
                try:
                    r = http("GET", img_url)
                    r.raise_for_status()
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                    img_path.write_bytes(r.content)
                    img_ok += 1
                except Exception as e:
                    img_fail += 1
                    log(f"  could not download image for {c['id']}: {e}")
            conn.execute("""
                INSERT OR REPLACE INTO cards VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (c["id"], set_id, s["name"], s["releaseDate"], c["name"], c["number"],
                 s["printedTotal"], c["rarity"], c.get("artist"), img_url,
                 str(img_path.relative_to(DATA_DIR)) if img_path.exists() else None,
                 build_search_query(c["name"], c["number"], s["printedTotal"])))
            total += 1
        conn.commit()

    export_table(conn, "cards", DATA_DIR / "card_list.csv")
    return f"{total} cards saved, {img_ok} images downloaded, {img_fail} image failures"


# =============================================================================
# 2. eBay
# =============================================================================

class Ebay:
    def __init__(self, conn):
        self.conn = conn
        self.client_id = os.environ.get("EBAY_CLIENT_ID")
        self.client_secret = os.environ.get("EBAY_CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            sys.exit("Missing EBAY_CLIENT_ID / EBAY_CLIENT_SECRET in .env")
        host = "api.sandbox.ebay.com" if EBAY_ENV == "sandbox" else "api.ebay.com"
        self.base = f"https://{host}"
        self.token, self.token_expiry = None, 0.0

    def _auth(self) -> dict:
        if not self.token or time.time() > self.token_expiry - 120:
            creds = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
            r = http("POST", f"{self.base}/identity/v1/oauth2/token",
                     headers={"Authorization": f"Basic {creds}",
                              "Content-Type": "application/x-www-form-urlencoded"},
                     data={"grant_type": "client_credentials",
                           "scope": "https://api.ebay.com/oauth/api_scope"})
            if r.status_code != 200:
                sys.exit(f"eBay auth failed ({r.status_code}): {r.text[:300]}\n"
                         "Check: (1) you used the PRODUCTION App ID + Cert ID, not Sandbox or "
                         "Dev ID; (2) the production keyset is enabled — eBay disables it until "
                         "you set up or opt out of Marketplace Account Deletion notifications.")
            j = r.json()
            self.token = j["access_token"]
            self.token_expiry = time.time() + int(j.get("expires_in", 7200))
        return {"Authorization": f"Bearer {self.token}",
                "X-EBAY-C-MARKETPLACE-ID": EBAY_MARKETPLACE}

    def search(self, q: str, offset: int = 0) -> dict:
        r = http("GET", f"{self.base}/buy/browse/v1/item_summary/search",
                 headers=self._auth(),
                 params={"q": q, "category_ids": EBAY_CATEGORY_ID,
                         "limit": EBAY_PAGE_SIZE, "offset": offset})
        count_api_call(self.conn, "ebay_browse")
        if r.status_code != 200:
            log(f"  search failed ({r.status_code}): {r.text[:200]}")
            return {}
        return r.json()

    def calls_left(self) -> int:
        return EBAY_DAILY_LIMIT - api_calls_today(self.conn, "ebay_browse")

    def get_items(self, item_ids: list[str]) -> tuple[dict[str, dict], set[str]]:
        """Look items up one at a time (getItem). The batch getItems call is restricted
        to approved eBay partners, so normal keys can't use it.
        Returns (found, gone): found = {item_id: item}; gone = ids eBay says no longer exist.
        Ids in neither were not checked (budget ran out or an error) -> try again tomorrow."""
        found, gone = {}, set()
        for n, iid in enumerate(item_ids):
            if self.calls_left() <= 0:
                log(f"  eBay daily budget used up; {len(item_ids) - n} lookups left for tomorrow")
                break
            r = http("GET", f"{self.base}/buy/browse/v1/item/{quote(iid, safe='')}",
                     headers=self._auth(), retries=2)
            count_api_call(self.conn, "ebay_browse")
            if r.status_code == 200:
                found[iid] = r.json()
            elif r.status_code in (404, 410):
                gone.add(iid)
            elif r.status_code == 400 and "11001" in r.text:   # eBay "item not found / ended"
                gone.add(iid)
            else:
                log(f"  getItem {iid} failed ({r.status_code}): {r.text[:150]}")
            if n % 50 == 49:
                self.conn.commit()
        self.conn.commit()
        return found, gone


# ---- title parsing ----------------------------------------------------------

GRADE_RE = re.compile(
    r"\b(PSA|BGS|CGC|SGC|TAG|ACE|BECKETT)\s*(?:GEM\s*-?\s*MI?N?T\s*|GEM\s*MT\s*|MINT\s*|PRISTINE\s*)?"
    r"(10|9\.5|[1-9](?:\.5)?)\b", re.I)
CERT_RE = re.compile(r"(?:cert(?:ification)?\s*(?:#|no\.?|number)?\s*:?\s*#?\s*)(\d{7,10})", re.I)
JAPANESE_RE = re.compile(r"\b(japanese|japan|jpn|jp)\b", re.I)
LOT_RE = re.compile(r"\b(lot|bundle|set of|collection|x\d+|\d+x)\b", re.I)


def parse_title(title: str, card: sqlite3.Row) -> dict:
    t = title or ""
    g = GRADE_RE.search(t)
    c = CERT_RE.search(t)
    num, tot = card["number"], card["printed_total"]
    has_number = bool(re.search(rf"(?<!\d)0*{re.escape(num)}\s*/\s*0*{tot}(?!\d)", t))
    return {
        "is_graded": int(bool(g)),
        "grader": g.group(1).upper().replace("BECKETT", "BGS") if g else None,
        "grade": g.group(2) if g else None,
        "cert_number": c.group(1) if c else None,
        "match_quality": "number" if has_number else "name_only",
        "is_japanese": int(bool(JAPANESE_RE.search(t))),
        "is_lot": int(bool(LOT_RE.search(t))),
        "is_junk": any(w in t.lower() for w in JUNK_WORDS),
    }


def money(obj) -> float | None:
    try:
        return float(obj["value"]) if obj else None
    except (KeyError, TypeError, ValueError):
        return None


def big_photo(url: str) -> str:
    return re.sub(r"s-l\d+", PHOTO_SIZE, url)


def aspects_to_dict(item: dict) -> dict:
    return {a.get("name"): a.get("value") for a in item.get("localizedAspects", []) or []}


# ---- photo download ---------------------------------------------------------

def download_photos(conn, jobs: list[tuple[str, int, str]]) -> int:
    """jobs = [(item_id, idx, url)]. Downloads in parallel, records in DB."""
    if not jobs:
        return 0

    def fetch(job):
        item_id, idx, url = job
        safe = item_id.replace("|", "_")
        path = LISTING_IMG_DIR / safe / f"{idx}.jpg"
        if path.exists():
            return job, path
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200 and r.content:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                return job, path
        except requests.RequestException:
            pass
        return job, None

    ok = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (item_id, idx, url), path in pool.map(fetch, jobs):
            if path:
                ok += 1
                conn.execute("INSERT OR REPLACE INTO photos VALUES (?,?,?,?)",
                             (item_id, idx, url, str(path.relative_to(DATA_DIR))))
    conn.execute("""UPDATE listings SET n_photos =
                    (SELECT COUNT(*) FROM photos p WHERE p.item_id = listings.item_id)""")
    conn.commit()
    return ok


# ---- snapshot ---------------------------------------------------------------

def save_summary(conn, it: dict, card, parsed: dict) -> bool:
    """Insert/update one listing + today's snapshot. Returns True if new listing."""
    item_id = it["itemId"]
    is_new = conn.execute("SELECT 1 FROM listings WHERE item_id=?", (item_id,)).fetchone() is None
    price = money(it.get("price"))
    ship = None
    if it.get("shippingOptions"):
        ship = money(it["shippingOptions"][0].get("shippingCost"))
    seller = it.get("seller") or {}
    loc = it.get("itemLocation") or {}
    now, d = now_utc(), today()

    if is_new:
        conn.execute("""
            INSERT INTO listings (item_id, legacy_item_id, card_id, title, url, match_quality,
                is_lot, is_japanese, condition, condition_id, is_graded, grader, grade,
                cert_number, buying_options, seller, seller_feedback_pct, seller_feedback_score,
                item_location, created_date, end_date, first_seen, last_seen, status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'active')""",
            (item_id, it.get("legacyItemId"), card["card_id"], it.get("title"),
             it.get("itemWebUrl"), parsed["match_quality"], parsed["is_lot"],
             parsed["is_japanese"], it.get("condition"), it.get("conditionId"),
             parsed["is_graded"], parsed["grader"], parsed["grade"], parsed["cert_number"],
             ",".join(it.get("buyingOptions", [])), seller.get("username"),
             seller.get("feedbackPercentage"), seller.get("feedbackScore"),
             f"{loc.get('country', '')} {loc.get('postalCode', '')}".strip(),
             it.get("itemCreationDate"), it.get("itemEndDate"), now, now))
    else:
        conn.execute("""UPDATE listings SET last_seen=?, title=?, end_date=COALESCE(?, end_date),
                        status='active' WHERE item_id=?""",
                     (now, it.get("title"), it.get("itemEndDate"), item_id))

    conn.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?,?,?,?)",
                 (item_id, d, price, (it.get("price") or {}).get("currency"),
                  money(it.get("currentBidPrice")), it.get("bidCount"), ship))
    return is_new


def apply_item_details(conn, item_id: str, item: dict) -> None:
    """Fill cert / grade from item specifics (more reliable than the title)."""
    asp = aspects_to_dict(item)
    cert = asp.get("Certification Number") or asp.get("Cert Number")
    grade = asp.get("Grade")
    grader = asp.get("Professional Grader")
    if grader:
        # e.g. "Professional Sports Authenticator (PSA)" -> "PSA"
        m = re.search(r"\((\w+)\)", grader)
        names = {"PROFESSIONAL SPORTS": "PSA", "BECKETT": "BGS", "CERTIFIED GUARANTY": "CGC",
                 "SPORTSCARD GUARANTY": "SGC"}
        upper = grader.upper()
        grader = (m.group(1).upper() if m else
                  next((v for k, v in names.items() if k in upper), upper.split()[0]))
    cert = re.sub(r"\D", "", cert) if cert else None
    conn.execute("""UPDATE listings SET details_fetched=1, aspects_json=?,
                    cert_number=COALESCE(?, cert_number),
                    grade=COALESCE(?, grade), grader=COALESCE(?, grader),
                    is_graded=CASE WHEN ? IS NOT NULL OR ? IS NOT NULL THEN 1 ELSE is_graded END
                    WHERE item_id=?""",
                 (json.dumps(asp), cert or None, grade, grader, cert or None, grade, item_id))


def record_outcome(conn, item_id: str, item: dict | None) -> str:
    """Decide what happened to a listing that dropped out of search results."""
    now = now_utc()
    if item is None:
        # eBay no longer returns it. Use what we saw last time.
        last = conn.execute("""SELECT price, currency, current_bid, bid_count FROM snapshots
                               WHERE item_id=? ORDER BY snap_date DESC LIMIT 1""",
                            (item_id,)).fetchone()
        lst = conn.execute("SELECT buying_options, end_date FROM listings WHERE item_id=?",
                           (item_id,)).fetchone()
        is_auction = "AUCTION" in (lst["buying_options"] or "")
        bids = last["bid_count"] if last else None
        if is_auction and (bids or 0) > 0 and lst["end_date"] and lst["end_date"] <= now:
            # Auction ran out with bids -> almost certainly sold. Price is the last bid we
            # saw, so it's a LOWER BOUND on the real final price.
            outcome = "sold_est"
            price = last["current_bid"] or last["price"]
        else:
            outcome = "unknown"     # fixed-price listing vanished: sold OR seller ended it
            price = last["price"] if last else None
        conn.execute("""UPDATE listings SET status='unavailable', outcome=?,
                        final_price=?, final_currency=?, final_bid_count=?, outcome_checked=?
                        WHERE item_id=?""",
                     (outcome, price, last["currency"] if last else None, bids, now, item_id))
        return outcome

    avail = (item.get("estimatedAvailabilities") or [{}])[0]
    status_flag = avail.get("estimatedAvailabilityStatus")     # IN_STOCK / LIMITED_STOCK / OUT_OF_STOCK
    sold_qty = avail.get("estimatedSoldQuantity")
    end = item.get("itemEndDate")
    ended = status_flag == "OUT_OF_STOCK" or (end is not None and end < now)
    if not ended:
        # Still live, just fell outside our search pages today.
        conn.execute("UPDATE listings SET last_seen=?, outcome_checked=? WHERE item_id=?",
                     (now, now, item_id))
        return "still_active"

    is_auction = "AUCTION" in (item.get("buyingOptions") or [])
    bids = item.get("bidCount")
    if is_auction:
        outcome = "sold" if (bids or 0) > 0 else "unsold"    # reserve not met is invisible to us
        price = money(item.get("currentBidPrice")) or money(item.get("price"))
    else:
        outcome = "sold" if (sold_qty or 0) > 0 or status_flag == "OUT_OF_STOCK" else "unsold"
        price = money(item.get("price"))
    conn.execute("""UPDATE listings SET status='ended', outcome=?, final_price=?, final_currency=?,
                    final_bid_count=?, sold_quantity=?, outcome_checked=? WHERE item_id=?""",
                 (outcome, price, (item.get("price") or {}).get("currency"), bids, sold_qty,
                  now, item_id))
    return outcome


def cmd_snapshot(conn, card_filter: str | None = None, photos: bool = DOWNLOAD_PHOTOS) -> str:
    ebay = Ebay(conn)
    cards = conn.execute("SELECT * FROM cards ORDER BY set_id, CAST(number AS INT)").fetchall()
    if card_filter:
        cards = [c for c in cards if c["card_id"] == card_filter]
    if not cards:
        sys.exit("No cards in the database. Run:  python collect_data.py cards")

    run_start = now_utc()
    seen, new_ids, skipped = set(), [], 0
    photo_jobs: list[tuple[str, int, str]] = []

    for n, card in enumerate(cards, 1):
        q = card["search_query"]
        found = 0
        for page in range(EBAY_MAX_PAGES_PER_CARD):
            res = ebay.search(q, offset=page * EBAY_PAGE_SIZE)
            items = res.get("itemSummaries", [])
            for it in items:
                parsed = parse_title(it.get("title", ""), card)
                if parsed["is_junk"] or it["itemId"] in seen:
                    skipped += 1
                    continue
                seen.add(it["itemId"])
                found += 1
                if save_summary(conn, it, card, parsed):
                    new_ids.append(it["itemId"])
                    if photos:
                        urls = [(it.get("image") or {}).get("imageUrl")]
                        urls += [a.get("imageUrl") for a in it.get("additionalImages", []) or []]
                        urls = [big_photo(u) for u in urls if u][:MAX_PHOTOS_PER_LISTING]
                        photo_jobs += [(it["itemId"], i, u) for i, u in enumerate(urls)]
            if res.get("total", 0) <= (page + 1) * EBAY_PAGE_SIZE or not items:
                break
        conn.commit()
        log(f"[{n}/{len(cards)}] {q}: {found} listings")

    card_clause = "AND card_id = ?" if card_filter else ""
    card_args = (card_filter,) if card_filter else ()

    # 1) Listings we had before that didn't show up today -> what happened? (time-sensitive,
    #    so this gets the API budget first)
    dropped = [r["item_id"] for r in conn.execute(
        f"""SELECT item_id FROM listings WHERE status='active' AND last_seen < ? {card_clause}
            ORDER BY last_seen""", (run_start, *card_args))]
    outcomes: dict[str, int] = {}
    if dropped:
        log(f"Checking {len(dropped)} listings that dropped out of search...")
        found_items, gone_ids = ebay.get_items(dropped)
        for iid in dropped:
            if iid in found_items or iid in gone_ids:
                o = record_outcome(conn, iid, found_items.get(iid))
                outcomes[o] = outcomes.get(o, 0) + 1
        conn.commit()

    # 2) Item specifics (cert number, grader, grade) for graded listings, newest first.
    #    Whatever doesn't fit in today's budget is picked up on later days.
    todo = [r["item_id"] for r in conn.execute(
        f"""SELECT item_id FROM listings WHERE details_fetched=0 AND is_graded=1
            AND status='active' {card_clause} ORDER BY first_seen DESC LIMIT ?""",
        (*card_args, max(0, ebay.calls_left())))]
    if todo:
        log(f"Fetching item specifics for {len(todo)} graded listings...")
        details, _ = ebay.get_items(todo)
        for iid, item in details.items():
            apply_item_details(conn, iid, item)
        conn.commit()

    # Queue PSA certs
    conn.execute("""INSERT OR IGNORE INTO psa_certs (cert_number, item_id, status)
                    SELECT cert_number, item_id, 'pending' FROM listings
                    WHERE grader='PSA' AND cert_number IS NOT NULL""")
    conn.commit()

    n_photos = 0
    if photo_jobs:
        log(f"Downloading {len(photo_jobs)} photos for {len(new_ids)} new listings...")
        n_photos = download_photos(conn, photo_jobs)

    return (f"{len(seen)} listings seen ({len(new_ids)} new, {skipped} skipped as junk/dupes), "
            f"{n_photos} photos, outcomes: {outcomes or 'none'}, "
            f"eBay calls today: {api_calls_today(conn, 'ebay_browse')}")


# =============================================================================
# 3. PSA cert lookups
# =============================================================================

def add_certs(conn, certs: list[str]) -> list[str]:
    """Queue cert numbers typed in by hand (e.g. slabs you own, or ones copied off eBay)."""
    clean = []
    for c in certs:
        c = re.sub(r"\D", "", c)
        if not c:
            continue
        clean.append(c)
        conn.execute("INSERT OR IGNORE INTO psa_certs (cert_number, status) VALUES (?, 'pending')", (c,))
        conn.execute("""UPDATE psa_certs SET status='pending'
                        WHERE cert_number=? AND status IN ('error','invalid')""", (c,))
    conn.commit()
    return clean


def cmd_psa(conn, limit: int = PSA_DAILY_LIMIT, manual: list[str] | None = None) -> str:
    token = os.environ.get("PSA_API_TOKEN")
    if not token:
        return "skipped (no PSA_API_TOKEN in .env)"
    if manual:
        add_certs(conn, manual)
    remaining = max(0, min(limit, PSA_DAILY_LIMIT) - api_calls_today(conn, "psa"))
    # Hand-entered certs (no item_id) go first, then ones found on eBay.
    pending = conn.execute("""SELECT cert_number FROM psa_certs WHERE status IN ('pending','error')
                              ORDER BY item_id IS NOT NULL, cert_number LIMIT ?""",
                           (remaining,)).fetchall()
    if not pending:
        return f"nothing to look up (budget left today: {remaining})"

    done = {"found": 0, "not_found": 0, "invalid": 0, "error": 0}
    errors_in_a_row = 0
    for row in pending:
        cert = row["cert_number"]
        # retries=1: every retry would count against PSA's 100/day limit
        r = http("GET", f"https://api.psacard.com/publicapi/cert/GetByCertNumber/{cert}",
                 headers={"Authorization": f"bearer {token}"}, retries=1)
        count_api_call(conn, "psa")
        if r.status_code == 403:
            # Token was read fine, but PSA hasn't enabled API access for this account.
            conn.commit()
            return (f"PSA refused access (403): {r.text[:200]} — the token works, but PSA hasn't "
                    "approved this account for the API. Certs stay queued until it is.")
        if r.status_code == 401 or (r.status_code == 500 and sum(done.values()) == 0):
            # PSA's docs: a 500 "usually indicates invalid credentials"
            conn.commit()
            return (f"PSA returned {r.status_code} on the first lookup — the token is probably "
                    "wrong or expired. Re-copy it into .env (or click Generate Token again). "
                    f"Response: {r.text[:200]}")
        if r.status_code == 429:
            log("PSA daily limit reached.")
            break
        status, c = "error", {}
        if r.status_code == 200:
            try:
                j = r.json() or {}
            except ValueError:
                j = {}
            c = j.get("PSACert") or {}
            if c:
                status = "found"
            elif j.get("IsValidRequest") is False:      # e.g. "Invalid CertNo"
                status = "invalid"
            else:                                       # "No data found"
                status = "not_found"
        elif r.status_code in (204, 404):
            status = "not_found"
        errors_in_a_row = errors_in_a_row + 1 if status == "error" else 0
        done[status] += 1
        if manual and cert in manual:
            log(f"  cert {cert}: {status}"
                + (f" — {c.get('Year')} {c.get('Brand')} {c.get('Subject')} #{c.get('CardNumber')}, "
                   f"{c.get('CardGrade')}" if c else f" ({r.text[:120]})"))
        conn.execute("""UPDATE psa_certs SET status=?, card_grade=?, grade_description=?, subject=?,
                        card_number=?, year=?, brand=?, variety=?, total_population=?,
                        population_higher=?, raw_json=?, looked_up_at=? WHERE cert_number=?""",
                     (status, c.get("CardGrade"), c.get("GradeDescription"), c.get("Subject"),
                      c.get("CardNumber"), c.get("Year"), c.get("Brand"), c.get("Variety"),
                      c.get("TotalPopulation"), c.get("PopulationHigher"),
                      r.text[:5000], now_utc(), cert))
        conn.commit()
        if errors_in_a_row >= 3:
            log("PSA: 3 errors in a row, stopping for today to save the daily budget.")
            break
        time.sleep(0.5)
    left = conn.execute("SELECT COUNT(*) FROM psa_certs WHERE status='pending'").fetchone()[0]
    return f"{done}, still pending: {left}"


# =============================================================================
# 4. Raw TCGplayer prices (pokemontcg.io)
# =============================================================================

def cmd_prices(conn) -> str:
    headers = {}
    if os.environ.get("POKEMONTCG_API_KEY"):
        headers["X-Api-Key"] = os.environ["POKEMONTCG_API_KEY"]
    rarity_q = " OR ".join(f'rarity:"{r}"' for r in RARITIES)
    d, saved, failed = today(), 0, []

    def save(c: dict) -> int:
        n = 0
        tp = c.get("tcgplayer") or {}
        for variant, p in (tp.get("prices") or {}).items():
            conn.execute("INSERT OR REPLACE INTO raw_prices VALUES (?,?,?,?,?,?,?,?)",
                         (c["id"], d, variant, p.get("low"), p.get("mid"), p.get("high"),
                          p.get("market"), tp.get("updatedAt")))
            n += 1
        return n

    for set_id in SETS:
        # Fast path: one request for the whole set.
        try:
            r = http("GET", f"{POKEMONTCG_API}/cards", headers=headers, timeout=60,
                     params={"q": f"set.id:{set_id} ({rarity_q})", "pageSize": 250})
            r.raise_for_status()
            for c in r.json().get("data", []):
                saved += save(c)
            conn.commit()
            continue
        except Exception as e:
            log(f"  set request for {set_id} failed ({e.__class__.__name__}), "
                f"trying card by card...")
        # Slow path: pokemontcg.io's search endpoint is flaky; single-card requests
        # are lighter and usually still work.
        rows = conn.execute("SELECT card_id FROM cards WHERE set_id=?", (set_id,)).fetchall()
        fails_in_a_row = 0
        for i, row in enumerate(rows):
            if fails_in_a_row >= 3:
                # Server is down, not just one bad card. Skip the rest; try again tomorrow.
                log(f"  price server looks down, skipping the rest of {set_id}")
                failed += [x["card_id"] for x in rows[i:]]
                break
            try:
                r = http("GET", f"{POKEMONTCG_API}/cards/{row['card_id']}",
                         headers=headers, timeout=30, retries=2)
                r.raise_for_status()
                saved += save(r.json().get("data") or {})
                fails_in_a_row = 0
            except Exception:
                failed.append(row["card_id"])
                fails_in_a_row += 1
            time.sleep(0.3)
        conn.commit()
    msg = f"{saved} price rows saved for {d}"
    if failed:
        msg += f", {len(failed)} cards failed ({', '.join(failed[:5])}{'...' if len(failed) > 5 else ''})"
    return msg


# =============================================================================
# 5. Status / export
# =============================================================================

def cmd_status(conn) -> str:
    def q(table: str, where: str = "1=1", what: str = "COUNT(*)"):
        return conn.execute(f"SELECT {what} FROM {table} WHERE {where}").fetchone()[0]

    lines = [
        f"Cards:              {q('cards')}",
        f"Listings total:     {q('listings')}",
        "  active:           %d" % q("listings", "status='active'"),
        "  ended - sold:     %d" % q("listings", "outcome='sold'"),
        "  ended - sold est: %d  (auction ended with bids; price = last bid seen)"
        % q("listings", "outcome='sold_est'"),
        "  ended - unsold:   %d" % q("listings", "outcome='unsold'"),
        "  ended - unknown:  %d" % q("listings", "outcome='unknown'"),
        "  graded:           %d" % q("listings", "is_graded=1"),
        "  raw:              %d" % q("listings", "is_graded=0"),
        "  exact # match:    %d" % q("listings", "match_quality='number'"),
        "Daily snapshots:    %d over %d day(s)" % (
            q("snapshots"), q("snapshots", what="COUNT(DISTINCT snap_date)")),
        "Listing photos:     %d" % q("photos"),
        "PSA certs:          %d (%d looked up)" % (q("psa_certs"), q("psa_certs", "status='found'")),
        "Raw price rows:     %d" % q("raw_prices"),
        f"API calls today:    eBay {api_calls_today(conn, 'ebay_browse')}, "
        f"PSA {api_calls_today(conn, 'psa')}",
        "",
        "Graded listings by grade (PSA):",
    ]
    for r in conn.execute("""SELECT grade, COUNT(*) n FROM listings WHERE grader='PSA'
                             GROUP BY grade ORDER BY CAST(grade AS REAL) DESC"""):
        lines.append(f"  PSA {r['grade']}: {r['n']}")
    return "\n".join(lines)


def export_table(conn, table: str, path: Path) -> None:
    cur = conn.execute(f"SELECT * FROM {table}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([d[0] for d in cur.description])
        w.writerows(cur)


def cmd_export(conn) -> str:
    tables = ["cards", "listings", "snapshots", "photos", "psa_certs", "raw_prices"]
    for t in tables:
        export_table(conn, t, EXPORT_DIR / f"{t}.csv")
    return f"Exported {len(tables)} tables to {EXPORT_DIR}"


# =============================================================================
# 6. macOS daily schedule (launchd)
# =============================================================================

LAUNCHD_LABEL = "edu.nyu.cardgrading.daily"


def cmd_schedule(at: str) -> str:
    """Install a launchd job that runs `daily` every day at HH:MM.
    launchd (unlike cron) runs a missed job when the Mac wakes from sleep."""
    import plistlib
    import subprocess
    if sys.platform != "darwin":
        sys.exit("`schedule` is for macOS. On Windows use Task Scheduler; on Linux use cron.")
    hh, mm = (int(x) for x in at.split(":"))
    script = Path(__file__).resolve()
    home = Path.home()
    for protected in ("Documents", "Desktop", "Downloads", "Library/Mobile Documents"):
        if str(script).startswith(str(home / protected)):
            log(f"WARNING: this script is inside ~/{protected}. macOS blocks background jobs "
                f"from reading that folder, so the scheduled run may fail silently. Move the "
                f"project to e.g. ~/card-grading and run `schedule` again.")
    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    plist_path = home / "Library/LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plist_path, "wb") as f:
        plistlib.dump({
            "Label": LAUNCHD_LABEL,
            "ProgramArguments": [sys.executable, str(script), "daily"],
            "WorkingDirectory": str(script.parent),
            "StartCalendarInterval": {"Hour": hh, "Minute": mm},
            "StandardOutPath": str(log_dir / "daily.log"),
            "StandardErrorPath": str(log_dir / "daily.log"),
            "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
        }, f)
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", domain, str(plist_path)], capture_output=True)
    res = subprocess.run(["launchctl", "bootstrap", domain, str(plist_path)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"launchctl failed: {res.stderr.strip()}")
    return (f"Scheduled `daily` at {hh:02d}:{mm:02d} every day using {sys.executable}. "
            f"Log: {log_dir / 'daily.log'}. Run it right now with:  "
            f"launchctl kickstart {domain}/{LAUNCHD_LABEL}")


def cmd_unschedule() -> str:
    import subprocess
    plist_path = Path.home() / "Library/LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(plist_path)],
                   capture_output=True)
    plist_path.unlink(missing_ok=True)
    return "Daily schedule removed."


def has_ebay_keys() -> bool:
    return bool(os.environ.get("EBAY_CLIENT_ID") and os.environ.get("EBAY_CLIENT_SECRET"))


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    load_env()
    p = argparse.ArgumentParser(description="Pokémon card data collector")
    p.add_argument("command", choices=["cards", "snapshot", "psa", "prices", "daily",
                                       "status", "export", "schedule", "unschedule"])
    p.add_argument("--card", help="only this card_id (e.g. sv3pt5-199) — handy for testing")
    p.add_argument("--no-photos", action="store_true", help="skip listing photo downloads")
    p.add_argument("--psa-limit", type=int, default=PSA_DAILY_LIMIT)
    p.add_argument("--cert", nargs="+", default=[],
                   help="PSA cert number(s) to look up by hand, e.g. --cert 12345678 87654321")
    p.add_argument("--at", default="09:00", help="time for `schedule`, 24h HH:MM (default 09:00)")
    a = p.parse_args()

    if a.command == "schedule":
        log(cmd_schedule(a.at))
        return
    if a.command == "unschedule":
        log(cmd_unschedule())
        return

    conn = db()
    started = now_utc()
    photos = DOWNLOAD_PHOTOS and not a.no_photos

    if a.command == "cards":
        summary = cmd_cards(conn)
    elif a.command == "snapshot":
        summary = cmd_snapshot(conn, a.card, photos)
    elif a.command == "psa":
        summary = cmd_psa(conn, a.psa_limit, manual=add_certs(conn, a.cert))
    elif a.command == "prices":
        summary = cmd_prices(conn)
    elif a.command == "daily":
        if conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0] == 0:
            log("No cards yet — downloading the card list first.")
            log("cards: " + cmd_cards(conn))
        ebay = (cmd_snapshot(conn, a.card, photos) if has_ebay_keys()
                else "skipped (no eBay keys in .env yet)")
        summary = " | ".join([
            "eBay: " + ebay,
            "prices: " + cmd_prices(conn),
            "PSA: " + cmd_psa(conn, a.psa_limit),
        ])
    elif a.command == "status":
        print(cmd_status(conn))
        return
    else:
        summary = cmd_export(conn)

    conn.execute("INSERT INTO runs (command, started, finished, summary) VALUES (?,?,?,?)",
                 (a.command, started, now_utc(), summary))
    conn.commit()
    log("DONE: " + summary)


if __name__ == "__main__":
    main()
