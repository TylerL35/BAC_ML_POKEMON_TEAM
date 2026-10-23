# Master Plan — Card Condition & Arbitrage Project

**Status:** Iteration 1 (data acquisition foundation) — approved scope, pre-build
**Last updated:** 2026-10-23
**This is the only document you need.** Four earlier planning documents, plus the adapter
notes, the schema spike and the GUI guide, have all been merged here and deleted. Nothing else
in the repo is prose.

**Reading order for a newcomer**

| If you want to… | Read |
|---|---|
| understand the project and the demo | §0–§2, then §5–§6 |
| run it | §23 (quick start) |
| know why something is the way it is | §3 (decisions) and §19 (what we changed our minds about) |
| extend or debug a source | §4, §7, §25–§26 |
| understand the data | §8–§9 |
| know what happens after the demo | §17, §21, §22 |

The originals are recoverable from git history (`ed29748`) if ever needed.

---

## 0. TL;DR

This iteration builds **only the data acquisition layer**: a GUI-driven, source-agnostic scraper that ingests card catalog data, eBay listings, listing images, price snapshots, and sold comps — into plain files on disk, with no database, no CV model, and no QC gate.

**Demo target:** the **6 Hyper Rare cards of Scarlet & Violet base set (sv01)**.

**Demo success:** you can pick a card scope in a GUI, dry-run a job, watch it scrape, re-run it safely, and open the resulting JSONL/CSV files in an editor.

Everything downstream — image quality gating, normalization, identity matching, PSA labeling, and the condition → pricing → decision models — is explicitly **out of scope** and designed for but not built.

---

## 1. Where this sits in the project

The full project has three models:

1. **Condition model** — continuous, granular score from card photos (centering, edges, corners, surface, other damage).
2. **Pricing model** — fair market value + expected liquidation time, conditioned on the condition score and (when present) the PSA grade.
3. **Decision model** — is this listing a profitable arbitrage after fees, shipping, and grading costs.

Three research questions drive it:

- **RQ1:** Can a granular, self-administered condition scale detect value differences that discrete PSA grades hide?
- **RQ2:** How accurately can condition be estimated from seller-provided listing photos, given lighting/angle/quality variance?
- **RQ3:** Can condition estimates + live prices identify mispricings profitable after all costs?

**Iteration 1 answers none of these.** It builds the substrate they all need and nothing more. This document is deliberately not a model plan.

**Why PSA grade is a first-class variable:** condition is a direct contributor to eBay sale price, but a PSA label is an *independent* confounding variable — grading can raise or lower value in ways unrelated to the card's true continuous condition. The pricing model therefore needs both signals, not one as a proxy for the other. That is why the schema reserves grade/cert fields even though this iteration makes no PSA calls.

---

## 2. Charter for iteration 1

### In scope

| Area | In |
|---|---|
| Card catalog | Full sv01 roster pulled from tcgdex with per-card rarity normalization |
| Target selection | Saved query in the GUI that produces a card list |
| Discovery | sold-comps `sold=false` searches driven by the target list |
| Enrichment | Item details for first-sight items: gallery images, item specifics, cert numbers |
| Images | Download all gallery images, content-hash named |
| Snapshots | Price/disappearance history from repeated discovery sweeps |
| Sold comps | sold-comps.com free tier, schema-validation volume only |
| GUI | 5 screens (Sources, Target cards, Job builder + dry run, Run monitor, Data browser) |
| Worker | Separate background process, file-backed job queue |
| Storage | Append-only JSONL as source of truth, CSV materialized for human reading |
| Budgeting | Per-source call ledger, dry-run estimates, hard caps |

### Out of scope (deliberately)

- **No QC gate.** Every image is ingested and kept; nothing is passed/failed. Derived metrics are still recorded (see §11).
- **No image normalization / warp / corner detection.**
- **No DINOv2 embeddings, no FAISS index, no identity matching.**
- **No PSA API calls.** Cert numbers are captured into a queue only.
- **No labeling UI, no rubric, no YOLO/PatchCore.**
- **No pricing model, no decision model.**
- **No database.** No SQLite, no DuckDB, no Postgres.
- **No eBay Browse API.** Dropped entirely (D20). Every eBay-derived field comes from sold-comps.
- **No hosted storage.** No R2/S3, no logins, no schedules UI.
- **No tcgplayer scraping.** Source dropped; card data comes from tcgdex.
- **No eBay sold-page scraping.** Sold data comes from sold-comps.com only.

### Definition of done

1. `Sources` screen lists 3 adapters with connection status and a working "Test connection".
2. `Target cards` screen resolves the saved query `set=sv01 AND rarity IN (Hyper rare)` → **6 cards**, visible and editable.
3. `cards.jsonl` contains all **93** sv01 rare-or-better cards with locally normalized rarity, each verified via per-card detail fetch.
4. Job builder dry-run returns a call estimate and refuses a job that would exceed remaining budget.
5. Discovery runs on schedule; first-sight enrichment downloads every gallery image named by content hash.
6. `snapshots.jsonl` records price changes and disappearances at the configured cadence.
7. All **18** `(card, bucket)` comp pairs (6 cards × 3 buckets) have been fetched at least once inside the free tier.
8. `psa_queue.jsonl` holds every cert number found in titles or item specifics; **zero** PSA calls made.
9. `api_calls.jsonl` reconciles against the providers' own usage counts.
10. Running discovery twice in a row produces **zero** duplicate rows (idempotency proven, not assumed).
11. Each adapter has a README documenting fields, limits, and known quirks.

---

## 3. Decisions log

Every decision made during planning, with the reasoning, so it can be revisited rather than rediscovered.

| # | Decision | Choice | Why | Revisit when |
|---|---|---|---|---|
| D1 | Iteration shape | Thin vertical slice + clock-bound collectors running from week 1 | Listing snapshots need 2+ weeks of history and cannot be bought later | — |
| D2 | Demo card scope | 6 Hyper Rare cards from sv01 | 18 comp pairs fits inside the 100/mo free tier with room to re-test | Free-tier comps prove viable/inviable |
| D3 | Catalog scope | Full sv01 roster (258 cards) ingested; targeting is a saved query | Selection must be data, not code; scaling = changing a filter | Moving to full S&V era |
| D4 | Card data source | tcgdex | Free, no scraping, clean scans, stable | — |
| D5 | tcgplayer | Dropped entirely | tcgdex already provides official scans; no scraping risk | If per-condition prices become necessary |
| D6 | Pricing basis | eBay sold listings (via sold-comps.com) | eBay is the resale venue; other marketplaces misprice relative to it | — |
| D7 | tcgdex TCGplayer prices | **Not used as a signal** | Model should beat and be more applicable than TCGplayer prices | Never for pricing; possibly for QA only |
| D8 | Sold data acquisition | sold-comps.com free tier first; paid tier only if the demo proves viable | 100 requests validates the schema at $0 | Demo viable → buy $9 tier |
| D9 | eBay sold-page scraping | Deferred, isolated | Fragile, ToS-violating, breaks often; must never touch stable code | If comps coverage is inadequate |
| D10 | PSA | Capture certs, make no calls | Cert lookup is approval-gated; certs never expire, so backfilling later costs nothing | After iteration 1, at 100/day |
| D11 | Grade bucketing | `condition` field first (`Graded - PSA 10`), title regex as cross-check → `PSA 9` / `PSA 10` / `raw-NM` / `unknown` | eBay encodes grade in `condition`; title is a fallback, not the primary source. Titles also say "PSA 10 candidate" on raw cards | When `unknown` exceeds ~20% |
| D12 | QC gate | **None** in the demo | Faster to demo; metrics recorded so gating can be retro-tuned without re-download | Iteration 2 |
| D13 | Storage engine | **None.** Append-only JSONL + CSV | No DB commitment until querying hurts; CSV is inspectable | When the GUI needs real queries |
| D14 | Nested data | Long-format `item_specifics` entity | eBay key names are inconsistent; a wide table would be shredded | Field-mapping UI |
| D15 | Idempotency | Append-only + dedupe key per entity | Re-runs must be safe; calls are budget-limited | — |
| D16 | GUI framework | Streamlit | All Python, fast, auto-generated forms | When multiple concurrent users need it |
| D17 | Worker | Separate process from day 1 | Closing the tab must not kill a run; retrofitting is a rewrite | — |
| D18 | Golden source of truth | JSONL; CSV is derived | Never overwrite originals | — |
| D19 | Access model | Single user, single worker | Everything local | Hosted phase |
| D20 | **eBay Browse API** | **Dropped** | sold-comps serves active listings (`sold=false`) and item details (`/v1/item`) from the key we already have. Browse needs a separate Buy API license plus a marketplace-deletion endpoint | If 93+ card scale needs 5,000/day |
| D21 | Demo tier | **sold-comps free (100/mo)** | Prove the pipeline on 6 cards at $0; upgrade only if it works | Demo passes; scaling begins |
| D22 | Images on free tier | `s-l1600` thumbnail from the discovery call (1 image/listing, 0 extra calls) | `/v1/item` galleries cost 1 request each — unaffordable at 100/mo | Paid tier |

---

## 4. Data sources

| Source | Provides | Auth | Limit | Status |
|---|---|---|---|---|
| **tcgdex** | Card catalog, rarity, set roster, official scans, per-printing TCGplayer prices (stored, unused) | None | Unpublished; poll politely | ✅ Verified working |
| **sold-comps.com** | Active listings, sold comps, sale dates, item specifics, galleries, `s-l1600` images | `Authorization: Bearer sc_…` | **Free 100/mo** · $9 2,000/mo · 60 rpm | ✅ **Verified — schema detail in §26** |
| **PSA Public API** | Cert → grade, slab images | Approval form | ~100/day reported | ⏸️ Deferred, not needed |

**Dropped:** eBay Browse API (D20), tcgplayer (D5), eBay sold-page scraping (D9).

**One vendor for all eBay-derived data.** That is a deliberate trade: no license applications, no scraping, one quota to track — at the cost of single-vendor risk (see §16).

### Gating risk — resolved

There is no longer an unverified dependency. sold-comps is confirmed working, and tcgdex needs no auth. **Work can start immediately.**

---

## 5. Demo target

### Selection rule

```
set = sv01
AND rarity NOT IN (Common, Uncommon)
```

→ **93 cards** (21 Rare, 12 Double rare, 20 Ultra Rare, 24 Illustration rare, 10 Special illustration rare, 6 Hyper rare).

### Active demo scope

```
set = sv01 AND rarity = Hyper rare
```

→ **6 cards.**

The rule is stored in the `cards` entity as `selection_rule`, and in the GUI as a saved preset. Changing scope from 6 → 93 → 1,290 is a filter edit, never a code change.

### Verified facts (probed 2026-10-23)

- sv01 = Scarlet & Violet base, 258 roster entries (198 official + secrets).
- Per-card truth: Common 105, Uncommon 60, Rare 21, Double rare 12, Ultra Rare 20, Illustration rare 24, Special illustration rare 10, Hyper rare 6.
- **The `?rarity=` filter endpoint under-reports and silently mismatches on casing** (`Ultra Rare` vs `Ultra rare`), returning 82 instead of 93 rare+. **Never use it to build the catalog.**
- S&V era rare+ across 17 sets totals **1,290** — the eventual ceiling, not the demo.

---

## 6. Budget math

### Demo (6 cards, free tier = 100 requests/month)

One call returns ~60 individual sales covering **all** grade buckets present, so comps cost is
per *card*, not per `(card, bucket)` pair.

| Job | Calls/mo |
|---|---|
| Comps — 6 cards × 1, weekly | 24 |
| Discovery — 6 cards × 2 per week | 52 |
| Item details — sampled, one-time (galleries + specifics demo) | 20 |
| Buffer | 4 |
| **Total** | **100** |

| Resource | Limit | Verdict |
|---|---|---|
| sold-comps | 100/mo | ✅ **Fully allocated** |
| PSA | ~100/day | 0 used |
| tcgdex | Unpublished | 258 one-time roster + per-card detail |

**Images cost nothing extra:** every discovery call returns `fullResThumbnailUrl` (`s-l1600`),
so each listing yields one ~1600px photo for free. Back images and full galleries require
`/v1/item` — sampled 20× for the demo, unlimited after the upgrade.

**Cadence consequence:** discovery runs ~2×/week, not 4×/day. Snapshot resolution is therefore
coarse (~3.5 days) during the demo. That is acceptable — the demo proves the mechanism; the
paid tier supplies resolution.

### Scaling headroom

Measured: one request returns ~60 individual sales (the `count` parameter is ignored below the minimum). So cost is per *card query*, not per sale.

| Scope | Cards | Calls for one pass (1/card) | Weekly refresh /mo | Fits free tier? |
|---|---|---|---|---|
| Demo (6 Hyper rares) | 6 | 12 (discovery + comps) | 48 | ✅ |
| sv01 rare+ | 93 | 186 | 744 | ❌ needs $9 tier |
| Full S&V era | 1,290 | 2,580 | 10,320 | ❌ needs paid tier |

**Discovery scales free; comps do not.** Comps is the binding constraint at every size — but it is ~3× cheaper than originally assumed, because each call buys 60 sales rather than one page of aggregates.

---

## 7. Architecture

Four layers, strictly separated so a fragile source can never infect stable code.

```
┌──────────────────────────────────────────────────────────────┐
│ GUI (Streamlit)   Sources · Targets · Job builder · Monitor  │
│                   Data browser                                │
└───────────────────────────┬──────────────────────────────────┘
                            │ enqueue job (append job record)
┌───────────────────────────▼──────────────────────────────────┐
│ WORKER (separate process)  poll queue → run adapter → log     │
└───────────────────────────┬──────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────┐
│ ADAPTERS  tcgdex │ ebay_browse │ soldcomps                    │
│  config schema · auth · limits · field mapping · capabilities │
└───────────────────────────┬──────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────┐
│ STORE  bronze/ raw JSON.gz  ·  silver/ JSONL + CSV            │
└──────────────────────────────────────────────────────────────┘
```

### Adapter contract

Every adapter declares, in one file:

| Field | Purpose |
|---|---|
| `config_schema` | Name, type, default, required → GUI builds the form |
| `auth` | Which env keys; masked inputs; never in job files |
| `limits` | Calls per day/month, min delay → drives budgeting and 429 handling |
| `capabilities` | `search`, `item_details`, `images`, `sold_prices` → controls GUI options |
| `field_map` | Source field → entity field, e.g. `itemSpecifics["Certification Number"]` → `cert_number` |
| `fetch(job) -> Iterator[Records]` | The only place network calls happen |

**Adding a source = adding one file.** No GUI changes, no pipeline changes.

### Swap rule

The sold-comps adapter and a future eBay-sold scraper adapter share **one interface**. If scraping ever happens, it lands behind the same call signature and can be toggled without touching the pipeline.

---

## 8. Storage

### Layout

```
data/
  bronze/
    tcgdex/2026-10-23/sets-sv01.json
    ebay_browse/2026-10-23/search-<jobid>-p0.json.gz
    soldcomps/2026-10-23/card-<id>.json.gz
  silver/
    cards.jsonl
    listings.jsonl
    item_specifics.jsonl
    images.jsonl
    snapshots.jsonl
    comps.jsonl
    psa_queue.jsonl
  tables/              # materialized CSV, regenerated, safe to delete
    cards.csv
    listings.csv
    item_specifics.csv
    images.csv
    snapshots.csv
    comps.csv
    psa_queue.csv
  store/
    images/ab/abc123….jpg     # content hash, 2-char shard
  ops/
    jobs.jsonl
    api_calls.jsonl
    runs.jsonl
  config/
    presets/*.yaml
    adapters/*.yaml
```

### Rules

1. **JSONL is the source of truth.** Append-only. One line per record, nested data intact.
2. **CSV is derived.** `make tables` regenerates `data/tables/` from `silver/`. Never hand-edit, never read it from code.
3. **Bronze is immutable.** Raw responses are gzipped and kept forever. Reparsing must never require a re-fetch.
4. **Images are named by content hash**, sharded 2 chars. Dedupe is automatic and free.
5. **Every record carries** `fetched_at`, `source`, `job_id`.
6. **No absolute paths** anywhere. Keys are relative to `data/store/`.
7. **The store is a module, not an import.** All reads/writes go through `store.py` exposing `append(entity, records)` and `read(entity, **filters)`. Swapping JSONL → SQLite → Postgres touches one file.

### Why not a database yet

The demo's total row count is small (order 10⁴) and the only queries are "show me the newest N" and "filter by card / status". Both are linear scans over JSONL. A database would add a migration story before the schema has settled. The `store.py` seam means the switch is a day's work whenever it's earned.

### Why CSV at all

You asked to eyeball the data. CSV in Numbers/Excel is the fastest way to sanity-check 6 cards' worth of listings. It is a *view*, not a store.

---

## 9. Entity schemas

### `cards`
`card_id` (tcgdex id) · `set_id` · `set_name` · `local_id` · `name` · `rarity_raw` · `rarity_norm` · `image_key` · `image_url` · `selection_rule` · `in_scope` · `fetched_at`

> `rarity_norm` is **required**: tcgdex casing is inconsistent (`Ultra Rare`). Normalize to a fixed enum at ingest.

### `listings`
`item_id` · `title` · `price` · `currency` · `shipping` · `seller` · `listing_type` · `card_id` · `match_method` · `match_confidence` · `grader` · `grade` · `grade_bucket` · `cert_number` · `condition_descriptor` · `is_graded` · `image_count` · `first_seen` · `last_seen` · `status` · `source` · `job_id`

### `item_specifics` (long format)
`item_id` · `name` · `value` · `fetched_at`

> Long, not wide. eBay key names are inconsistent (`Card Number` vs `Card #`). The future field-mapping UI resolves these.

### `images`
`item_id` · `position` · `url` · `card_id` · `image_hash` · `image_key` · `width` · `height` · `bytes` · `fetched_at`

> Dedupe key is `(item_id, position)` — the gallery slot — **not** the URL: eBay rotates
> `.jpg`/`.webp` for the same image, so URL keying duplicated one photo per sweep.
> `image_hash` is null until a download stage exists; content dedupe happens there.

> Demo records **no** QC verdict (D12) — but records `sha256`, dimensions, and `phash`, which costs nothing and enables retro-tuning.

### `snapshots`
`item_id` · `card_id` · `seen_at` · `sweep_id` · `status` (`active` / `gone`) · `gone_confidence` · `price` · `shipping` · `total_price` · `currency` · `listing_type` · `grade_bucket` · `bid_count` · `time_left` · `search_returned` · `search_total_results`

> **Why this entity exists:** `listings` dedupes on `item_id`, so a second sweep over the
> same card adds nothing — a price move would silently vanish. `snapshots` is keyed
> `(item_id, seen_at, sweep_id)` so every sweep appends. Without it, stage 8 is impossible.
>
> Disappearance is not proof of sale. `gone_confidence` is `strong` only when the sweep was
> complete (`has_next_page = false`); with ~240 of 337–544 results returned, absence is
> usually `weak` evidence — the item may simply not have been paged in.

### `sales` (stored — one row per individual transaction)
`sale_id` (= eBay itemId) · `card_id` · `grade_raw` · `grade_bucket` · `grader` · `sold_price` · `shipping` · `total_price` · `currency` · `ended_at` · `title` · `condition` · `condition_id` · `buying_format` · `best_offer_accepted` · `bid_count` · `seller` · `seller_feedback` · `seller_positive_pct` · `seller_type` · `item_location` · `epid` · `image_url` · `image_url_hi` · `source` · `fetched_at`

> **Store sales, never aggregates.** Aggregating on ingest would permanently discard `best_offer_accepted`, `ended_at`, seller quality, and the image URLs. `best_offer_accepted = true` means the displayed price is **not** the listed price — a confound the pricing model must see.

### `comps` (derived view over `sales`, regenerable)
`card_id` · `grade_bucket` · `n_sales` · `median` · `p25` · `p75` · `min` · `max` · `window_days` · `unknown_bucket_count` · `best_offer_share` · `last_fetched`

### `psa_queue`
`cert_number` · `item_id` · `found_in` (`title` / `specifics` / `ocr`) · `grade_from_title` · `status` (`pending`) · `queued_at`

> Zero PSA calls this iteration (D10). Backfill later at 100/day.

### `ops/jobs.jsonl`
`job_id` · `created_by` · `adapter` · `config` · `preset_name` · `caps` · `estimated_calls` · `state` (`queued`/`running`/`done`/`failed`/`cancelled`) · `created_at` · `started_at` · `finished_at` · `error`

### `ops/api_calls.jsonl`
`ts` · `adapter` · `endpoint` · `job_id` · `status_code` · `quota_bucket` · `cost`

> The ledger is what makes "budget" real rather than aspirational. The dry-run estimator and the quota meters both read it.

### `ops/runs.jsonl`
`run_id` · `job_id` · `items_seen` · `items_new` · `items_skipped` · `images_saved` · `errors_by_type` · `duration_s`

---

## 10. Pipeline (this iteration only)

The stage numbering is kept from the original nine-stage plan; only the rows marked ✅ run today.

| # | Stage | In demo? | Output |
|---|---|---|---|
| 0 | Catalog | ✅ | `cards.jsonl` per-card detail, normalized rarity |
| 1 | Discovery | ✅ | `listings.jsonl`, `snapshots.jsonl` | sold-comps `sold=false` |
| 2 | Enrichment | ✅ | `images.jsonl`, `item_specifics.jsonl`, `psa_queue.jsonl` | `s-l1600` from discovery; `/v1/item` sampled 20× |
| 3 | Quality gate | ❌ deferred | metrics recorded only |
| 4 | Normalization | ❌ deferred | — |
| 5 | Identity check | ❌ deferred | `match_method = 'title_parse'` placeholder |
| 6 | Labels | ❌ deferred | cert capture only |
| 7 | Comps | ✅ limited | `sales.jsonl`, `comps.jsonl` — 6 calls cover all buckets |
| 8 | Snapshots | ✅ | Every sweep appends; ~2×/week on the free tier |

### Identity without DINOv2

Until FAISS exists, `card_id` comes from parsing set + number out of the title and item specifics (`match_method = 'title_parse'`, with `match_confidence`). This is deliberately weak and will produce some misses — acceptable because a wrong match in the demo is visible in the CSV, whereas a missing matcher would block everything.

### Idempotency

Each entity has a dedupe key: `cards.card_id`, `listings.item_id`, `images.image_hash`, `item_specifics.(item_id,name)`, `snapshots.(item_id,seen_at,sweep_id)`, `comps.(card_id,bucket,last_fetched)`, `psa_queue.cert_number`. Append-only files are read once at startup into a key set; a record whose key exists is skipped and counted, not rewritten.

---

## 11. Image handling in the demo

**No gate** (D12). Every image is downloaded and kept. What is still recorded, because it is free and irreversible to lose:

| Field | Why record it now |
|---|---|
| `sha256` | Content-hash naming and exact-duplicate detection |
| `width`, `height`, `bytes` | Retroactive resolution threshold |
| `phash` | Retroactive stock-photo / duplicate-relist detection, and later train/test dedupe |
| `position` | Front vs back inference |

Deliberately **not** computed yet: Laplacian variance, glare fraction, corner detection, slab detection. Each is iteration 2, and each can be run retroactively over the stored corpus because the originals are kept.

Starting thresholds for iteration 2 (recorded here so they are not re-derived): short side ≥ 800 px; Laplacian variance ≥ 100 on a 1000 px normalized front; glare > 3 % blown pixels inside the card quad; PHash Hamming ≤ 6 ⇒ stock/duplicate; anything uncertain → `needs_manual`, never `fail`. **Flag, never delete.**

---

## 12. GUI

| # | Screen | Demo | Notes |
|---|---|---|---|
| 1 | Sources | ✅ | Adapter list, status light, test connection, quota meters |
| 2 | Target cards | ✅ | Saved query → card list; shows 6 for the demo |
| 3 | Job builder | ✅ | Auto-form from `config_schema`, dry run, call estimate, over-budget block |
| 4 | Field mapping | ❌ | Mappings hardcoded in adapters for now |
| 5 | Schedules | ❌ | Cron + YAML presets |
| 6 | Run monitor | ✅ | Live progress, calls used, items skipped, pause/cancel |
| 7 | Data browser | ✅ | Listings table, thumbnails, raw JSON view |
| 8 | Export | ❌ | `make tables` covers it |
| 9 | Team features | ❌ | Single user |

Usability rules that ship in the demo:
- **Dry run on by default** for every new job.
- **Nothing deletes data.** Jobs only add or flag.
- Job presets are YAML, version-controlled, reproducible.
- Errors are plain language ("sold-comps monthly limit reached, resets Nov 1; 12 pairs queued"), never stack traces.
- The CLI must run every job without the GUI, so the pipeline stays scriptable and testable.

---

## 13. Cadence

| Job | Cadence | Calls |
|---|---|---|
| Catalog build | One-time, re-run on new set release | 258/set |
| Discovery + snapshot | `DISCOVERY_CRON`, default **4×/day** | 24/day |
| Enrichment (first sight) | Triggered by discovery | est. 50–150/day |
| Comps refresh | **weekly** for the 18 demo pairs | 72/mo |
| PSA backfill | disabled | 0 |

**`DISCOVERY_CRON` is TBD** pending the sold-comps decision. 4×/day is the default because at 6 cards the search budget is effectively unlimited; the number becomes meaningful only at 93+ cards, where 2×/day is the ceiling.

Snapshots are collected **from the discovery sweeps themselves** — search results already carry price and title, so no extra item-detail calls are needed. Item-detail budget is spent only on first sight.

---

## 14. Documentation & change management

You asked for changes to be easy to make. That means the docs are part of the deliverable, not an afterthought.

- **This file is the documentation.** There is no `docs/` tree; do not create one.
- **Decisions** go in §3 as a new row, with a "revisit when" trigger. Superseded decisions stay
  in the table, struck through — that trail is the most valuable part for a new reader.
- **Per-source reference** lives in §25–§26. Changing an adapter means updating its section.
- **Schema** lives in §9 and is enforced by `ml_scraper/store.py`; if they disagree, the code is
  wrong or §9 is stale — fix whichever is false, in the same commit.
- **Lessons** go in §28 whenever a bug is found by running something. That table has already
  saved two regressions.
- `config/presets/*.yaml` — jobs are data; a job can be reproduced from a preset alone.
- Every adapter is one file with a declared contract (§7). The measure of a good change is that
  it touches one adapter file and no GUI code.

---

## 15. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Access verified | ✅ **Done** — sold-comps key validated, `/usage` confirms 99/100 |
| M1 | Skeletons | ✅ **Done** — `store.py`, adapter contract, worker loop, job queue, budget ledger; `fake` adapter runs end-to-end |
| M2 | Catalog | ✅ **Done** — 258 sv01 cards stored, rarity distribution matches tcgdex truth (93 rare+), 6 Hyper rares in scope |
| M3 | sold-comps adapter | ✅ **Done** — 1,430 active listings, 1,438 image URLs, 1,192 sales |
| M4 | Idempotency proof | Second discovery run adds zero rows; run monitor shows skipped counts |
| M5 | GUI | ✅ **Done** — 5 screens render, dry run reports estimate vs remaining budget, 4 `AppTest` smoke tests passing |
| M6 | Snapshots | ⏳ **In progress** — 2,984 snapshot rows over 2 sweeps, 162 disappearances, 1 price move caught. Needs elapsed time, not code |
| M7 | Comps | ✅ **Partial** — 6 cards fetched, ledger reconciles with `/usage`; PSA 9/10 samples are n=1–3, too thin for the pricing model |
| M8 | Docs | ⏳ **Partial** — adapter READMEs + spike write-up done; schema doc and decisions log remain |

M0 is the hard gate. Everything else is buildable.

---

## 16. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| M0 is the hard gate. Everything else is buildable. |
| Single vendor for all eBay data | Medium | Adapter contract keeps Browse/swapping a one-file change; free tier means an outage costs little during the demo |
| Coarse snapshot resolution on free tier | Low | ~3.5-day gaps prove the mechanism; paid tier fixes resolution |
| sold-comps returns unusable granularity | High | Prove with ≤20 free calls before designing the comps schema around it |
| No database means slow queries later | Low (demo) / High (scale) | `store.py` seam; switch when a query takes > 1 s or GUI filtering hurts |
| Title parsing mis-assigns `card_id` | Medium | `match_method` + `match_confidence` recorded; visible in CSV; fixed properly by FAISS later |
| Image volume exceeds free storage at scale | Low now / High later | At 250 cards ≈ 60 GB, so hosted storage is paid (~$1–2/mo), not free-tier. Sizing is in §17 |
| Scraper re-runs double-count | Medium | Append-only + dedupe keys + M4 proves it |
| Demo scope creeps into CV work | Medium | §2 out-of-scope list is binding |

---

## 17. Path beyond the demo

| Step | Trigger | Change required |
|---|---|---|
| 6 → 93 cards (sv01 rare+) | Demo complete | Edit `selection_rule` preset |
| Free → $9 comps tier | Free-tier schema proven viable | Buy tier; change adapter limit |
| JSONL → SQLite | GUI filtering feels slow, or row counts pass ~10⁵ | Implement one `Store` backend |
| Add QC gate | Iteration 2 | New stage reading stored originals; no re-scrape needed |
| Add embeddings + FAISS | Iteration 2 | New stage; `match_method` switches `title_parse` → `embedding` |
| PSA backfill | After iteration 1 | Drain `psa_queue` at ≤100/day |
| 93 → 1,290 cards | Comps coverage adequate | Filter change + paid comps tier + reduce cadence to 2×/day |
| Local → hosted (R2 + Postgres) | Second writer, or 24/7 scheduling needed | `STORAGE_URL` / `DATABASE_URL` switch — runbook in §22 |

Sizing ceiling for planning: 250 cards, ~50 k listings, ~200 k images, **~60 GB**. Free tiers will not hold that; budget ~$1–2/mo of object storage.

---

## 18. Open questions

Not blocking; each has a working default.

1. **`DISCOVERY_CRON`** — **2×/week** for the demo, set by the free-tier budget (§6). Upgrades to 2×/day on the paid tier.
2. ~~**Sold-comps data granularity**~~ — **answered:** one row per sale with date, price, shipping, title, seller, and image URLs. Grade is encoded in `condition` (`Graded - PSA 10`), with title as cross-check (§26).
3. ~~**Free vs paid comps tier**~~ — **decided:** free (100/mo) for the 6-card demo; upgrade if the demo passes (D21).
4. **Back images** — require, or accept front-only? Prefer listings with both; record front-only as a flag either way.
5. **Rubric labeling capacity** — ~500 labels × ~1 min ≈ 8–10 h/person. Irrelevant until iteration 2.
6. **Controlled team photo set** — 30–50 cards shot under varied lighting. Strongly recommended (§21); out of scope here.
7. **When `unknown` grade bucket exceeds ~20 %** — trigger point for starting PSA lookups.

---

## 19. Reconciliation with the retired docs

Where the four earlier documents disagreed, and what won. Kept as a decision record; the documents themselves are gone (§ header).

| Topic | earlier plan | earlier storage plan | earlier project brief | earlier training-data note | **This document** |
|---|---|---|---|---|---|
| Database | DuckDB | SQLite + SQLAlchemy + Alembic | unspecified | unspecified | **None. JSONL + CSV** (D13) |
| Card images | tcgdex | unspecified | unspecified | tcgdex | **tcgdex** (D4) |
| Sold data | sold-comps, *explicitly not* scraped | sold-comps adapter | third-party | — | **sold-comps only** (D8, D9) |
| Scope | 150–250 cards, S&V era | — | One Piece or Pokémon (open) | 150–250 cards | **6 Hyper rares sv01** (D2) |
| Grade bucket source | PSA cert lookup | PSA adapter | PSA | PSA cert | **Title regex now, PSA later** (D10, D11) |
| QC gate | Stage 3, mandatory | Data-browser flags | core to RQ2 | flag, never delete | **Deferred, metrics recorded** (D12) |
| Architecture | 9 sequential stages | adapters + jobs + queue | model-centric | — | **Adapters + worker + store; stages are downstream** |
| Storage target | DuckDB → Postgres | SQLite → Postgres + R2 | unspecified | unspecified | **Files now; seam kept** |

The SQLAlchemy/Alembic/hosted design is **not discarded** — it is the documented Phase 2, preserved as the migration runbook in §22.

---

## 20. Next action

**M0, M1 and M2 complete.** No blocking dependencies remain. Next is M3: the sold-comps
adapter's first live run (`make job` with `mode=active`), which spends 6 of the 99
remaining monthly requests.

---

## 21. Appendix A — Dataset definitions

What iteration 2 must collect. Absorbed from the retired training-data note.

### Datasets

| Dataset | Source | Label | Target volume | Priority |
|---|---|---|---|---|
| PSA-graded listing photos | sold-comps `/v1/item` | PSA grade via cert lookup | up to ~3,000 certs/mo (PSA limit ~100/day) | Required |
| PSA official slab images | PSA Public API, same certs | same PSA grade | one set per looked-up cert (only certs graded after Oct 2021) | Required |
| Raw listing photos | sold-comps | team rubric labels | ~500 labeled, sampled across conditions | Required |
| Near-mint photos of real cards | PSA 10 listings + team-shot pack-fresh cards | "near mint" | kept separate for slab and raw | Required |
| Official card scans | tcgdex | card identity only | one per card in scope | Required |
| Controlled team photo set | team-owned cards | hand grade, or real grade for a few | 30–50 cards, several shots each | Strongly recommended |
| eBay condition descriptors | item specifics on raw listings | seller's stated condition (weak, noisy) | every raw listing, free | Nice to have |

**Official scans are digital renders** — never printed or photographed. They are valid for *identity* and useless for *condition*. Real photos are the training data.

### Coverage targets

- **Full grade range.** Graded listings skew to PSA 9–10 because low-grade modern cards are rarely slabbed. Deliberately collect worse-condition raws to fill the bottom.
- **Slab and raw tracked separately.** Slab photos are shot through plastic; raw photos are what we actually buy from.
- **Front and back.** PSA grades the back too. Prefer listings with both; record which are front-only.
- **Every card in scope**, not just the most-listed few.

### Exclude or flag (never delete)

Stock photos (near-identical to the catalog scan, or reused across listings) · duplicate images across relists · unusable photos (small, blurry, glare, no full card) · wrong subject (lots, packaging, slab label only) · mismatched identity (photo ≠ title).

### Controlled photo set (answers RQ2)

30–50 team-owned cards spanning conditions. Shoot front and back, several times, varying lighting (daylight / indoor / direct lamp), angle (flat / tilted), and phone model. Include deliberate glare. Pack-fresh cards double as raw near-mint examples. Record card, shot conditions and device for every photo.

---

## 22. Appendix B — Hosted migration runbook

The local `data/` layout is Phase 1. This is the Phase 2 target; the store was built so this is a config change, not a rewrite.

### Two settings control everything

All code reads `DATABASE_URL` and `STORAGE_URL`.

- Local: `sqlite:///data/cards.db` + `file://data/store`
- Hosted: a Postgres URL + `s3://<bucket>` (R2)

Use **SQLAlchemy** for the database and **fsspec** for files; both switch backends from the URL alone. Today the store is a single module (`ml_scraper/store.py`) exposing `append()`/`read()` — that is the seam this runs through.

### Rules that keep the switch cheap

1. Store **relative keys**, never absolute paths (`images/ab/abc123.jpg`, not `/Users/…`).
2. **Migrations from day one** — Alembic, even for SQLite, so the same migrations build Postgres.
3. **Team columns now** — `created_by` and `job_id` on every table, even with one user. Already present on the entities that need it.

### SQLite → Postgres differences

- **Locking:** SQLite has no `SELECT … FOR UPDATE SKIP LOCKED`; one worker locally. Postgres lets multiple workers claim jobs.
- **Types:** SQLite accepts wrong-typed values Postgres rejects. Test-migrate into a local Postgres before the real switch.
- **JSON queries:** avoid database-specific JSON functions, or keep them in one helper module.

### When to switch (any one trigger)

- a second person needs to write (e.g. labeling)
- the worker must run on a schedule without a laptop on
- local data passes a few GB, or snapshots get too big to pass around

### Phase 2 stack

| Piece | Choice | Notes |
|---|---|---|
| Tables | **Supabase** (recommended) or **Neon** | Supabase adds logins so every row records who did it; free 500 MB DB. Neon is plain Postgres, free 1 GB |
| Large files | **Cloudflare R2** | Free 10 GB + free egress (matters when teammates re-download images). Beyond that ~$0.015/GB-mo |
| Worker | small always-on VM / free-tier container | a sleeping laptop misses scheduled jobs |
| GUI | hosted URL, or run locally against the shared DB | |

**Sizing:** ~300 KB per photo × ~4 per listing → R2's free 10 GB ≈ 8,000 listings. The 250-card ceiling (§17) is ~60 GB, so hosted storage will cost ~$1–2/mo, not zero.

**Developer note:** *never* put the live SQLite file in Dropbox/Drive — concurrent writes corrupt it. Share dated Parquet snapshots instead.

### Switch checklist

- [ ] Create the Postgres database; run Alembic against it
- [ ] Test-migrate a copy of the local data; fix type errors
- [ ] Run the JSONL → Postgres copy
- [ ] Create the R2 bucket; upload `data/store/`
- [ ] Change `DATABASE_URL` and `STORAGE_URL`
- [ ] Spot-check images load from R2 keys in the data browser
- [ ] Turn on logins and roles; give the worker its own service account
- [ ] Weekly database dump into R2

---

# Part III — Reference

Everything below is operational detail. Parts I–II (§0–§20) are the plan; these sections are
what you read while actually running or changing something.

## 23. Quick start

### Prerequisites

- **Python 3.11+** for the pipeline — the core is stdlib-only, no dependencies to install.
- **`uv`** only if you want the GUI (it needs Python 3.12; see §27).
- **`.env`** with `SOLDCOMPS_API_KEY`. It is gitignored and is *not* in the repo:
  `cp .env.example .env` then fill it in.

### Make targets

| Command | Does |
|---|---|
| `make status` | entity counts + which cards are in scope |
| `make usage` | quota per source, live from the provider |
| `make test` | 34 unit tests, no network |
| `make tables` | regenerate `data/tables/*.csv` from the JSONL |
| `make catalog` | build the sv01 catalog (free; ~259 calls first run, 1 on rerun) |
| `make worker` | background worker, polls the job queue |
| `make setup-gui` | one-time: create the 3.12 venv + GUI extras |
| `make gui` | Streamlit GUI on :8501 |
| `make test-gui` | headless smoke test of all 5 screens |

### Running a job

```bash
python3 -m ml_scraper.cli adapters                       # sources + their config fields
python3 -m ml_scraper.cli catalog --set sv01 --dry-run    # cost only, fetches nothing
python3 -m ml_scraper.cli job soldcomps --config '{"mode":"active","card_ids":[]}'
python3 -m ml_scraper.cli job soldcomps --config '{"mode":"comps","sold_after":"2026-08-01"}'
python3 -m ml_scraper.cli jobs                            # history
python3 -m ml_scraper.cli reset listings --yes            # append-only store: explicit wipe only
```

**Always dry-run first.** It prints the estimate, preflight result and remaining budget
without spending quota.

## 24. Repo layout and ground rules

```
ml_scraper/
  store.py       append-only JSONL + dedupe keys; CSV is derived   ← swap backends here
  ops.py         budget ledger, provider quota windows, job queue
  worker.py      claims jobs, runs adapters, logs runs
  cli.py         every job is runnable without the GUI
  adapters/      one file per source; the GUI builds forms from these
app.py           Streamlit GUI (5 screens)
tests/           34 unit tests + 4 GUI smoke tests
data/            gitignored: silver JSONL, derived CSV, raw API JSON, ops logs
```

| Rule | Why |
|---|---|
| `data/silver/*.jsonl` is the source of truth | append-only, never hand-edited |
| `data/tables/*.csv` is derived | delete freely; `make tables` rebuilds |
| Nothing deletes data | bad rows are **flagged** with a reason, never dropped (§11) |
| Secrets only in `.env` | gitignored; `.env.example` documents the keys |
| One adapter = one file | adding a source touches no GUI or pipeline code (§7) |

## 25. Adapter reference — tcgdex

Free, no auth, no quota. Source of the `cards` entity only.
Base `https://api.tcgdex.net/v2/en` · capability `catalog` · self-throttled to 6 concurrent
detail fetches.

### Two upstream traps (verified 2026-10-23)

1. **The set roster has no rarity.** `GET /sets/{id}` returns `id`, `localId`, `name`,
   `image` — nothing else useful. Rarity needs `GET /cards/{id}` per card.
2. **The rarity filter lies.** `GET /cards?rarity=…` under-reports *and* mismatches casing:
   it expects `Ultra rare` but records say `Ultra Rare`. Filtering sv01 returned **82**
   rare-or-better cards; per-card detail gives the true **93**.

**Never build the catalog from the rarity filter.** Roster + per-card detail, always.

Also: the list endpoint caps `itemsPerPage` at 250, so a 258-card set truncates silently if
you page it manually. The set roster returns all 258 in one response.

### Rarity normalization

Upstream casing is inconsistent, so `rarity_norm` is computed locally:

| tcgdex | `rarity_norm` |
|---|---|
| Common | `common` |
| Uncommon | `uncommon` |
| Rare | `rare` |
| Double rare | `double_rare` |
| Ultra Rare | `ultra_rare` |
| Illustration rare | `illustration_rare` |
| Special illustration rare | `special_illustration_rare` |
| Hyper rare | `hyper_rare` |

`rarity_rank` is the index in `RARITY_ORDER`, so scope filters are numeric comparisons.

### Scopes (sv01)

| scope | meaning | count |
|---|---|---|
| `all` | every card in the set | 258 |
| `rare_plus` | rare and above | 93 |
| `sir` | SIR + hyper rare | 16 |
| `hyper` | hyper rare only (demo) | 6 |

Scope sets `in_scope`; **every card in the set is still stored**. Changing scope is a
re-query, never a re-scrape.

### Images

`image` is a base URL with no extension — append `/high.webp` (~95 KB), `/high.png`
(~295 KB) or `/low.webp`. `image_url_hi` / `image_url_lo` are precomputed.

### Config

| field | type | default | notes |
|---|---|---|---|
| `set_ids` | list | `["sv01"]` | repeat `--set` on the CLI |
| `scope` | str | `rare_plus` | `all` \| `rare_plus` \| `sir` \| `hyper` |
| `workers` | int | 6 | concurrent detail fetches |
| `refresh` | bool | false | re-fetch cards already stored; default rerun costs **1** call, not 259 |

## 26. Adapter reference — sold-comps.com

The single source of every eBay-derived field. Free plan **100 requests/month**, 60 rpm.
Base `https://api.sold-comps.com` · auth `Authorization: Bearer sc_…` · capabilities
`search`, `sold_prices`, `item_details`, `images`.

### Three modes, one quota

| mode | endpoint | costs | yields |
|---|---|---|---|
| `comps` | `GET /v1/scrape?sold=true` | 1 request per **card** | `sales` (one row per transaction) |
| `active` | `GET /v1/scrape?sold=false` | 1 request per **card** | `listings` + `images` + `snapshots` |
| `item` | `GET /v1/item/{itemId}` | 1 request per **item** | `listings` + `item_specifics` + `images` |

**One scrape call returns ~240 items** (`count` is ignored). Cost is per card query, not per
item — 6 cards × weekly = 24 requests/month.

### Account state at first probe (2026-10-23)

```json
{"plan":"free","usage":{"limit":100,"used":1,"remaining":99,
 "period_start":"2026-10-23T19:13:21Z","reset_at":"2026-11-23T19:13:21Z"},
 "rate_limit":{"rpm":60},"credits":{"balance":0}}
```

`/usage` and `/requests` are **free** — they do not decrement the counter. `preflight()`
calls `/usage` to anchor the local ledger to the provider's real billing cycle (the 23rd,
not the calendar month).

### Live-run findings (2026-10-23)

| Observation | Detail |
|---|---|
| Active listings populate `currentPrice` | **not** `soldPrice` — using `soldPrice` yields null prices for every active listing |
| Sold listings populate `soldPrice` | `endedAt` is `YYYY-MM-DD`; `bestOfferAccepted` true on 180/1192 sales |
| Coverage is partial | 240 returned of 337–544 matching, `hasNextPage: true`; recorded per row as `search_returned` / `search_total_results` |
| Keyword search is loose | 2.4% of listings had a title collector number for a *different* card |
| Grade distribution skews raw | 1,120 raw vs 25 `psa_10` across 1,192 sales |

### Grade extraction

There is no `grade` field. eBay encodes it in `condition`:

```
"Graded - PSA 10"    -> grader PSA, grade 10
"Graded - Other 10"  -> grader OTHER, grade 10 (title supplies CGC/BGS/SGC when named)
"New (Other)"        -> raw
```

Rules in `parse_grade()`, covered by `tests/test_grades.py`:

- `condition` is **primary**; title is fallback and cross-check.
- When `condition` says `Other` but the title names a grader, the title's grader wins and
  `grade_source` becomes `condition+title`.
- Titles containing *candidate / ready / bound / worthy / looks* are **rejected** — a raw
  card described as "PSA 10 candidate" is not graded.
- Condition/title disagreement sets `grade_disagrees` rather than raising.

Buckets: `psa_10`, `psa_9`, `psa_other`, `<grader>_other`, `raw`, `unknown`.

### Fields per sale — `/v1/scrape`

| Field | Use |
|---|---|
| `itemId` | primary key; joins to `/v1/item/{itemId}` for galleries + specifics |
| `title` | grade cross-check, card identity |
| `soldPrice`, `shippingPrice`, `totalPrice`, `soldCurrency` | the comp value — shipping is separate |
| `endedAt` | sale date, enables time-window comps |
| `condition`, `conditionId` | condition; grade is parsed **out of** it |
| `buyingFormat`, `bestOfferAccepted`, `bidCount` | auction vs BIN; offer confound |
| `sellerUsername`, `sellerFeedbackScore`, `sellerPositivePercent`, `sellerType` | seller quality |
| `itemLocation` | shipping/duty relevance |
| `thumbnailUrl`, `fullResThumbnailUrl` | `s-l500` / `s-l1600`; sold listings supply photos too |
| `epid` | eBay product id — cross-listing identity hint |

**Not in `/v1/scrape`:** full gallery, item specifics, cert number → `/v1/item/{itemId}`.

### `/v1/item/{itemId}` (1 request per item)

`itemSpecifics` · `images` (array of `s-l1600` URLs) · `seller` · `shipping` · `location` ·
`listingStatus` (`sold` / `ended_unsold` / `active`) · `bestOfferAccepted` · `bidCount` ·
`condition` · `conditionDescription` · `quantitySold` · `categoryPath` · `description` ·
`returnPolicy`

**Cost:** a single card's ~57 listings would eat 57% of the free tier. Galleries are
effectively a paid-tier feature; on free tier use the `s-l1600` thumbnail from the scrape
call (one per listing, zero extra cost).

### Shape mismatch between the endpoints — normalize in the adapter

| Concept | `/v1/scrape` | `/v1/item` |
|---|---|---|
| Shipping | `shippingPrice: "6.42"` | `shipping: "US $9.99"` (unparsed) |
| Date | `endedAt: "2026-10-23"` | `endedDate: "Sep 03, 2026 15:43:00 PDT"` |
| Seller rep | `sellerFeedbackScore: 4` | `itemsSold: "4.7K items sold"`, `joinedDate: "Joined Jun 2026"` |
| Title | `title` | `title` (can be `null`) |

Both land in one `sales`/`listings` shape, or comps end up with two dialects.

### Contamination to watch

`itemSpecifics` carries `Game`, `Language`, `Finish`, `Card Type`. An **S-Chinese** card
(`"Language": "Chinese"`) surfaced under a plain keyword search. For an English sv01 dataset
this is contamination — filter on `Language = English` before images are downloaded.

> Known gap: the `language` config field exists but is **not enforced yet**. Title keywords
> catch some cases (`japanese|chinese|german|french|…`) and one French listing currently
> passes as `match_confidence = high`.

### Identity flagging

`match_confidence` on every `sales` and `listings` row:

| value | meaning |
|---|---|
| `high` | title collector number equals the target card's `local_id` |
| `mismatch` | title names a **different** card (e.g. SIR `244/198` under a `253` search) |
| `no_number` | no collector number in the title — unverifiable, not necessarily wrong |
| `unknown` | no target card to compare against |

Flag, never drop (§11). Filter `match_confidence == "high"` for price stats.
Last measured: 1,439 high · 40 mismatch · 96 no_number.

> Known gap: the denominator (`title_number_total`) is **stored but not validated**. Three
> rows marked `high` belong to a 361-card set (`256/361`). Comparing it to the set's official
> count would remove that class of error for free.

### Query construction

`build_keyword()` = card name + collector number with leading zeros stripped
(`Miraidon ex 253`), scoped to category `183454` (*CCG Individual Cards*). Tighter than raw
title matching, loose enough to match how sellers write listings.

### Budget behaviour

`Budget` refuses calls once `used >= SOLDCOMPS_MONTHLY_LIMIT` (default 100) inside the
provider's billing window, and `preflight()` blocks the job before it starts. Every call is
written to `data/ops/api_calls.jsonl`, so `make usage` reconciles with the provider's counter.

### Config

| field | type | default |
|---|---|---|
| `mode` | str | `comps` |
| `card_ids` | list | `[]` → every `in_scope` card |
| `item_ids` | list | `[]` (mode `item`) |
| `sold_after` | str | `None` → full history |
| `max_items` | int | 100 |
| `language` | str | `English` (not yet enforced) |

### Probes still unspent

- [ ] A Hyper Rare energy — do low-liquidity cards return enough sales to be a usable comp?
- [ ] `count=60` explicit — confirm the ceiling
- [ ] `soldAfter` = 7 days ago — confirm incremental refresh
- [ ] One call **without** `soldAfter` — measure the default lookback window
- [ ] `POST /v1/scrape/max` — async server-side pagination past the 240-item cap

## 27. GUI

Streamlit, one file: `app.py`. Needs its own interpreter because Streamlit has no Python
3.15 wheels yet.

```bash
make setup-gui   # one-time: uv venv --python 3.12 .venv + extras
make gui         # http://localhost:8501
make test-gui    # headless smoke test of every screen
```

| Screen | Purpose |
|---|---|
| **Sources** | adapter table with status light, capabilities, auth, quota used/limit + reset date. "Test connection" runs preflight only (no data fetched) |
| **Target cards** | filter catalog by set/rarity, see the resulting card count, save it as a YAML preset in `config/presets/` |
| **Job builder** | form generated from the adapter's `config_schema`; shows estimated calls, remaining budget and preflight **before** running; blocks over-quota jobs; dry run on by default |
| **Run monitor** | job states, per-run added/skipped/calls, call counts by adapter and endpoint |
| **Data browser** | any entity, filtered by card / grade bucket / match confidence; CSV download; raw JSON per row |

Rules encoded in the app:

- **Dry run defaults to on** — a new job cannot spend quota by accident.
- **No delete controls anywhere.** `test_no_delete_controls` fails the build if a button
  labelled delete/remove ever appears.
- **Over-budget jobs are blocked, not warned.**
- **The GUI is optional** — every job runs from the CLI too.

The sidebar's "Worker: process queued jobs" drains the queue in-process. For long runs use
`make worker`, so a closed tab cannot kill it.

## 28. Lessons — bugs already found here

Recorded so they are not reintroduced. Each was caught by running the thing, not by reading it.

| Bug | Symptom | Fix |
|---|---|---|
| `--set` appended to its own default | the whole set fetched twice (516 calls instead of 258) | `default=None`, then `args.set or ["sv01"]`. The store's dedupe caught it: 258 added, 258 skipped |
| `fetched_at` written as `null` | every row missing its timestamp | `dict.setdefault` does not overwrite an existing `None` — check falsiness instead |
| Bronze files named from the ledger template | 258 files all called `cards_{id}-*.json` | name from the real URL path, not the endpoint label |
| Quota window assumed calendar month | ledger reset Nov 1 while the provider resets Nov 23 | `Limit.anchor` from `/usage` `period_start` |
| Active listings read `soldPrice` | 1,430 listings with null prices | active mode uses `currentPrice` |
| `images` keyed on URL | one photo duplicated per sweep (eBay rotates `.jpg`/`.webp`) | key on `(item_id, position)` + `backfill-images` to repair for free |
| Title regex matched `1/2 off` | false "collector number" | require denominator ≥ 30 (set sizes are 60–300) |
| Dry run estimated 1 call for 6 cards | budget gate useless | `make_job` must receive the store so it can read the in-scope list |
| `listings` dedupe swallowed price moves | price history impossible | separate `snapshots` entity keyed `(item_id, seen_at, sweep_id)` (§9) |
