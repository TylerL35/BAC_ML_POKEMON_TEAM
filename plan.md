# Data Pipeline Plan: Card Condition Assessment & Listing Arbitrage

## Goal

Build a pipeline that collects eBay Pokémon card listings, cleans and standardizes their photos, links each listing to the right card and (when available) its PSA grade, and attaches recent market prices. The output feeds three downstream systems: the condition model, the pricing model, and the decision engine.

## Scope

- **Game:** Pokémon TCG, Scarlet & Violet era only.
- **Cards:** the highest-value chase cards (illustration rares, special illustration rares, gold cards), roughly **150–250 cards**.
- **Grade buckets:** 2–3 per card, e.g. `raw-NM`, `PSA 9`, `PSA 10`.
- **Why this narrow:** sold-price data is the scarcest input (see Budgets). High-value cards are also where grade differences are big enough to survive fees, shipping, and grading costs.

## Data Sources

| Source | Provides | Cost / limit | Used for |
|---|---|---|---|
| tcgdex.dev | Card catalog: set, number, rarity, clean scans; some market prices | Free | Master card list, identity matching, secondary price signal |
| eBay Browse API | Active listings, prices, shipping, images, item specifics | Free dev account; default ~5,000 calls/day for search and 5,000/day for item details | Discovery and enrichment |
| PSA Public API | Cert lookup (grade), official slab images | Free; limits undocumented, ~100 lookups/day reported; images only for cards graded after Oct 2021 | Training labels for graded listings |
| sold-comps.com | eBay sold prices (raw and graded) | Free: 100 req/mo; Starter: 2,000 req/mo for $9 | Comps for pricing model |

Notes:
- eBay's own sold-data API (Marketplace Insights) is restricted access, and sold search pages now require sign-in. Do not scrape sold pages; use a third-party source.
- Keep all API keys in environment variables, never in the repo.

## Budgets

| Resource | Limit | Plan |
|---|---|---|
| Sold comps | ~2,000/mo (~65/day) | Cache per (card, grade bucket); refresh weekly → ~500 pairs kept fresh |
| PSA cert lookups | ~100/day | Queue graded listings; look up each cert once and cache forever → ~3,000 labeled certs/month max |
| Browse API | ~5,000/day each for search and item details | Comfortable; poll each set a few times per day |

## Pipeline Overview

```
[0] Catalog ─────────────────────────────────────────────┐
                                                         ▼
[1] Discovery → [2] Enrichment → [3] Quality gate → [4] Normalize → [5] Identity check
                                                                          │
                     ┌────────────────────────────────────────────────────┤
                     ▼                                                    ▼
               [6] Labels (PSA / rubric)                          [7] Comps cache
                     │                                                    │
                     └──────────────► model training / inference ◄────────┘
                                                 ▲
                                  [8] Listing snapshots (backtesting)
```

## Stages

### 0. Reference catalog (one-time, refresh when new sets release)
- Pull every S&V card from tcgdex: set, number, name, rarity, scan image.
- Compute DINOv2 embeddings for each scan; build a FAISS index.
- Output: `cards` table, `embeddings/` index file.

### 1. Discovery
- Browse API keyword + category searches, one query family per set.
- Two streams:
  - **Graded** listings → training labels via PSA.
  - **Raw** listings → training, testing, and live opportunities.
- Save raw JSON responses unchanged (bronze layer) so parsing can be redone without re-fetching.
- Output: `listings` rows (item ID, title, price, shipping, seller, first seen).

### 2. Enrichment
- Fetch item details for the full image gallery and item specifics: set, card number, grader, grade, certification number, ungraded condition descriptor.
- Download every image; name files by content hash (dedupes automatically).
- Ungraded condition descriptors ("Near Mint or better", etc.) are stored as **weak labels**, never as ground truth.
- Output: `images` rows, image files.

### 3. Image quality gate
Each image gets pass/fail plus a reason code:
- Resolution below minimum
- Blur: Laplacian variance below threshold (tune threshold on ~100 hand-checked images)
- Glare: share of blown-out pixels inside the card region
- No clean four-corner card outline found / low detection confidence
- Image type: `front`, `back`, `slab_label`, `other` (packaging, multiple cards)
- Slab vs. raw (photos through plastic are a different domain; tag, don't mix blindly)
- **Stock photo:** near-identical to the catalog scan, or perceptual-hash duplicate of an image in a different listing

Output: `image_qc` rows.

### 4. Normalization
- Detect card corners (OpenCV), perspective-warp to the **outer card edge** at a fixed 63:88 resolution (e.g. 630×880 or 1260×1760).
- Warping to the outer edge preserves borders for centering measurement.
- Store warp parameters so defects can be traced back to the original photo.
- Output: normalized images, `normalized` rows.

### 5. Identity check
- Match each normalized front image against the FAISS index.
- Compare the top match with the set/number parsed from the title and item specifics.
- Disagreement → flag for review (catches mislabeled listings, fakes, parsing bugs).
- Output: `card_matches` rows (listing → card ID, similarity, agreement flag).

### 6. Labels
- **Graded listings:** get the cert number from item specifics, else regex on title, else OCR on the slab-label image. Query PSA once per cert; cache grade and official images.
- **Raw listings:** labeling queue for the team rubric (centering, edges, corners, surface, other damage). Pre-fill with PatchCore heatmaps to speed labeling.
- Target: ~500 rubric-labeled raw cards to train YOLO11 segmentation.
- Output: `psa_certs`, `labels` rows.

### 7. Comps cache
- Key: `(card_id, grade_bucket)`.
- Fields: recent sale prices, count, median, spread, last fetched.
- Refresh only when older than the TTL (default 7 days); prioritize pairs with live candidate listings.
- Pull free secondary prices from tcgdex where available.
- Output: `comps` rows.

### 8. Listing snapshots
- Re-poll tracked active listings on a schedule; record price changes and when each listing disappears.
- Disappearance is not proof of sale, but this history is the backtest set for the decision engine and a rough signal for liquidation time.
- Output: `listing_snapshots` rows.

## Storage

- **Tables:** DuckDB (simple, single-file) to start; move to Postgres if multiple people write at once.
- **Images:** local folder or S3 bucket, files named by content hash.
- **Layers:** bronze (raw API JSON) → silver (parsed, cleaned tables) → gold (model-ready features and labels).

### Core tables

| Table | Key columns |
|---|---|
| `cards` | card_id, set, number, name, rarity, scan_path |
| `listings` | item_id, title, price, shipping, seller, listing_type, first_seen, stream (graded/raw) |
| `listing_snapshots` | item_id, seen_at, price, status |
| `images` | image_hash, item_id, position, url, path |
| `image_qc` | image_hash, passed, reason, blur_score, glare_score, image_type, is_slab, is_stock |
| `normalized` | image_hash, norm_path, warp_params |
| `card_matches` | item_id, card_id, similarity, title_agrees |
| `psa_certs` | cert_number, grade, card_id, image_paths, fetched_at |
| `labels` | item_id, labeler, centering, edges, corners, surface, other, notes |
| `comps` | card_id, grade_bucket, n_sales, median, p25, p75, last_fetched |
| `predictions` | item_id, model_version, grade_estimate, fair_value, decision |

## Orchestration

- Start with cron + one Python script per stage.
- Every stage is **idempotent**: it reads rows the previous stage marked done and skips anything already processed (keyed by item ID / image hash). Reruns are always safe.
- Log every API call with timestamp and endpoint to track budget usage.
- Move to Prefect or Dagster if scheduling or retries get messy.

## Train/Test Splitting

- Split by **physical card**, not by image: group by cert number for graded cards, and by seller + listing group for raw cards.
- Remove perceptual-hash duplicates across the split.
- Hold out a time-based test window (most recent listings) for the pricing and decision models, so the backtest never sees future prices.

## Milestones

| # | Milestone | Done when |
|---|---|---|
| 1 | Catalog + FAISS index | All S&V cards stored; a test scan matches itself |
| 2 | Discovery + enrichment | Listings and images flowing daily for the target card list |
| 3 | Quality gate | Thresholds tuned on ~100 hand-checked images; reason codes recorded |
| 4 | Normalization + identity | ≥90% of passing front images warp cleanly and match the right card |
| 5 | PSA labels | Cert lookup queue running within daily limit |
| 6 | Comps cache | All target (card, grade) pairs have fresh comps |
| 7 | Rubric labeling | ~500 raw cards labeled with heatmap pre-fill |
| 8 | Snapshots | Two+ weeks of listing history collected for backtesting |

## Open Questions

- **Back images:** require them? PSA grades the back too, but many listings show only the front.
- **Grade buckets:** which ones matter for arbitrage — "raw likely to grade PSA 10", or "raw priced as played but actually NM"?
- **Labeling time:** ~500 labels at ~1 minute each is roughly 8–10 hours per person; who covers it?
- **Comps tier:** is the $9/month sold-comps plan enough, or do we need more pairs refreshed?
- **Slab photos:** train one model on both slab and raw images, or keep them separate?
