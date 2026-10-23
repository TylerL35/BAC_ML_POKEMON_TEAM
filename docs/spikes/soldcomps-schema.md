# Spike: sold-comps.com `/v1/scrape` — schema validation

**Date:** 2026-10-23 · **Calls spent:** 1 of 100 free · **Verdict:** ✅ Usable, and better than assumed

## Account state

```json
{"plan":"free","usage":{"limit":100,"used":1,"remaining":99,
 "period_start":"2026-10-23T19:13:21Z","reset_at":"2026-11-23T19:13:21Z"},
 "rate_limit":{"rpm":60},"credits":{"balance":0}}
```

Auth: `Authorization: Bearer sc_...`. Base `https://api.sold-comps.com`.
`/usage` and `/requests` are **free** (did not decrement the counter).

## Probe

```
GET /v1/scrape?keyword=Miraidon ex 253/198&count=10&soldAfter=2026-09-01
```

| Returned | Value |
|---|---|
| `totalItems` (matching) | 57 |
| `totalResults` | 272 |
| `scrapedCount` | 60 |
| `items[]` | 57 |
| `hasNextPage` | true |
| `autoSelectedCategory` | `183454` — "CCG Individual Cards" |

## Three findings that change the plan

### 1. One request returns ~60 individual sales, not one page of aggregates

`count=10` was **ignored** (returned 60). So a request buys up to 60 sale records.
At 100 requests/month that is **~6,000 individual sales**, not 100 data points.

**Consequence:** the free tier covers more scope than assumed. 18 comp pairs ≈
18 calls for a full month of sales each; the entire sv01 rare+ set (93 cards) is
~93 calls/month. Demo scope of 6 cards remains correct for re-testing, but the
ceiling is much higher than §6 of the masterplan assumed.

### 2. Grade is available in `condition` — title parsing is the fallback

Correction to the first version of this note. The schema has no dedicated `grade` field,
but eBay's **item condition encodes it** for graded cards:

```json
"condition": "Graded - Other 10",
"conditionDescription": null,
"itemSpecifics": {"Condition": "Graded - Other 10: Professionally graded"}
```

The trailing token is the grade; the middle token is the grader when eBay recognises it
(`Graded - PSA 10`, `Graded - BGS 9.5`, `Graded - Other 10`). Ungraded raws show
`New (Other)` / `Used` instead.

**Consequences:**
- `condition` is the **primary** grade source, not the title.
- Title regex becomes the **fallback and cross-check** — title/condition disagreement is a
  useful data-quality flag.
- `conditionDescription` is where raw sellers state "Near Mint or better" → the weak label
  described in `masterplan.md` §11.
- Never infer "graded" from the presence of the word `PSA` in a title alone; seller text
  often says "PSA ready" or "PSA 10 candidate" on raw cards.

### 3. `bestOfferAccepted` exists and is a pricing confound

```json
"buyingFormat":"buyItNow", "bestOfferAccepted":true, "soldPrice":"34.99"
```

When a best offer was accepted, the displayed sale price is not the listed price.
Any pricing model that ignores this flag will train on mislabelled transactions.
**Store the flag; never drop it.**

## Fields available per sale

### `/v1/scrape` (list view)

| Field | Use |
|---|---|
| `itemId` | Primary key, joins to `/v1/item/{itemId}` for gallery + item specifics |
| `title` | Grade parsing, card identity, grader detection |
| `soldPrice`, `shippingPrice`, `totalPrice`, `soldCurrency` | The actual comp value — shipping is separate |
| `endedAt` | Sale date, `YYYY-MM-DD` — enables time-window comps |
| `condition`, `conditionId` | eBay item condition, **not** grade |
| `buyingFormat`, `bestOfferAccepted`, `bidCount` | Auction vs BIN; offer confound |
| `sellerUsername`, `sellerFeedbackScore`, `sellerPositivePercent`, `sellerType` | Seller quality signal |
| `itemLocation` | Shipping/duty relevance |
| `thumbnailUrl`, `fullResThumbnailUrl` | `s-l500` / `s-l1600` images — sold listings supply photos too |
| `epid` | eBay product ID — useful cross-listing card identity hint |

**Not available from `/v1/scrape`:** full image gallery, item specifics, cert number.
Those need `/v1/item/{itemId}` (1 request per item, same quota).

### `/v1/item/{itemId}` (detail view — 1 request per item)

`itemSpecifics` (object) · `images` (array of `s-l1600` URLs) · `seller` · `shipping` ·
`location` · `listingStatus` (`sold` / `ended_unsold` / `active`) · `bestOfferAccepted` ·
`bidCount` · `condition` · `conditionDescription` · `quantitySold` · `categoryPath` ·
`description` · `returnPolicy`

**Cost:** 1 request per item against the same 100/mo pool. A single card's ~57 listings
eats 57% of the free tier. Galleries are effectively a paid-tier feature.

### Shape mismatch between the two endpoints (normalize in the adapter)

| Concept | `/v1/scrape` | `/v1/item` |
|---|---|---|
| Shipping | `shippingPrice: "6.42"` | `shipping: "US $9.99"` (unparsed string) |
| Date | `endedAt: "2026-10-23"` | `endedDate: "Sep 03, 2026 15:43:00 PDT"` |
| Seller rep | `sellerFeedbackScore: 4` | `itemsSold: "4.7K items sold"`, `joinedDate: "Joined Jun 2026"` |
| Title | `title` | `title` (can be `null`) |

Both must land in one `sales`/`listings` shape or the comps table ends up with two
dialects.

### Contamination filter

`itemSpecifics` carries `Game`, `Language`, `Finish`, `Card Type`. Observed in the sample:
an **S-Chinese** card (`"Language": "Chinese"`, `"Graded - Other 10"`) surfaced under a
plain keyword search. For an English sv01 dataset this is contamination — filter on
`Language = English` before images are downloaded, not after.

## Design consequences

1. **New entity `sales`** — one row per individual sold transaction. `comps` becomes a
   derived aggregate, not the stored truth. Aggregating on ingest would throw away
   `bestOfferAccepted`, `endedAt`, and seller data permanently.
2. **Incremental refresh via `soldAfter`** — pass the last successful `fetched_at` per
   card to avoid re-buying the same 60 sales every week.
3. **The API is a comps *and* image source.** Sold listings give `s-l1600` URLs without
   spending Browse API item-detail budget.
4. **`autoSelectedCategory: 183454`** is a sound default `categoryId` for discovery and comps.

## Recommended next probes (≤6 calls, spend when convenient)

- [ ] One **Hyper Rare energy** (e.g. `Basic Fighting Energy 258/198`) — check whether
      low-liquidity cards return enough sales to be a usable comp.
- [ ] Same card with `count=60` explicit — confirm the 60 ceiling.
- [ ] Same card `soldAfter` = 7 days ago — confirm incremental refresh behaviour.
- [ ] One call **without** `soldAfter` — measure the default lookback window.
- [ ] `POST /v1/scrape/max` (async, server-side pagination) — get past the 60-item cap
      for high-volume cards.
