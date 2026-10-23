# Adapter: sold-comps.com

The single source of every eBay-derived field: active listings, sold comps, item
specifics, galleries. Free plan = **100 requests/month**, 60 rpm.

- Base URL: `https://api.sold-comps.com`
- Auth: `Authorization: Bearer sc_…` from `SOLDCOMPS_API_KEY`
- Capabilities: `search`, `sold_prices`, `item_details`, `images`

Full schema notes: `docs/spikes/soldcomps-schema.md`.

## Three modes, one quota

| mode | endpoint | costs | yields |
|---|---|---|---|
| `comps` | `GET /v1/scrape?sold=true` | 1 request per **card** | `sales` (one row per transaction) |
| `active` | `GET /v1/scrape?sold=false` | 1 request per **card** | `listings` + `images` |
| `item` | `GET /v1/item/{itemId}` | 1 request per **item** | `listings` + `item_specifics` + `images` |

**One scrape call returns ~240 items** (the `count` parameter is ignored). Cost is per
card query, not per item. Six cards × weekly = 24 requests/month.

### Live-run findings (2026-10-23, `sold` mode)

| Observation | Detail |
|---|---|
| Active listings populate `currentPrice` | **not** `soldPrice` — using `soldPrice` yields null prices for every active listing |
| Sold listings populate `soldPrice` | `endedAt` is `YYYY-MM-DD`; `bestOfferAccepted` true on 180/1192 sales |
| Coverage is partial | 240 returned of 337–544 matching, `hasNextPage: true`. Recorded per row as `search_returned` / `search_total_results` |
| Keyword search is loose | 2.4% of listings had a title collector number for a *different* card |
| Grade distribution skews raw | 1,120 raw vs 25 `psa_10` across 1,192 sales |

## Grade extraction

There is no `grade` field. eBay encodes it in `condition`:

```
"Graded - PSA 10"    -> grader PSA, grade 10
"Graded - Other 10"  -> grader OTHER, grade 10 (title supplies CGC/BGS/SGC when named)
"New (Other)"        -> raw
```

Rules, in `parse_grade()` and covered by `tests/test_grades.py`:

- `condition` is **primary**; title is the fallback and the cross-check.
- When `condition` says `Other` but the title names a grader, the title's grader is used
  and `grade_source` becomes `condition+title`.
- Titles containing *candidate / ready / bound / worthy / looks* are **rejected** — a raw
  card described as "PSA 10 candidate" is not graded.
- Condition/title disagreement sets `grade_disagrees` rather than raising.

Buckets: `psa_10`, `psa_9`, `psa_other`, `<grader>_other`, `raw`, `unknown`.

## Fields that will bite you

- **`bestOfferAccepted`** — when true, `soldPrice` is not the asking price. Stored, never
  dropped; it is a pricing confound.
- **Shape mismatch between endpoints** — `/v1/scrape` gives numeric `shippingPrice` and
  `endedAt: "2026-10-23"`; `/v1/item` gives `shipping: "US $9.99"` and
  `endedDate: "Sep 03, 2026 15:43:00 PDT"`. `normalise_shipping()` handles the first.
- **`Language`** — item specifics expose `Game`, `Language`, `Finish`. Non-English cards
  appear under plain keyword searches; filter before downloading images.
- **Images** — `/v1/scrape` includes `fullResThumbnailUrl` (`s-l1600`) for free, one per
  listing. Full galleries only via `/v1/item`. Demo stores URLs only; no download stage yet.
- **`currentPrice` vs `soldPrice`** — the two modes use different price fields. `None` prices
  mean the wrong field was read, not that the listing is unpriced.

## Identity flagging

`match_confidence` on every `sales` and `listings` row:

| value | meaning |
|---|---|
| `high` | title collector number equals the target card's `local_id` |
| `mismatch` | title names a **different** card (e.g. SIR `244/198` under a `253` search) |
| `no_number` | no collector number in the title — unverifiable, not necessarily wrong |
| `unknown` | no target card to compare against |

Flag, never drop (`training-data.md`). Filter on `match_confidence == "high"` for price stats.
Observed: 1,314/1,430 listings `high`, 33 `mismatch`, 83 `no_number`.

## Query construction

`build_keyword()` = card name + collector number with leading zeros stripped
(`Miraidon ex 253`), scoped to category `183454` (*CCG Individual Cards*). Tighter than
title matching, loose enough to match how sellers write listings.

## Budget behaviour

`Budget` refuses any call once `used >= SOLDCOMPS_MONTHLY_LIMIT` (default 100) within the
calendar month, and `preflight()` blocks the job before it starts. Every call is written to
`data/ops/api_calls.jsonl`, so `make usage` and the provider's own `/usage` endpoint can be
reconciled.

| field | type | default |
|---|---|---|
| `mode` | str | `comps` |
| `card_ids` | list | `[]` → every `in_scope` card |
| `item_ids` | list | `[]` (mode `item`) |
| `sold_after` | str | `None` → full history |
| `max_items` | int | 100 |
| `language` | str | `English` |
