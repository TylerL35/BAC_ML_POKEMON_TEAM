# Adapter: tcgdex

Free, no auth, no quota. Source of the `cards` entity only.

- Base URL: `https://api.tcgdex.net/v2/en`
- Capabilities: `catalog`
- Auth keys: none
- Limits: unmetered; adapters self-throttle at 6 concurrent detail fetches

## Two upstream traps (verified 2026-10-23)

1. **The set roster has no rarity.** `GET /sets/{id}` returns `id`, `localId`, `name`,
   `image` — and nothing else useful. Rarity requires `GET /cards/{id}` per card.
2. **The rarity filter lies.** `GET /cards?rarity=…` under-reports *and* mismatches on
   casing: it expects `Ultra rare` but the card records say `Ultra Rare`. Filtering sv01
   by rarity returned **82** rare-or-better cards; per-card detail gives the true **93**.

**Never build the catalog from the rarity filter.** Roster + per-card detail, always.

Also: the list endpoint caps `itemsPerPage` at 250, so a 258-card set silently truncates
if you page it manually. The set roster endpoint returns all 258 in one response — use it.

## Rarity normalization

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

`rarity_rank` is the position in `RARITY_ORDER`, so scope filters are numeric comparisons.

## Scopes

| scope | meaning | sv01 result |
|---|---|---|
| `all` | every card in the set | 258 |
| `rare_plus` | rare and above | 93 |
| `sir` | special illustration rare + hyper rare | 16 |
| `hyper` | hyper rare only (demo) | 6 |

Scope sets `in_scope` on each record; **every card in the set is still stored**. Changing
scope is a re-query, never a re-scrape.

## Images

`image` is a base URL with no extension. Append `/high.webp` (~95 KB), `/high.png`
(~295 KB), or `/low.webp`. `image_url_hi` and `image_url_lo` are precomputed.

## Idempotency

`refresh = false` (default) skips card ids already in the store, so a re-run costs **one**
roster call instead of 259. Set `refresh = true` to re-fetch everything.

## Config

| field | type | default | notes |
|---|---|---|---|
| `set_ids` | list | `["sv01"]` | repeat `--set` on the CLI |
| `scope` | str | `rare_plus` | `all` \| `rare_plus` \| `sir` \| `hyper` |
| `workers` | int | 6 | concurrent detail fetches |
| `refresh` | bool | false | ignore existing cards |
