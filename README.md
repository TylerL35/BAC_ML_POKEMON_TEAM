# ML Pokémon Card Data Pipeline

Data acquisition for a card **condition-assessment and online-arbitrage** project.
Iteration 1 only: collect the data, no models yet.

> **Start here → [`masterplan.md`](masterplan.md)** — scope, decisions, budgets, schema,
> milestones, and everything that was deliberately left out.

---

## What this does

Scrapes eBay listings for a chosen set of Pokémon cards, keeps sold-price comps, records
price history over time, and stores everything as plain files. No database, no CV model,
no image quality gate — those are iteration 2.

**Current demo scope:** the 6 Hyper Rare cards of Scarlet & Violet base set (sv01).

## Quick start

```bash
make status        # what's in the store + which cards are in scope
make usage         # API quota per source (live, from the provider)
make test          # 34 unit tests, stdlib only, no network
make tables        # regenerate data/tables/*.csv from the JSONL source of truth
```

The GUI needs its own interpreter (Streamlit has no Python 3.15 wheels yet):

```bash
make setup-gui     # one-time: uv venv --python 3.12 .venv + extras
make gui           # http://localhost:8501
make test-gui      # headless smoke test of all 5 screens
```

### Running jobs (CLI)

```bash
python3 -m ml_scraper.cli adapters                      # list sources + their config
python3 -m ml_scraper.cli catalog --set sv01 --dry-run  # show cost, fetch nothing
python3 -m ml_scraper.cli job soldcomps --config '{"mode":"active","card_ids":[]}'
```

**Dry-run first.** It prints the estimate, preflight result and remaining budget without
spending quota.

## Sources

| Source | Provides | Cost |
|---|---|---|
| [tcgdex](https://tcgdex.dev) | Card catalog, rarity, official scans | Free, no auth |
| [sold-comps.com](https://sold-comps.com) | eBay active listings, sold comps, item specifics, images | Free 100 req/mo, $9 for 2,000 |

No eBay Browse API, no sold-page scraping. See `masterplan.md` §4 for why.

## Layout

```
ml_scraper/
  store.py       append-only JSONL + dedupe keys; CSV is derived    ← swap backends here
  ops.py         budget ledger, quota windows, job queue
  worker.py      claims jobs, runs adapters, logs runs
  cli.py         every job is runnable without the GUI
  adapters/      one file per source; the GUI builds its forms from these
app.py           Streamlit GUI (5 screens)
tests/           unit + GUI smoke tests
docs/            adapter references, the schema spike, GUI guide
data/            gitignored — silver JSONL, derived CSVs, raw API JSON, ops logs
```

## Ground rules

- **`data/silver/*.jsonl` is the source of truth.** Append-only; never hand-edit.
- **`data/tables/*.csv` is derived** — delete it freely, `make tables` rebuilds.
- **Nothing deletes data**; bad rows get flagged (`training-data.md` era policy, now §11 of the masterplan).
- **Secrets live in `.env`** (gitignored). Copy `.env.example` and fill it in.
- Every adapter is one file with a declared contract, so adding a source touches no GUI or pipeline code.

## Status

| Milestone | State |
|---|---|
| Catalog (258 sv01 cards, 6 in scope) | ✅ |
| Discovery + enrichment (listings, image URLs) | ✅ |
| Comps (sold sales) | ✅ thin PSA 9/10 samples |
| Snapshots (price history) | ✅ running; needs elapsed time |
| GUI (5 screens) | ✅ |
| Image download, quality gate, CV, PSA labels | ⛔ not started (iteration 2) |
