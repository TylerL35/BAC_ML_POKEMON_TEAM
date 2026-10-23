# Data Scraper: GUI and Storage Plan

Oct 23, 2026

## Summary

The scraper GUI should know nothing about specific sources. Each source is a small adapter that declares its settings, auth, limits and field mapping, and the GUI builds its forms from those declarations. Adding a source means writing one adapter file, with no GUI changes.

Storage starts local (one SQLite file plus a folder of files) and moves to hosted services (Postgres plus Cloudflare R2) once the team needs shared access. The code is built so that switch is a config change, not a rewrite.

---

## Part 1: Scraper GUI

### Source adapter contract

Each adapter declares:

- **Config fields:** name, type, default, required. eBay: keywords, category, graded/raw filter, price range, listing type. PSA: cert numbers.
- **Auth:** which keys it needs. The GUI shows masked inputs; keys are stored in `.env` or the OS keychain, never in job files.
- **Limits:** calls per day or month, and minimum delay between calls. Used for budgeting.
- **Output mapping:** how source fields map to our tables, e.g. `itemSpecifics["Certification Number"]` → `cert_number`.
- **Capabilities:** search, item details, images, sold prices. Controls which options the GUI shows.

First adapters: eBay Browse, PSA, tcgdex, sold-comps.

### Screens

**1. Sources**
- List of adapters with a status light: connected, missing key, rate-limited
- "Test connection" button that makes one cheap call
- Quota meter per source: used today and this month vs. the limit
- Database and storage connection status

**2. Target cards**
- Pick cards from the tcgdex catalog with search and set filters; assign grade buckets to each
- This list drives most jobs ("search eBay for every target card") instead of typed keywords

**3. Job builder** (core screen)
- Pick a source; its config form appears automatically
- Query: free keyword, the target card list, or a saved preset
- What to fetch: listings only, details too, images too
- Hard caps on items and API calls
- **Dry run:** fetch one page, show a preview table, estimate total calls. Block the job if it would exceed the remaining quota.
- Save the job as a YAML preset, so runs are reproducible and can go in version control

**4. Field mapping**
- Show a sample raw response; click a field to map it to a column
- Saved per source. Handles inconsistent eBay item-specific names ("Card Number" vs. "Card #").

**5. Schedules**
- Run now, or recurring (e.g. eBay discovery every 6 hours, comps weekly)
- Projected monthly usage across all scheduled jobs, so quota overruns show up before they happen

**6. Run monitor**
- Live progress, calls used, items saved, items skipped as already seen
- Errors grouped by type; rate-limit errors say when the quota resets
- Pause, cancel, resume (safe because stages are idempotent)
- Downloadable logs per run

**7. Data browser**
- Listings table with filters: source, card, graded/raw, date, QC status
- Image thumbnails with QC flags (blurry, glare, stock photo) and manual override; overrides become ground truth for tuning thresholds
- Raw JSON view for any row, for debugging mappings

**8. Export**
- CSV or Parquet, filtered
- Named, dated dataset snapshots, so training runs point to a fixed version

**9. Team features** (needed once storage is hosted)
- Login screen; the user's name shown on everything they create
- Storage panel: database size and file storage usage vs. free-tier limits
- Activity feed: who ran which job, who labeled what, recent errors

### Usability details

- **Presets** for common jobs: "Graded S&V chase cards", "Raw listings under $50", "Refresh stale comps"
- **Validation before running:** missing keys, empty card list, caps over quota
- **Plain error messages:** "PSA daily limit reached, resets at midnight ET; 37 certs queued," not a stack trace
- **Notifications** when a long run finishes or fails
- **Safe defaults:** dry run on by default for new jobs; nothing deletes data, only flags it

### GUI tech

- **Streamlit** for the GUI: all Python, fast to build, easy auto-generated forms
- **Separate background worker** for scraping, so long runs don't freeze the UI and survive closing the tab. Job queue is a table in the database.
- Move to FastAPI + React later only if several people need it at once

A generic web-page adapter (CSS selectors) is possible for sources without APIs. Keep it separate and respect each site's terms and robots.txt; do not scrape eBay sold pages.

---

## Part 2: Storage

### Phase 1: Local

- **Database:** one SQLite file, `data/cards.db`
- **Files:** a local folder that mirrors the future bucket layout
  - `data/store/images/ab/abc123….jpg`
  - `data/store/raw/ebay/2026-10-23/….json.gz`
- **Worker:** runs on one machine; one worker at a time

### Rules that make the later switch easy

1. **Two settings control everything.** All code reads `DATABASE_URL` and `STORAGE_URL` from config.
   - Local: `sqlite:///data/cards.db` and `file://data/store`
   - Hosted: a Postgres URL and `s3://<bucket>` (R2)
   - Use SQLAlchemy for the database and `fsspec` for files; both switch backends from the URL alone.
2. **Store relative keys, never full paths.** The database holds `images/ab/abc123.jpg`, not `C:\Users\…`. Moving to R2 is then just uploading the folder.
3. **Migrations from day one.** Define tables with Alembic even for SQLite; the same migrations build the Postgres schema later.
4. **Team columns now.** `created_by` and `job_id` on every table, even with one user.

### SQLite vs. Postgres differences to watch

- **Locking:** SQLite has no `SKIP LOCKED`; keep one worker locally.
- **Types:** SQLite accepts wrong-typed values that Postgres rejects. Do a test migration into a local Postgres (Docker or a free Neon project) before the real switch.
- **JSON queries:** avoid database-specific JSON functions, or keep them in one helper module.

Running Postgres locally in Docker from the start removes these differences, if someone on the team is comfortable with it.

### Sharing during the local phase

- Each teammate runs their own copy of the code against their own local data.
- Share data as a dated snapshot (Parquet files plus the images folder, zipped) on a shared drive.
- **Never put the live SQLite file in Dropbox or Google Drive.** Concurrent writes will corrupt it.

### When to switch to hosted

Any one of these:
- A second person needs to write data (e.g. labeling)
- The worker needs to run on a schedule without a laptop on
- Local data grows past a few GB, or snapshots are too big to pass around

### Phase 2: Hosted

**Postgres for tables** (listings, cards, labels, comps, QC flags, job runs)
- **Supabase** (recommended): Postgres plus built-in logins, so every label and job run records who did it. Free projects get a 500 MB database and 1 GB file storage, and pause after a week of inactivity; a scheduled scraper keeps it awake.
- **Neon** (alternative): plain Postgres; free plan has 1 GB storage per project.

**Cloudflare R2 for large files** (images, raw API responses, snapshots, embeddings)
- Free tier: 10 GB storage, 1M write operations, 10M read operations per month, free egress. Free egress matters because teammates and training jobs re-download images.
- Beyond the free tier, standard storage is $0.015/GB-month (100 GB ≈ $1.50/month).
- Rough sizing: ~300 KB per photo × ~4 photos per listing → 10 GB holds about 8,000 listings.

### What goes where

| Data | Store | Why |
| --- | --- | --- |
| Listings, cards, labels, comps, QC flags, job runs | Postgres | Queried, filtered and edited by the team |
| Listing images, normalized images | R2, keyed by content hash | Large; dedupes automatically |
| Raw API responses (gzipped JSON) | R2 | 10–30 KB each would bloat the database; rarely read |
| Embeddings, FAISS index | R2 | Large binaries, rebuilt from data |
| Dataset snapshots (Parquet) | R2, named and dated | Fixed versions; DuckDB can query them directly |

Postgres stores only the R2 key for each file.

### Team practices (hosted phase)

- **Logins and roles:** each person signs in; the scraper worker has its own service account; labelers can write labels but not delete listings.
- **Secrets:** API keys and database credentials in a shared password manager or the host's secret settings, never in the repo.
- **Schema changes:** Alembic migrations committed to the repo.
- **Multiple workers:** job queue in Postgres; workers claim jobs with `SELECT … FOR UPDATE SKIP LOCKED`.
- **Attribution:** every row records `created_by` and `job_id`.
- **Backups:** weekly database dump into R2.

### Where things run (hosted phase)

- **Database and storage:** Supabase or Neon, plus R2
- **Scraper worker:** a small always-on machine (cheap VM or free-tier container host); a sleeping laptop misses scheduled jobs
- **GUI:** hosted at a URL, or run locally by each person against the shared database (simpler to start)

### Switch checklist

- [ ] Create the Postgres database (Supabase or Neon)
- [ ] Run Alembic migrations against it
- [ ] Test-migrate a copy of the SQLite data; fix any type errors
- [ ] Run the SQLite → Postgres copy script
- [ ] Create the R2 bucket and upload `data/store/`
- [ ] Change `DATABASE_URL` and `STORAGE_URL`
- [ ] Spot-check that images load from R2 keys in the data browser
- [ ] Turn on logins and set up roles

---

## Build order

1. Adapter contract + Sources screen, with eBay Browse and tcgdex (local storage)
2. Job builder with dry run, plus run monitor
3. Target cards + data browser
4. Schedules, budgets, PSA and sold-comps adapters
5. Field mapping UI, export snapshots
6. Switch to hosted storage, then add team features (logins, storage panel, activity feed)

## Open questions

- Will the whole team use the GUI, or mainly one person? Decides between local Streamlit and a hosted one.
- Who sets up and pays for the always-on worker machine in the hosted phase?
- Docker Postgres locally from the start, or SQLite first?

## Sources

- [Supabase pricing guide 2026 (Jetadmin)](https://www.jetadmin.io/blog/supabase-pricing-2026-guide-to-plans-limits-and-real-world-costs/)
- [Neon: Free plan now 1 GB per project](https://neon.com/blog/neon-free-plan-1-gb-per-project)
- [Cloudflare R2 pricing (Filebase)](https://filebase.com/blog/cloudflare-r2-pricing-costs-savings-and-alternatives-in-2026/)
- [Cloudflare R2 pricing (Spendbase)](https://www.spendbase.co/?p=35561)
