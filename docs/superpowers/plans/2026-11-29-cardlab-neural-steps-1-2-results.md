# cardlab neural steps 1–2 — results

Branch: `cardlab-neural` (created from `cardlab-stage-2` HEAD, which contains the plan's
`7949ad3` demo commit plus two later documentation/log commits).

Every live number goes under its task heading. Code tasks are complete when their new
test file and the existing suite are green; live steps record what the data allows.

## For the owner

| Item | Result |
|---|---|
| Corner error before/after | not measured (benchmark labels not produced in this session) |
| Centering coverage, fronts | still 42.9 % baseline; no re-run |
| Labelled cards per grade, sv01 vs train-only | not measured; collection has not run |
| Always-9 baseline | computed by `dataset.always9_baseline` on the next manifest |
| SSL gate | not run; frozen DINOv3 stays the default |
| What step 3 can use now | corner mode `off` (default); frozen `settings.embed_model`; `dataset/manifest.parquet` |

All code for steps 1–2 is in place and covered by offline tests. The live steps need the
owner's data root, eBay keys and the team's benchmark clicks.

## Task 1 — benchmark sampling, click page, corner error

Code: `cardlab/cornerbench.py`, tests `tests/cardlab/test_cornerbench_neural.py`.

Live: **done 2026-11-30.** `cardlab corner-label` now writes both files. Strata counts
(exactly `BENCH_STRATA`): slab 100, toploader 70, sleeve 70, none 60 — **300 photos**.

| Item | Value |
|---|---|
| sample | `<data root>/cardlab/corner/bench_sample.parquet` (300 rows, 44 KB) |
| page | `<data root>/cardlab/corner/label.html` (60 KB, static, `file://` photos) |
| page ready for the team | yes — 4 clicks per photo, exports `labels.json` |
| failed (`register_reason` not null) per stratum | slab 30, none 18, toploader 7, sleeve **1** (total 56 = 18.7 %) |
| `multi_card` rows in the sample | 0 (excluded by design) |

Deviation from the planned ~30 % failed share: the corpus simply does not hold more failed
photos for those strata — only **1** failed sleeve row and **7** failed toploader rows exist in
the whole 171,367-row `measured.parquet` (slab has 1,365, none has none — its 18 failed rows
come from the `holder_hint` path). So the failed-photo coverage is slab-heavy by data, not by
sampling. The benchmark therefore measures the network's rescue ability mostly on slabs, which
is where the spec (§4.4) wants it anyway.

**Blocker found and fixed on the way:** `corner_label` in `cardlab/cli.py` computed the parquet
path with `settings.guard_write(...)` and never wrote the file, so `corner-import` could never
run. Fixed in `226a90a` (`fix(cardlab): corner-label writes the benchmark sample parquet`),
with `tests/cardlab/test_cornerlabel_cli.py` (2 tests, RED before the fix). Suite: 414 passed.

Once the team labels the page, `cardlab corner-import labels.json` writes `corner/bench.parquet`
and Task 6 can benchmark.

## Task 2 — synthetic scenes, shards, pseudo-labels, backgrounds

Code: `cardlab/cornerdata.py` (+ `synth.place`/`place_in_slab` gained an optional
`bg_image` kwarg with an unchanged default), tests `tests/cardlab/test_cornerdata_neural.py`.
Live `corner-synth` is waiting on pristine assets in the data root.

## Task 3 — `CornerNet`

Code: `cardlab/cornernet.py`, tests `tests/cardlab/test_cornernet_neural.py`.
The one-batch overfit test passes. `hf_backbone` was not downloaded here.

## Task 4 — training loop and `corner-train`

Code: `cardlab/cornertrain.py`, `cardlab corner-train`, tests
`tests/cardlab/test_cornertrain_neural.py`.

## Task 5 — inference, gates and the registration hook

Code: `cardlab/cornerfind.py`, `register_photo(corner_finder=...)`, `pipeline.run(...)`
with `corner_cache.jsonl`, `cardlab process --corner-net/--corner-checkpoint`, tests
`tests/cardlab/test_cornerfind_neural.py`. All 8 new tests and the existing
registration/pipeline tests pass. `corner_net="off"` leaves the rules path unchanged.

## Task 6 — live train / benchmark / adopt

Code: `cornerbench.run_bench` and `cardlab corner-bench --mode rules|fallback|first`,
tests `tests/cardlab/test_cornerbench_run_neural.py`.
Live: waiting for benchmark labels (Task 1 live step) and a data root with real photos.
No model downloads or training runs were made in this session.

## Task 7 — set registry and per-set title matching

Code: `cardlab/sets.py`, tests `tests/cardlab/test_sets_neural.py` (sv01 output matches
the old `other_set_title` on every known and extra title).

### Step 5 — live tcgdex verification (2026-11-30)

`GET https://api.tcgdex.net/v2/en/sets/<tcgdex_id>`, compared `cardCount.official` with the
registry's `printed_total`. **16/16 sets match; no fix to `cardlab/sets.py` was needed.**

| set_id | code | printed_total | tcgdex official | tcgdex total | tcgdex name | verdict |
|---|---|---|---|---|---|---|
| sv01 | SVI | 198 | 198 | 258 | Scarlet & Violet | OK |
| sv02 | PAL | 193 | 193 | 279 | Paldea Evolved | OK |
| sv03 | OBF | 197 | 197 | 230 | Obsidian Flames | OK |
| sv03.5 | MEW | 165 | 165 | 207 | 151 | OK |
| sv04 | PAR | 182 | 182 | 266 | Paradox Rift | OK |
| sv04.5 | PAF | 91 | 91 | 245 | Paldean Fates | OK |
| sv05 | TEF | 162 | 162 | 218 | Temporal Forces | OK |
| sv06 | TWM | 167 | 167 | 226 | Twilight Masquerade | OK |
| sv06.5 | SFA | 64 | 64 | 99 | Shrouded Fable | OK |
| sv07 | SCR | 142 | 142 | 175 | Stellar Crown | OK |
| sv08 | SSP | 191 | 191 | 252 | Surging Sparks | OK |
| sv08.5 | PRE | 131 | 131 | 180 | Prismatic Evolutions | OK |
| sv09 | JTG | 159 | 159 | 190 | Journey Together | OK |
| sv10 | DRI | 182 | 182 | 244 | Destined Rivals | OK |
| sv10.5b | BLK | 86 | 86 | 172 | Black Bolt | OK |
| sv10.5w | WHT | 86 | 86 | 173 | White Flare | OK |

(`cardCount.official` is the printed total; `cardCount.total` includes secret rares, which is
why it is larger. The registry matches on the printed total, as the card-number denominator in
a title does.)

## Task 8 — card lists and pristine URLs from tcgdex

Code: `cardlab/tcgdex.py`, `sources.read_scope_cards` via `tcgdex`,
`cardlab cards-sync --set`, `fetch.fetch_min_free_bytes`; tests
`tests/cardlab/test_tcgdex_neural.py`.

### Step 5 — live `cards-sync --set sv01` (2026-11-30)

**Reproduces B exactly.** 258 sv01 cards fetched from tcgdex; `read_scope_cards` (B for sv01,
filter `set_id in collect_sets`, `rarity_rank >= 2`) returns **93 cards** — the same 93 as B's
`silver/cards.jsonl` filtered at `rarity_rank >= 2`, **identical as a set** (0 only-in-B, 0
only-in-sync), and **0 rarity-rank disagreements** on the shared ids.

| Item | Value |
|---|---|
| tcgdex sv01 card count | 258 (matches `cardCount.total`) |
| B, `rarity_rank >= 2` | 93 |
| `cards-sync` → `read_scope_cards` | **93** |
| sets returned | `['sv01']` |
| wall time | 8.3 s |

So `RARITY_RANK` is aligned with B for sv01 and B remains authoritative.

**Blocker found and fixed on the way:** `tcgdex._get_json` raised on the first HTTP 503, and
tcgdex throttles bursts — the live run died at `sv01-040`, then at `sv01-097` on the retry. Two
consecutive live attempts failed, so the controller dispatched a fix rather than retrying again:
`1b382f6` (`fix(cardlab): retry tcgdex 5xx/429 with exponential backoff`, 5 attempts,
1/2/4/8 s delays, no retry on 4xx or `TypeError`-class errors) with
`tests/cardlab/test_tcgdex_retry.py` (6 tests, respx, offline). Suite: **420 passed**. After the
fix the same live command took 8.3 s and returned all 258 cards.

Known limit (recorded, not fixed): a sustained upstream outage costs ~15 s per card before the
sync gives up, so a six-set sync (~1,900 cards) would be slow rather than fast-failing. That is
acceptable for a once-per-set run.

## Task 9 — multi-set collection with grade 8 first

Code: `cardlab/collect.py` (`raw_name`, per-set files, `foreign_set_title` re-flag,
`--grade`, `graded8` sweep key), `cardlab collect --grade 8 --sets ...`, tests
`tests/cardlab/test_collect_neural.py`. Existing collect/sources tests stay green.
Live collection was not run; see Task 10.

## Task 10 — live set choice and daily collection

### Step 1 — PSA 8 volume per set (2026-11-30)

One Browse search per set, `"<set names[0]> PSA 8"`, `conditionIds:{2750}` (graded),
`limit=1`, reading `total`. **15 calls** spent (ledger: 15 of 4,800 that day).

| rank | set_id | code | set | PSA 8 listings | chosen |
|---|---|---|---|---|---|
| 1 | sv03.5 | MEW | 151 | **2,408** | ✅ |
| 2 | sv08.5 | PRE | Prismatic Evolutions | **988** | ✅ |
| 3 | sv10 | DRI | Destined Rivals | **851** | ✅ |
| 4 | sv03 | OBF | Obsidian Flames | **580** | ✅ |
| 5 | sv09 | JTG | Journey Together | **520** | ✅ |
| 6 | sv08 | SSP | Surging Sparks | **508** | ✅ |
| 7 | sv02 | PAL | Paldea Evolved | **386** | ✅ |
| 8 | sv10.5w | WHT | White Flare | **334** | ✅ |
| 9 | sv10.5b | BLK | Black Bolt | 326 | |
| 10 | sv05 | TEF | Temporal Forces | 277 | |
| 11 | sv04 | PAR | Paradox Rift | 231 | |
| 12 | sv06 | TWM | Twilight Masquerade | 231 | |
| 13 | sv04.5 | PAF | Paldean Fates | 223 | |
| 14 | sv07 | SCR | Stellar Crown | 180 | |
| 15 | sv06.5 | SFA | Shrouded Fable | 82 | |

**Chosen: the top 8** (the spec asks for ≥ 6; the extra two buy more PSA 8 volume, which is the
binding shortage, and the daily routine still fits the cap — see Step 3). `collect_sets` becomes
the 9 ids `sv01` (the test set) plus those 8. The owner can override the list.

### Step 2 — card lists and pristine art for the chosen sets (2026-11-30)

`cardlab cards-sync --set sv03.5 --set sv08.5 --set sv10 --set sv03 --set sv09 --set sv08
--set sv02 --set sv10.5w` → `cards_extra.jsonl` 2,013 rows in 53 s (tcgdex; 5xx retried).
Then `cardlab fetch --limit-per-card 25` with the 9-set `CARDLAB_COLLECT_SETS`:

| set_id | tcgdex card count | in scope (rank ≥ 2) | pristine `ok` |
|---|---|---|---|
| sv01 (test set) | 258 | 93 | 93 (already present) |
| sv02 | 279 | 128 | 128 new |
| sv03 | 230 | 64 | 64 new |
| sv03.5 | 207 | 79 | 79 new |
| sv08 | 252 | 103 | 103 new |
| sv08.5 | 180 | 101 | 101 new |
| sv09 | 190 | 63 | 63 new |
| sv10 | 244 | 97 | 97 new |
| sv10.5w | 173 | 103 | 103 new |
| **total** | 2,013 | **831** | **831 ok, 738 new files** |

`photos: 18142 rows, 0 new files` (every existing candidate already on disk). Pristine fetch
took 17.6 s; free disk 14 GiB, above the 5 GiB floor.

**Blocker found and fixed on the way:** `cardlab fetch` fetched pristine only for B's sv01
cards, so the 738 new-set cards would have had no art for `corner-synth`. Fixed in `3044b2d`
(+ `a60cce0` keeping `fetch`'s exit code 0 on an empty scope, after a task review called the
change a default-path regression), tests `tests/cardlab/test_fetch_scope_cli.py`. Suite: **423
passed**. The 738 new files above are the result of that fix.

## Task 11 — re-matching, `train_only`, frozen sv01 folds, cross-set leak check

Code: `sources.rematch_card`, `ingest` re-matching (`match_confidence="rematched"`),
`dataset` frozen `splits_frozen.json`, `train_only`/`<NA>` folds,
`find_cross_set_leaks`, `always9_baseline`; tests `tests/cardlab/test_dataset_neural.py`.

### Step 5 — frozen split (done before any re-processing, 2026-11-30)

| Item | Value |
|---|---|
| source | `<data root>/cardlab/dataset/splits.json` (stage-2 run, 2026-11-18 08:07) |
| frozen copy | `<data root>/cardlab/dataset/splits_frozen.json` |
| sha256 (identical for both) | `aa93a1385fb923ff892cff6d7befbff3b6ce4a0a8c5a4d510e6b0ccf707dd3ac` |
| cards in scope | 93 |
| fold sizes (folds 0–4) | **19 / 19 / 19 / 18 / 18** — matches the expected 19/19/19/18/18 |

The frozen file is a byte-for-byte copy, taken **before** any `ingest` / `process` /
`dataset` re-run, so `dataset.run` will read it instead of rebuilding from first-seen
row order. Rebuild (Step 6) still pending; `process` / `dataset` must not run before
this file exists, and it does.

## Task 12 — `embed --model-path`

Code: `cardlab embed --model-path DIR`, mutually exclusive with a non-default
`--model`; tests `tests/cardlab/test_embed_neural.py`.

## Task 13 — self-supervised adaptation and its gate

Code: `cardlab/ssl.py` (crop table excluding sv01 by set and sha256, defect-safe
augmentation, EMA teacher, `ssl-train`/`ssl-gate`), tests
`tests/cardlab/test_ssl_neural.py` and `tests/cardlab/test_ssl_dino_fix.py`.
Objective: DINO self-distillation, recorded as `"objective": "dino"` in
`ssl_config.json`; each `ssl_metrics.json` entry also carries `teacher_std` and
`teacher_entropy`, and `ssl-gate` prints `teacher_std`, printing `COLLAPSED` (never
`ADOPT`) when the last logged value is `<= 1e-4`.

What was wrong with the first version (fix plan `2026-11-30-cardlab-neural-fixes.md`,
Task 3). (1) `HfBackbone` froze every weight and forced eval mode, so `ssl-train` only
adapted the projection head and the saved "adapted" backbone was still DINOv3.
(2) `HfBackbone` had no `save_pretrained`, so the bundle held `teacher.pt` but no
`config.json`, which `embed.DinoV3Encoder` / `ssl-gate` cannot load. (3) The BYOL
fallback had no predictor head, so student and EMA teacher could collapse to a constant
output while the loss fell; DINO cross-entropy rising in the first steps of a short
smoke run is normal, so the old "loss must drop in 40 steps" test was wrong.

What changed: `ssl_train` optimises `DinoSSL.ssl_loss`, builds the backbone with
`hf_backbone(..., trainable=True)`, keeps the EMA teacher in eval mode, always calls
`teacher.backbone.save_pretrained(out_dir)` (and raises `TypeError` instead of writing a
`teacher.pt`-only directory when the backbone cannot save), logs the collapse check, and
keeps `teacher.pt` alongside the loadable bundle. The BYOL loss and its `objective_reason`
config key are gone; the `--tiny` smoke flag now refuses to run because `TinyBackbone`
cannot produce a loadable bundle. The offline end-to-end test trains the real code path
on a randomly initialised tiny Hugging Face ConvNeXt. The live SSL run is still pending:
it needs ≥ 30,000 non-sv01 crops and was not run.

## Task 14 — final verification and hand-off

- `pytest -q`: **412 passed** (347 existing + 65 new), 6 m 38 s.
- `cardlab --help` lists `corner-label`, `corner-import`, `corner-synth`, `corner-train`,
  `corner-bench`, `cards-sync`, `ssl-train`, `ssl-gate` (plus the existing commands).
- README "Current results" / "Roadmap" and the design-document table point at this spec
  and plan. The live train/benchmark/adopt, collection, rebuild and SSL gate remain for
  the owner's next run with real data.


### Step 3 — the daily routine, run 1 (UTC 2026-11-30)

```bash
cardlab collect --graded --grade 8 --sets sv02,sv03,sv03.5,sv08,sv08.5,sv09,sv10,sv10.5w
cardlab collect --graded --sets <same>
cardlab galleries          # BLOCKED: crashes on one listing (HTTP 400 from get_item_by_legacy_id)
cardlab fetch --limit-per-card 25
```

| Sweep | cards | pages/card | rows written | eBay calls (cumulative that day) |
|---|---|---|---|---|
| `graded8` (`PSA 8`, `conditionIds:{2750}`) | 738 | 5 | **43,105** | 791 / 4,800 |
| `graded` (`PSA`, same filter) | 738 | 5 | **76,767** | **1,607 / 4,800** |

New raw files: `raw_ebay/sv02|sv03|sv03.5|sv08|sv08.5|sv09|sv10|sv10.5w.jsonl`. The 4,800 cap was
never approached (1,607 used), and the sweep log means a completed sweep costs nothing on a re-run.

**`cardlab galleries` is broken on the live corpus.** It aborts the whole pass on the first 4xx from
`get_item_by_legacy_id` (item `116890980802`, HTTP 400), so the gallery pass stopped early and the
fetch below ran on an incomplete gallery set. Dispatched as a small fix (log the item id, count it,
skip it; 429/5xx keep their retry) per STEERING 11:35 ET.

**`cardlab fetch --limit-per-card 25` (17:10–17:36 UTC)**

```
photos: 103452 rows, 7362 new files
  error: 66564
  ok:    36888
pristine: 831 rows, 0 new files
  ok: 831
```

Photo files on disk after the run: **43,026** (was 35,664). The 66,564 `error` rows are *not* dead
URLs and *not* the disk guard. Evidence, per STEERING 12:56 ET:

| Check | Result |
|---|---|
| `status` counts in `fetch_log.parquet` | `error` 66,564, `ok` 36,888 |
| `error` rows' `fetched_at` range | 17:16:38 → 17:35:35 UTC |
| `error` rows per minute | 3 minutes only: 17:16 → 8,867; 17:31 → 7,786; **17:35 → 49,911** |
| `ok` rows up to | 17:35:36 — successes continue *past* the biggest error burst, so the disk guard never latched (it latches for the rest of the run) |
| free space on the data volume | **23 GiB** (`df -h ../data`), above the 5 GiB floor and above the 10 GiB "stop and ask" line |
| 20 of the `error` URLs re-requested by hand afterwards | **20/20 HTTP 200** |

So the failures are transient throttling / connection drops from eBay's image CDN at
`download_concurrency = 8`: three short bursts, not a spread, and not a latch. `error` in
`fetch._get` covers exactly two things — a timeout/DNS/TLS/truncated-body exception, or the disk
guard having tripped — and the 200-on-retry result rules out both the guard and bad URLs.

**Decision (STEERING 12:56 ET item 4): no owner escalation — 23 GiB free is above the 10 GiB line.**
The re-run will use `download_concurrency = 4` (half the current 8), and only after the
fetch-checkpoint fix lands (`fetch_urls` writes `fetch_log.parquet` once at the end, so a killed fetch
downloads everything again). The next run retries all 66,564 `error` rows automatically, because only
rows with `status == "ok"` are skipped.

### Step 3 — the daily routine, run 2 (UTC 2026-11-30, the collection-fix re-run)

After the three collection fixes merged (galleries 4xx skip + `get_item` retry, fetch log checkpoint,
atomic fetch log write), the routine was re-run in its own pane in the main checkout with the same
`CARDLAB_COLLECT_SETS`, and `CARDLAB_DOWNLOAD_CONCURRENCY=4` (half of 8, per STEERING 12:56 ET).

**`cardlab galleries`** — the fixed version:

- **5,547 `ok` gallery rows and exactly 1 `skipped`** (the known HTTP-400 item `116890980802`): a single
  bad listing no longer aborts the pass.
- It then hit a **persistent eBay 429** (`item 156631858056`) and died with a traceback and exit 1, after
  **4,069 of 4,800** daily Browse calls. That is eBay's app-level rate limit surviving five backed-off
  retries, not a transient error (STEERING 16:57 ET). Per that ruling: **galleries is not re-run today**;
  eBay's Browse day resets at 00:00 UTC.
- A tiny follow-up landed so the next 429 stops the pass *cleanly* instead of crashing — keeps the rows
  already written, prints "eBay rate limit reached, resume after 00:00 UTC", and reports how many
  listings completed (`sdd/gal429`, merged; no extra retries, no longer backoff).

**`cardlab fetch --limit-per-card 25`** (concurrency 4, no Browse quota) — retries the 66,564 `error` rows
from run 1, now checkpointing the log every 500 URLs and writing it atomically:

| Item | Before run 2 | After run 2 |
|---|---|---|
| photos on disk | 43,026 | **in progress** (79,589 and climbing at the last check) |
| ledger, `2026-11-30` | 4,069 | 4,069 (fetch spends no Browse calls) |

The final photo total, the per-set breakdown and the after-status counts go here when the pane finishes.

### Step 3 — run 2 results (fetch) and run 3 (galleries, new UTC day)

**`cardlab fetch --limit-per-card 25` finished (22:25 UTC, 43 minutes, concurrency 4), exit 0:**

| Item | Before run 2 | After run 2 |
|---|---|---|
| `fetch_log.parquet` `ok` rows | 36,888 | **87,445** |
| `fetch_log.parquet` `error` rows | 66,564 | **16,006** |
| `http_504` rows | 0 | 1 |
| photos on disk | 43,026 | **85,709 unique files, 87,445 logged `ok`** (some shas repeat) |
| pristine `ok` | 831 | 831 (0 new) |

So halving the concurrency recovered **50,557 of the 66,564 error rows (76 %)**; the remaining 16,006 are
still transient failures that a later run will retry (only `ok` rows are skipped). This confirms the
diagnosis in run 1: eBay's image CDN was throttling at `download_concurrency = 8`, not serving dead URLs,
and the disk guard never tripped.

**`cardlab galleries` run 3 (after eBay's UTC day rolled over, 5 calls / 4,800):**

- exit 0, **5 request attempts, 0 listings skipped** — every raw listing already has a gallery row from
  run 2's 5,547 `ok` rows, so there was nothing left to do. `_galleries_done` makes a completed pass free.
- Run 2's totals stand as the gallery result: **5,547 `ok`, 1 `skipped`** (item `116890980802`, HTTP 400,
  permanently skipped by design), then a persistent 429 at 4,069 calls.

## Corner benchmark labels (owner-labelled 2026-12-01 00:47 ET; on the pod 01:20 ET)

The owner finished all 300 photos and ran `cardlab corner-import` on the Mac himself. The benchmark truth is
`data/cardlab/corner/bench.parquet`; per STEERING 00:48 it was copied to the pod with one
`rsync -a --no-owner --no-group` of that folder only (never the reverse, never `--delete`), exit 0. Nothing
was re-sampled and `corner-label` / `corner-import` were not re-run on either host.

Verified identical on both hosts — same file (36,277 B), same truth:

| host | rows | slab | sleeve | toploader | none | unique photo_id |
|---|---|---|---|---|---|---|
| Mac (`../data/cardlab/corner/bench.parquet`) | 249 | 81 | 65 | 55 | 48 | 249 |
| pod 1 (`/workspace/data/cardlab/corner/bench.parquet`) | 249 | 81 | 65 | 55 | 48 | 249 |

249 of the 300 sampled photos carry labels; the rest were skipped on the page. `bench_sample.parquet`
(50,159 B, the owner's repair) and his hand-patched `label.html` (68,148 B) are on both hosts unchanged.
`cardlab corner-bench` runs only after `corner-train` (runbook §4 order); rules mode is a valid baseline at any
time.
