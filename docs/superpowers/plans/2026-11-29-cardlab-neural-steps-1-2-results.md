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

Live: **done 2026-12-01.** `cardlab corner-label` now writes both files. Strata counts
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
Live tcgdex total verification (plan Step 5) was **not** run in this session; the
`printed_total` / `tcgdex_id` table is recorded in `cardlab/sets.py` and must be checked
on the next live run.

## Task 8 — card lists and pristine URLs from tcgdex

Code: `cardlab/tcgdex.py`, `sources.read_scope_cards` via `tcgdex`,
`cardlab cards-sync --set`, `fetch.fetch_min_free_bytes`; tests
`tests/cardlab/test_tcgdex_neural.py`.
Live `cards-sync --set sv01` (93 in-scope cards) was not run here.

## Task 9 — multi-set collection with grade 8 first

Code: `cardlab/collect.py` (`raw_name`, per-set files, `foreign_set_title` re-flag,
`--grade`, `graded8` sweep key), `cardlab collect --grade 8 --sets ...`, tests
`tests/cardlab/test_collect_neural.py`. Existing collect/sources tests stay green.
Live collection was not run; see Task 10.

## Task 10 — live set choice and daily collection

Waiting on eBay keys and the owner's run. No live calls were made in this session.

## Task 11 — re-matching, `train_only`, frozen sv01 folds, cross-set leak check

Code: `sources.rematch_card`, `ingest` re-matching (`match_confidence="rematched"`),
`dataset` frozen `splits_frozen.json`, `train_only`/`<NA>` folds,
`find_cross_set_leaks`, `always9_baseline`; tests `tests/cardlab/test_dataset_neural.py`.

### Step 5 — frozen split (done before any re-processing, 2026-12-01)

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
`tests/cardlab/test_ssl_neural.py`. Objective note: the smoke-run loss uses BYOL
(recorded in `ssl_config.json` with the reason); DINO cross-entropy rose in the first
steps on a tiny batch, which spec 5.3 explicitly allows switching away from.
Live training needs ≥ 30,000 non-sv01 crops and was not run.

## Task 14 — final verification and hand-off

- `pytest -q`: **412 passed** (347 existing + 65 new), 6 m 38 s.
- `cardlab --help` lists `corner-label`, `corner-import`, `corner-synth`, `corner-train`,
  `corner-bench`, `cards-sync`, `ssl-train`, `ssl-gate` (plus the existing commands).
- README "Current results" / "Roadmap" and the design-document table point at this spec
  and plan. The live train/benchmark/adopt, collection, rebuild and SSL gate remain for
  the owner's next run with real data.

