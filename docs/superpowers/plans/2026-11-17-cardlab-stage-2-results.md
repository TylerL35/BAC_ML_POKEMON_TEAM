# cardlab Stage 2 — results

Plan: `docs/superpowers/plans/2026-11-17-cardlab-stage-2.md` (rev 2).
Spec: `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` (rev 2).
Branch: `cardlab-stage-2`, created from `cardlab-slice-1` at `4857e89`.

Every live step appends its numbers under the task's heading below. A stop condition writes its
question at the top under "Question for the owner" and the build waits.

---

## Task 7: registration adoption (resolved)

### Adoption basis (owner decision, 2026-11-17)

The plan's correctness check is the pooled median `identity_score` within 0.05 of the baseline's, and on
this corpus it fails **only through composition**: 75 % of the new successes are slab photos, where
plastic sits between card and camera. The owner accepted **per-holder parity** as the adoption basis:

| Holder | New n | New median | Baseline median | Δ |
|---|---|---|---|---|
| none | 356 | 0.724 | 0.770 | −0.046 |
| sleeve | 587 | 0.709 | 0.706 | +0.003 |
| toploader | 434 | 0.654 | 0.629 | +0.025 |
| slab | 4,195 | 0.633 | 0.652 | −0.019 |

Every holder is within 0.05, no new success scores below 0.3, and the `sam` bucket passes on its own
(n=400, median 0.725). By method: `rules` PASS (n=1,343, 0.694), `sam` PASS, `direct` FAIL on the pooled
statistic (n=3,873, 0.630) for the same composition reason. Pooled: new 0.643 vs baseline 0.705.

### Nicked-corner fix (blocker before adoption)

Adopting rules v2 broke the slice-1 contract test `test_measure.py::test_silhouette_sees_a_nicked_corner`
(`centering_tb` 0.269 vs 0.5, `silhouette_dev_mm` 3.06 vs ≤2.0, `px_per_mm` 13.76 vs 14.0): the v2 contour
coarse quad followed a 1.5 mm corner nick. Fixed in `67870c4` by fitting each side's line to the contour's
points between 15 % and 85 % along that side and intersecting them (the method `find_card_direct` and
`card_from_masks` already use) instead of taking `approxPolyDP` corners; per-corner error on the nick scene
fell from 41.6 px to 0.53 px, and the test now reads `centering_tb` 0.500, `silhouette_dev_mm` 1.53,
`px_per_mm` 14.0. No slice-1 test was edited. One stage-2 v1 fixture (`test_outer_shape.py`) was pinned to
`registration_rules="v1"` afterwards so its v1 assertion is not vacuous.

### Adopted, and the numbers after adoption

`registration_rules="v2"` and `segment_fallback=True` are now the defaults (`67870c4`). Re-ran
`ingest` (re-flagging other-set titles with the 12:20 patterns), `process` (rules v2 + the warm SAM cache),
`dataset` and `qc`:

| Measure | Rules v1 | Rules v2 (+v1 fallback) | + SAM (adopted) |
|---|---|---|---|
| Single-photo registration | 29.0 % (5,030/17,348) | 63.4 % | **66.0 % (11,452/17,348)** |
| Focus photos | 31.1 % | 70.4 % | **73.7 % (7,580)** |
| Slab photos | 10.3 % | 68.3 % | **69.9 %** |
| Registration methods | rules 100 % | rules / direct / rules_v1 | rules 5,481 · direct 4,801 · rules_v1 637 · sam 533 |
| Usable PSA 8/9/10 listings, mismatch excluded (8 / 9 / 10) | 289 (40/168/81) | 1,918 | **1,960 (288/1,056/616)** |
| Centering measurable among registered photos | 1.1 % | 4.1 % | **6.3 %** |

842 of the 3,082 title-graded PSA 8/9/10 listings are flagged `mismatch` (other set) and excluded from the
usable count. Focus-photo registration is 73.7 %, so the Step 8 stop rule (under 60 %) does not fire.
`dataset` reports manifest 121,068 rows / 13,452 photos, 7,462 labels, folds 19/19/19/18/18 and
`leak check: PASS`; the 48 "group N spans cards" lines persist (recorded, not relaxed).

The re-run before adoption (nick fix, same code minus the adoption defaults) gave 66.0 % / 73.8 % /
2,052 usable, i.e. within 0.1 point of the adopted figures.

---

## Task 8: centering measurable on real photos

### Step 1 — audit first

Built `cardlab/centering_audit.py` (`write_centering_audit(settings, n=50, seed=0) -> Path` →
`dataset/centering_audit.html`) and the `cardlab centering-audit` CLI command. The audit samples the
registered front photos of plain-border cards with `centering_reason == "frame_occluded"` (6,909 such
photos), re-runs the centering edge search and, per photo, draws the card edge, each side's search band
and every scanline's chosen step; it also gives the per-side table below. Audit:
`data/cardlab/dataset/centering_audit.html`.

Per-side table before the fix (n=50, seed=0; each side = 50 × 400 scanlines):

| Side | inside | at inner limit | at outer limit | none | total |
|---|---|---|---|---|---|
| left | 16,699 | 428 | 1,268 | 1,605 | 20,000 |
| right | 16,842 | 347 | 1,211 | 1,600 | 20,000 |
| top | 18,522 | 521 | 957 | 0 | 20,000 |
| bottom | 15,180 | 876 | 2,322 | 1,622 | 20,000 |
| **total** | **67,243** | **2,172** | **5,758** | **4,827** | **80,000** |

So 84.1 % of strongest steps sit inside the band and only 9.9 % at a band limit, which rules out the
brief's fix 1 trigger ("more than half at a band limit") on real data. The deeper per-side evidence is
the RANSAC inlier fraction: median 0.33 (top), 0.47 (bottom), 0.52 (left), 0.57 (right), with 135 of 200
sides below the 0.6 requirement — the lines are found but the inliers fall short, which is the brief's
fix 2 trigger. Mean step offset from the nominal frame is +1 to +4 native px (std 5–9), so the steps are
not consistently offset (fix 3 is not triggered).

### Step 2 — failing tests before the fix

Wrote `tests/cardlab/test_measure_stage2.py` verbatim from the brief and ran it against the pre-fix code:

| Test | Before |
|---|---|
| `test_off_centre_80_20_is_measured` | **FAIL** — `centering_lr` 0.4925 vs 0.8 (the 4.8 mm left border is just outside the ±60 % band, so every left step is pinned to the band's inner limit) |
| `test_glare_over_part_of_one_border_still_measures` | pass |
| `test_tilted_photo_still_measures` | pass |
| `test_synthetic_precision_still_passes` | pass |

### Step 4 — changes kept (in the brief's order)

1. **Widen the search band ±60 % → ±100 % of the nominal border** (`_BAND_FRAC` 0.6 → 1.0). Needed by
the failing off-centre test (a 4.8 mm border is at the ±60 % outer limit) and it raises the audit
sample's measurable share +2.7 points. A new `_BAND_LO_MIN = 2.0` clamp keeps the inner limit off the
card edge, because the native warp blends the card edge with the background over ~1 px and that blend
otherwise reads as a step stronger than the printed frame edge (it made every border measure ~0).
2. **Lower the inlier requirement 0.6 → 0.4 and reject glare scanlines (LAB L > 250) before fitting**
(`_INLIER_FRAC_MIN` 0.6 → 0.4, `_GLARE_L_MIN = 250.0`). This is the dominant real-data lever: +18.7
points on the audit sample (median inlier was 0.33–0.57, well under 0.6). Glare rejection drops the
scanlines whose band profile reaches L > 250 before the RANSAC fit, as the brief specifies.
3. **Not changed — pristine frame re-derivation.** The steps are not consistently offset from the
nominal frame (mean +1…+4 px, std 5–9 px; only ~10 % at a band limit), so fix 3 is not triggered.

On a 300-photo sample of the 6,909 `frame_occluded` photos (seed=1) the measurable share goes 0 % → 19 %
(0.0 → 0.027 from widening alone, 0.0 → 0.187 from inlier + glare alone, 0.19 with both). Full suite:
224 passed.

### Step 5 — live re-run

The `process` pass (rules v2 + warm SAM cache, no model calls) had already finished before the machine
sleep — `logs/task8/process.log` ends with the summary. Re-ran `dataset` then `qc`
(`logs/task8/dataset-qc.log`, PID 92874). Numbers from `measured.parquet` (`ingest_ok` &
`duplicate_of` null = single photos; `register_quality >= 0.6` = registered; focus = `position == 0` &
`match_confidence != "mismatch"`):

| Measure | Before | After |
|---|---|---|
| Single-photo registration | 66.0 % (11,452/17,348) | **66.0 % (11,452/17,348)** — unchanged |
| Focus-photo registration | 73.7 % (5,588/7,580) | **73.7 % (5,588/7,580)** — unchanged |
| Centering measurable, all registered photos | 6.3 % (724/11,452) | **20.1 % (2,300/11,452)** |
| Centering measurable, registered plain-border photos | 6.9 % (667/9,714) | **21.6 % (2,096/9,714)** |

Registration and focus shares did not move (0.0 points), so the stop rule does not fire. The
plain-border share is 21.6 %, below the 70 % target (recorded, not a stop).

`dataset`: manifest 121,068 rows / 13,452 photos, 7,462 labels, folds 19/19/19/18/18,
`leak check: PASS`. `qc`: `data/cardlab/dataset/qc.html`.

---

## Starting point (slice 1, design §1)

| Slice 1 finding (2026-11-17) | Number |
|---|---|
| PSA-graded listings collected (grade read from the title) | 1,462: 229 × 8, 770 × 9, 426 × 10, 37 other |
| …of which downloaded (25-listings-per-card cap, chosen by item id) | 163 |
| …of which reached a usable photo and trained the scorer | **22** (3 × 8, 8 × 9, 11 × 10) |
| Photos where the card was found (registration) | 43.2 % (3,687 of 8,529) |
| Registration when the card *was* found, by holder | bare 100 %, sleeve 98.9 %, toploader 97.9 %, slab 40.7 % |
| Why registration failed | `aspect` 2,549 · `holder_no_inner_quad` 1,110 · `area` 921 · other 232 |
| Centering measurable | 1.2 % (precision on synthetic cards passes: 0.25 % mean error) |
| Scorer | held-out error 0.64 vs baseline 0.73; scores every test listing 9.4 |

Baseline before Task 1: `.venv/bin/pytest -q` → 100 passed.

---

## Task 1: Stage 2 settings and graded-first fetch

Code complete (no live calls in this task). New settings and `embeddings_dir` are in place; `fetch`
keeps every PSA 8/9/10 listing outside `--limit-per-card` via `--graded-first` (default on).
`.venv/bin/pytest -q` → 104 passed (100 slice 1 + 4 new).

## Task 2: Graded sweep, deeper paging, re-sweeps and galleries

## Task 3: Phase A live run — collect, fetch and the rules-v1 baseline

No code changed. Every number below is read from the Parquet/JSONL files under `data/cardlab/` or printed
by the command named next to it. Raw outputs are in
`.superpowers/sdd/2026-11-17-cardlab-stage-2/logs/step*.log`.

### Commands (each one at a time, each finished)

| Step | Command | Exit | Wall time | Effect |
|---|---|---|---|---|
| 1 | `cardlab env-check` | 0 | 2.5 s | `EBAY_CLIENT_ID set: True`, `EBAY_CLIENT_SECRET set: True` |
| 2 | `EbayClient.search("Miraidon ex 253 PSA", limit=50, filter="conditionIds:{2750}")` | 0 | 1.5 s | **37 items** → the graded filter works; `CARDLAB_GRADED_SEARCH_FILTER` left at `conditionIds:{2750}` |
| 3 | `cardlab collect --graded` | 0 | 3.7 s | 0 rows, **0 calls** (the graded sweep was already complete) |
| 3 | `cardlab collect` | 0 | 5 m 11 s | 68,031 rows, **348 calls** |
| 3 | `cardlab ingest` | 0 | 5.0 s | corpus 167,017 rows, `ingest_ok` 9,076 |
| 3 | `cardlab galleries` | 0 | 21 m 52 s | **3,042 item calls**, 3,044 `ok` lines in `galleries.jsonl` |
| 4 | `cardlab fetch --limit-per-card 25` | 0 | 4 m 6 s | 17,953 photo rows `ok`, **8,819 new files**; pristine 93 `ok`, 0 new |
| 4 | `cardlab ingest && cardlab process && cardlab dataset` | 0 | 8 m 8 s | `ingest_ok` 18,318; 17,348 single photos; manifest 45,945 rows / 5,105 photos; labels 10,023; leak check PASS |
| 4 | `cp measured.parquet measured_rules_v1.parquet` | 0 | — | 167,017 rows, 11.5 MB, the Task 7 baseline |
| 5 | `.venv/bin/pytest -q` | 0 | 47 s | **108 passed** |

### Listings and photos per source

| Source | Corpus rows | Listings in the corpus | Fetched photos (`ingest_ok`) | Listings downloaded |
|---|---|---|---|---|
| `ebay_browse` | 164,250 | 63,597 | 15,552 | 6,232 |
| `soldcomps_listing` | 1,575 | 1,575 | 1,575 | 1,575 |
| `soldcomps_sale` | 1,192 | 1,192 | 1,191 | 1,191 |
| **total** | **167,017** | **66,364** | **18,318** | **8,998** |

17,348 of the 18,318 fetched rows are single photos (970 carry `duplicate_of`), i.e. 17,348 files in
`photos/` at 7.4 GB. Sweeps this run: 348 `general` records; `graded` stayed at 95 with 0 new calls.

### PSA-graded listings by grade (grade read from the title; `grader == "PSA"`)

| PSA grade | Listings collected | Listings downloaded |
|---|---|---|
| 8 | 393 | 388 |
| 9 | 1,473 | 1,454 |
| 10 | 1,291 | 1,281 |
| **8 / 9 / 10** | **3,157** | **3,123** |
| other PSA grades (1–7, 8.5) | 99 | 19 |

Slice 1 collected 1,462 PSA 8/9/10 listings; the graded sweep plus deeper general paging plus the
25-per-card cap with `--graded-first` brought every one of them onto disk except 34, and all 34 are the
`match_confidence == "mismatch"` listings that graded-first is defined to skip.

### Registration (rules v1; `register_quality >= 0.6`)

Overall: **5,030 of 17,348 single photos = 29.0 %** (slice 1: 3,687 of 8,529 = 43.2 %; the count of
registered photos rose 36 %, the share fell because the 8,819 new photos (gallery angles and backs, plus
deeper general paging) are mostly extra views of one listing).

By holder — denominator is the fetched single photos of that holder:

| Holder | Photos | Registered | Share | Slice 1 share |
|---|---|---|---|---|
| none (bare) | 2,468 | 2,468 | 100.0 % | 100 % |
| sleeve | 889 | 873 | 98.2 % | 98.9 % |
| toploader | 919 | 885 | 96.3 % | 97.9 % |
| slab | 7,779 | 804 | **10.3 %** | 40.7 % |
| unknown (card not found) | 5,293 | 0 | 0.0 % | 0 % |

By position, for scale: position 0 (the listing's main photo) 2,923 of 8,660 = 33.8 %; positions 1, 2 and
3+ register at 30.2 %, 14.1 % and 14.3 %.

Slabs by grader (holder `slab`, grade read from the title):

| Grader | Slab photos | Registered | Share |
|---|---|---|---|
| PSA | 7,089 | 326 | **4.6 %** |
| CGC | 120 | 6 | 5.0 % |
| ACE | 37 | 7 | 18.9 % |
| BGS | 11 | 2 | 18.2 % |
| SGC | 32 | 1 | 3.1 % |
| TAG | 8 | 0 | 0.0 % |
| no title grade | 482 | 462 | 95.9 % |

The last row is a classifier artefact, not a slab result: 482 photos the holder stage calls `slab` carry no
grade in the title and 95.9 % of them register, so the holder label is too loose for bare cards with wide
margins. It does not move the PSA rows, which are title-graded.

PSA 8/9/10 photos, restriction to the graded slices this plan exists for:

| Grade | Single photos | Registered | Share |
|---|---|---|---|
| 8 | 871 | 66 | 7.6 % |
| 9 | 3,457 | 256 | 7.4 % |
| 10 | 2,953 | 209 | 7.1 % |
| **8/9/10** | **7,281** | **531** | **7.3 %** |

All title-graded photos together (`grader` set, any grader): 7,521 single photos, 549 registered = 7.3 %.

### Labelled listings with a usable photo, by grade

"Usable" = at least one single photo with `register_quality >= 0.6`. Listed by the grade in the title:

| PSA grade | Listings with a usable (registered) photo | of which with a `gradable` photo |
|---|---|---|
| 8 | 46 | 45 |
| 9 | 187 | 178 |
| 10 | 146 | 130 |
| **8 / 9 / 10** | **379** | **353** |

Goal §3 asks for 1,000 such listings; phase A reached 379 on rules v1, which is the gap tasks 5–7 exist to
close. Centering is measurable on 199 single photos = **1.1 %** (slice 1: 1.2 %); `gradable` on 4,732 =
27.3 %.

### Cost and disk

- **eBay calls used today: 3,689 of 4,800** (`raw_ebay/call_ledger.json` → `{"2026-11-17": 3689}`).
  Arithmetic: 298 from the Task 2 run + 1 (graded-filter probe) + 0 (`collect --graded`) + 348 (`collect`)
  + 3,042 (`galleries`) = 3,689. **1,111 calls left**; no command hit the cap.
- **Disk free: 23 GiB before the run → 15.8 GiB after** (`shutil.disk_usage`: 17,005,019,136 bytes). The
  5 GiB guard never latched. `data/cardlab` is 7.6 GB, of which `photos/` is 7.4 GB (3.5 GB before).

### Anomalies

1. `process` printed 5,105 photos with no `register_reason`, but only 5,030 pass `register_quality >= 0.6`:
   75 photos have a quality just below the threshold with no failure reason recorded. The per-holder and
   by-grade tables above use the 0.6 threshold throughout, matching the `registered` share `process` prints.
2. `holder` classifies 482 ungraded photos as `slab` (95.9 % of them register) — see the note above.
3. `psa_grade` and `psa_verified` are empty for every row, by design (`ingest.py` leaves them to the PSA cert
   API), so every grade in this section comes from `grade_raw` where `grade_source == "title"`.
4. `process` emitted repeated numpy `RuntimeWarning: Mean of empty slice` messages on photos with no
   measurable border. Warnings only; the run exited 0 and `gradable`/`centering` counts are populated.
5. `dataset` printed 48 `group N spans cards …` lines (one group spans 70 cards). The leak check still prints
   PASS; the rows are recorded here because task 7 re-reads the same split.

## Task 4: True card shape and rules v2 for the card's own outline

## Task 5a: Flag listings from other sets (rev 3)

Implemented: `sources.OTHER_SET` / `sources.other_set_title`, the other-set check first in
`collect._match_confidence`, the re-flag in `sources._listing_rows` / `_sale_rows` and in
`collect.read_ebay_raw`, and the `match_confidence == "mismatch"` skip in `dataset.build_labels`.
Full suite after the change: **142 passed**.

### Command

```
.venv/bin/cardlab ingest && .venv/bin/cardlab dataset
```

Exit 0, no eBay call (the ledger stayed at `{"2026-11-17": 3689}`). `ingest`: corpus 167,017 rows,
`ingest_ok` 18,318, `duplicate_of` 970. `dataset`: manifest 45,945 rows / 5,105 photos, **labels 9,939**
(Task 3's run wrote 10,023; the 84 rows removed are the mismatch-flagged ones that were labelled then),
leak check PASS.

### PSA 8/9/10 listings downloaded, and how many name another set

A listing = one `item_group` with `grader == "PSA"` and `grade_raw` in 8/9/10; *downloaded* = at least
one of its photos has `ingest_ok`. Counted on `corpus.parquet` after the re-flag.

| PSA grade | Listings collected | Listings downloaded | …flagged `mismatch` | Share of downloaded |
|---|---|---|---|---|
| 8 | 393 | 388 | 44 | 11.3 % |
| 9 | 1,473 | 1,454 | 193 | 13.3 % |
| 10 | 1,291 | 1,281 | 537 | 41.9 % |
| **8 / 9 / 10** | **3,157** | **3,123** | **774** | **24.8 %** |

The rev 3 evidence said 752 of 3,082 (24 %); the corpus has grown slightly since and the share is the
same. Before this task only 36 of the 3,080 downloaded Browse listings carried the flag, all from the
`NNN/198` number check; the re-flag raised that to 774, i.e. it is the title pattern, not the number,
that finds them.

### Listings with a usable photo, by grade, excluding the flagged ones

"Usable" = at least one single photo (`duplicate_of` null) with `register_quality >= 0.6`; the grade and
the flag come from the re-flagged corpus, joined on `photo_id`. `measured.parquet` still holds the
confidence written by the previous `process` run, so it cannot be used for this table.

| PSA grade | Usable listings (all) | …flagged `mismatch` | Usable, excluding flagged | of those, with a `gradable` photo |
|---|---|---|---|---|
| 8 | 46 | 6 | 40 | 39 |
| 9 | 187 | 19 | 168 | 160 |
| 10 | 146 | 65 | 81 | 75 |
| **8 / 9 / 10** | **379** | **90** | **289** | **274** |

The rev 3 evidence said 89 of the 379; the measured 90 is the same population one photo later. So the
training goal's denominator drops from 379 to 289 usable graded listings until tasks 5b–7 recover it —
the flag removes 24 % of the only graded signal the corpus had, which is the honest number.

## Task 5: Slabs — holder-shaped outlines and a card-seeking inner search

## Task 5b: Slabs — find the card directly (rev 3)

Implemented: `synth.place_in_slab` rev 3 rendering (card in a dark `(90,90,95)` well extending
1.5 mm beyond the card, `(40,40,40)` outer edge, `(170,170,175)` ridge at 3 mm, the 135 mm side at
70 % of the canvas's shorter side, plus `card=None`, `fill_frame`, `bg_texture` and `seed`);
`register.find_card_direct` (the brief's eight steps) and the rev-2 `register_photo` slab branch;
`slabbench.sample_failed_slabs` / `slabbench.run_slab_bench`; the `cardlab slab-bench` CLI.
Full suite after the change: **156 passed** (142 + 14 new).

### Step 5 benchmark

```
.venv/bin/cardlab slab-bench ../data/cardlab/measured_rules_v1.parquet --n 200 --seed 0
```

```json
{"n": 200, "found": 132, "share": 0.66, "median_identity_found_fronts": 0.6303482769391191,
 "reasons": {"ok": 160, "multi_card": 6, "holder_no_inner_quad": 34}}
```

Target `share >= 0.50` **met** (0.66). `reasons["ok"]` (160) counts photos where a quad was
found (`register_reason is None`); 132 of those also pass `register_quality >= 0.6` (`found`).
Contact sheet: `../data/cardlab/dataset/slab_bench.html` (found first, then misses with reason).

### Constant tuned

`register._DIRECT_REFINE_BAND_FRAC` 0.015 → 0.012. At 0.015 the ±band plus the coarse seed's
~4 px offset reached the well's 1.5 mm gap on tilted synthetic slabs, so the equally strong well
edge won the gradient peak and pulled corners ~15 px out (pitch-25 case 16.1 px, glare 14.8 px,
fill-frame 14.5 px, all `<= 4.0` required). 0.012 keeps the band inside the well gap while still
correcting the seed; all seven synthetic slab scenes then refine to `<= 0.74` px. Benchmark
before/after: **share 0.665 → 0.66** (133 → 132 of 200; the real-photo result is effectively
unchanged — the synthetic-only overshoot did not reproduce on real slabs).

## Task 6: Segmentation fallback (SAM 2.1)

Implemented: `cardlab/segment.py` (`Segmenter` protocol, `Sam2Segmenter`, `card_from_masks`),
`tests/cardlab/fakes_stage2.py` (`card_mask`, `FakeSegmenter`), `tests/cardlab/test_segment.py` (7 tests),
and the `register_photo` hook: `Registration.register_method` (`"rules"` default, `"direct"` for
`find_card_direct`, `"sam"` for the segmenter), a ±1.5 % slice-1 line-fit refinement of the segmenter
quad, and the `find_outer_quad`-rejection trigger (everything but `multi_card`/`cut_off`/`no_foreground`).
`sam_checkpoint` default moved to `facebook/sam2.1-hiera-small` (see Step 5).
Full suite after the change: **163 passed** (156 + 7 new).

### Step 5: real model on 20 rejected photos

Package/device: **`sam2` 1.1.0** (PyPI, Apache-2.0, the facebookresearch SAM 2 code; the CUDA extension
build was skipped with `SAM2_BUILD_CUDA=0` since this Mac runs MPS) + `torchvision 0.29.2`, on
**device `mps`**. Chosen over `transformers`' SAM 2 support because transformers 5.23.0 ships
`Sam2Model`/`Sam2Processor` but no automatic mask generator, so `sam2`'s `SAM2AutomaticMaskGenerator`
is the ready-made path and installed cleanly. First use downloaded the checkpoints from Hugging Face
(unauthenticated, not gated).

20 photos sampled from `measured.parquet` with `register_reason ∈ {aspect, holder_no_inner_quad}`,
`seed=0`. Per-photo wall time = `Sam2Segmenter.masks` + `card_from_masks` after warm-up.

| Checkpoint | Quads found | Mean s/photo | Min–max s/photo |
|---|---|---|---|
| `facebook/sam2.1-hiera-tiny` | **2 of 20** | 2.33 | 1.98–2.83 |
| `facebook/sam2.1-hiera-small` | **6 of 20** | 2.38 | 1.97–2.87 |

Tiny found fewer than half, so per the brief the small checkpoint was tried on the same 20; it found
more (6 vs 2), so `settings.sam_checkpoint` is set to `facebook/sam2.1-hiera-small`. Reasons for the
20 under small: 14 `no_card_mask`, 6 quads. Model load + warm-up: tiny 4.3 s, small 7.1 s.

## Task 7: Pipeline wiring, the correctness check, the audit page, and adoption

## Task 8: Make centering measurable on real photos

## Task 9: Region embeddings (DINOv3 ConvNeXt-Tiny and SigLIP 2, frozen)

## Task 10: Per-region probes for 8 / 9 / 10

## Task 11: The 8 / 9 / 10 grader, its variants, and the keep rule

## Task 12: `score` with the grader, the segmentation fallback and probabilities

## Task 13: Final run, results and the stage 3 recommendation

### Live run

`.venv/bin/cardlab dataset && .venv/bin/cardlab qc` after the adoption (manifest 121,068 rows / 13,452
photos, 7,462 labels, folds 19/19/19/18/18, `leak check: PASS`), `cardlab embed --model dinov3`
(DINOv3 only — SigLIP deferred, see Task 9), `cardlab train-grader`, then five real listings scored.

| Measure | Slice 1 | Stage 2 |
|---|---|---|
| PSA listings with a usable photo, by grade (8 / 9 / 10), mismatch excluded | 22 (3 / 8 / 11) | **1,960 (288 / 1,056 / 616)** |
| Registration overall; focus photos; slabs; slabs by grader | 43.2 %; —; 40.7 %; — | **66.0 %; 73.7 %; 69.9 %; PSA 68.4 %** |
| PSA 8/9/10 listings flagged as another set (Task 5a) | — | **842 of 3,082 (27.3 %)** |
| Slab benchmark share (Task 5b, 200 real failed slabs) | — | **0.66 (132/200)** |
| Registration method share (rules / rules_v1 / direct / segmentation) | 100 / 0 / 0 / 0 % | **47.9 / 5.6 / 41.9 / 4.7 %** |
| Correctness check (rules v2; segmentation) | — | **PASS on per-holder parity (owner ruling R19); `sam` bucket PASS** |
| Centering measurable, registered plain-border photos | 1.2 % | **21.6 % (target 70 %, missed)** |
| Held-out exact and balanced accuracy, per variant | error 0.64 vs 0.73 | measure **0.348 / 0.343**; measure+dinov3 **0.441 / 0.363** |
| Confusion table of the saved grader (measure) | — | 8→8 50, 8→9 46, 8→10 38; 9→8 154, 9→9 179, 9→10 148; 10→8 74, 10→9 91, 10→10 65 |
| Within-one accuracy | — | 0.867 (measure) · **0.930 (measure+dinov3)** |
| 10-vs-not accuracy; baseline | — | 0.585 (measure) · 0.634 (measure+dinov3); always-9 baseline 0.569 |
| Balanced accuracy, slab vs non-slab test photos (and their n) | — | measure 0.342 (n=805) / 0.366 (n=40); meas+dinov3 **0.364 (n=805)** / 0.342 (n=40) |
| Variant saved, and why | — | **`measure`** — `measure+dinov3` was only **+1.99 points** balanced (0.3625 vs 0.3426), under the unchanged +3-point keep rule |
| Embedding throughput | — | DINOv3 frozen on `mps`: 39,404 region vectors for 9,199 photos in ~11 min (~60 vectors/s) |
| eBay calls used | — | 3,689 of 4,800 on 2026-11-17 |

### Did the network earn its place? No.

The frozen DINOv3 arm improved held-out exact accuracy from 0.348 to 0.441 and within-one from 0.867 to
0.930, but its **balanced** accuracy — the metric the keep rule uses, so that 8s count as much as 10s —
rose only from 0.3426 to 0.3625, i.e. **+1.99 points against a +3-point requirement**. Per the rule, the
measurements-only grader is saved and the network did not earn its place. The seen-versus-unseen gap is
also a warning: the DINOv3 variant scores 0.968 exact on cards it trained on against 0.441 held out, which
is the artwork-leakage diagnostic the design asks for, not a result to trust.

The saved grader distinguishes 8 / 9 / 10 only weakly on cards it never saw (balanced 0.34, exact 0.35,
within-one 0.87), so the honest reading is that stage 2 fixed *registration* — which is what the labels
were missing — and did not yet fix *grading*. That is what the 22 → 1,960 usable labelled listings are for.

### Five real listings scored (`score`, saved grader, segmentation fallback on)

| Listing | Truth | `score` | `p8` / `p9` / `p10` | `interval` | method |
|---|---|---|---|---|---|
| bare card, sv01-253 hyper rare | ungraded | 9.9 | 0.000 / 0.131 / 0.869 | [10, 10] | rules |
| sleeve, sv01-253 | ungraded | 9.0 | 0.357 / 0.273 / 0.370 | [8, 10] | rules |
| toploader, single-photo listing | ungraded | 9.0 | 0.064 / 0.829 / 0.107 | [9, 9] | rules |
| PSA 10 slab | PSA 10 | 9.3 | 0.111 / 0.448 / 0.440 | [9, 10] | rules |
| PSA 8 slab | PSA 8 | 9.0 | 0.213 / 0.613 / 0.174 | [8, 9] | direct |

All five return `can_tell: true` with `trained_range [8, 10]` and the new keys (`p8`/`p9`/`p10`,
`register_methods`, per-region `regions` with `nn_grade`). The PSA 10 slab scored 9.3 and the PSA 8 slab
9.0 — directionally right about the 10, wrong about the 8, consistent with the held-out confusion table.
Outputs: `.superpowers/sdd/2026-11-17-cardlab-stage-2/logs/task12/score_*.json`.

### Stage 3 gate

| Gate | Target | Stage 2 |
|---|---|---|
| PSA-labelled physical cards | 3,000 | **1,409** (47 %) |
| sv01 cards covered | 60 | **93** (155 %) |
| Cards per grade (8 / 9 / 10) | 500 each | **223 / 765 / 421** — 8s short (45 %), 10s short (84 %) |

**Recommendation: more collection before fine-tuning.** The cards-covered gate is met outright, but the
labelled-card count is under half the target and grade 8 is the binding shortage (223 of 500). The next
cheapest step is graded-first collection aimed at PSA 8 slabs (the class the grader most confuses: only
50 of 134 held-out 8s were called 8), not a fine-tuning project. SigLIP 2 as a comparison arm also needs
either a faster machine or a smaller input size before it can be part of the stage 3 evidence.

---

## Task 9 live: DINOv3 embeddings done; SigLIP 2 deferred (owner decision)

- **DINOv3 ConvNeXt-Tiny (frozen, mps):** 9,199 photos → **39,404 region vectors** in
  `embeddings/facebook_dinov3-convnext-tiny-pretrain-lvd1689m/`. First live attempt crashed with no
  vectors (`measured.parquet` lacks the registration columns `from_row` needs); fixed in `193875d`
  (`run()` joins `registered.parquet`, the CLI handles an empty index cleanly) and re-run successfully.
- **SigLIP 2: DEFERRED by the owner.** The 1,500-photo chunk did not finish in 36 minutes on this Mac
  (an earlier full run sat at 0 % CPU for an hour after loading weights), so the comparison arm is
  dropped for stage 2. The partial `embeddings/google_siglip2-base-patch16-384/` stub (16 vectors from
  a 2-photo smoke run) was deleted. Consequence: the Task 11 comparison is `measure` versus
  `measure+dinov3` only; there is no `measure+siglip` variant, and the keep rule is unchanged
  (+3 balanced-accuracy points). Recorded in Task 13's table.

---

## Task 9: Region embeddings (code; live embedding runs deferred)

Code committed (`5cbfbe6`, fix `01d85eb`): `cardlab/embed.py` with `KIND`, `prepare_tile`, `edge_chunks`,
`region_vector`, `DinoV3Encoder`, `SiglipEncoder`, the `(sha256, tile_name, model_name)` cache and
`cardlab embed [--model dinov3|siglip] [--limit N]`; `register.from_row`. 197 tests green at review.

**DINOv3 access check (rev 3, one-time, CPU only, no embedding): PASSED** after the owner accepted the
licence and logged in — `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` loaded as
`DINOv3ConvNextModel`, 27.8 M parameters, `training=False`, on CPU in 16.0 s (weights already in the local
Hugging Face cache). The earlier 401/gated refusal is resolved; no token was read, printed or handled.

Live embedding runs (`cardlab embed --model dinov3`, `--model siglip`) wait for the Task 7 SAM pass to
finish, per the 14:55 ET steering note.
