# cardlab Slice 1 — real-corpus run and results

**Task 17.** Run slice 1 on the real corpus, score five listings, record every milestone, evaluate
spec §19, and order the next steps. Nothing in this file was computed from memory: every number is read
from the Parquet files under `data/cardlab/` or printed by a `cardlab` command.

---

## Question for the owner (blocking — the build stopped here)

Spec §19 trigger #1 fires: registration success is **43.2 %** against the <60 % trigger, so §19 says the quad
method, not the dataset, is the problem. **Do you want the next session to begin with a stage-2 registration
fix — before any of N1–N8 — and do you accept slice 1 as recorded in this file otherwise?**

Three residuals are recorded but not closed, so the answer can weigh them:

1. A multi-card listing whose title carries no lot word cannot be refused by the title rule that now refuses
   `lot|bundle|joblot|playset` titles. The deferred QC photo-grid audit is what tells you how often that
   happens.
2. Centering is measurable on only **1.2 %** of fetched photos (M3 wants ≥90 %). The measurement code passes
   its synthetic precision check (mean error 0.25 % vs the ± 0.50 % target), so this is a coverage problem in
   stage 3, adjacent to the stage-2 work rather than a separate project.
3. `holder = "unknown"` is not a scorer one-hot; it is masked today only because unknown-holder photos never
   register. If stage 2 makes them register, the scorer's feature set needs that column.

---

## For the owner

- The `EBAY_CLIENT_SECRET` in `.env` had a stray space. It was fixed in place and the fixed value works
  (the token endpoint returned 200; `env-check` reports both key names `True`). A copy of `.env` was
  written to `/tmp`; that copy has been deleted and `/tmp` now contains no `.env` copy. No key value has
  been read, printed, logged, or committed anywhere in this task.
- **The slice-1 build stops here on a spec §19 revision trigger.** Registration success is **43.2 %**
  (trigger: <60 %), so §19 says "the quad method, not the dataset, is the problem — stop and fix stage 2".
  Details in the §19 table below.

QC grid audit: pending owner review

---

## Controller ruling (Step 1)

The derived `*.parquet` files were **not** deleted and the chain was **not** re-run from scratch. The
state on disk was produced by the same code minutes before this task; re-running
`fetch/ingest/process/dataset/qc/train` in place verifies idempotency. `fetch` reported **0 new files**
(photos and pristine both), as required. One consequence is visible in the scorer section: the saved
`models/scorer-*` bundle was stale (trained 02:43 on 11 labelled listings), while the dataset had been
refreshed at 03:33 to 22 labelled listings; the in-place `train` re-run regenerated the bundle on the
current manifest, and the numbers below are the fresh ones.

### Chain run log (in place, each step allowed to finish)

| Command | Result | Wall time |
|---|---|---|
| `fetch --limit-per-card 25` | photos 8,833 rows **0 new files**; pristine 93 rows **0 new files** | 2.7 s |
| `ingest` | corpus 94,072 rows → `corpus.parquet`; `ingest_ok` 9,062; `not_fetched` 85,009; `no_url` 1; `duplicate_of` set 533 | 3.3 s |
| `process` | stages 2–5; fetched single photos 8,529; registered 43.2 %; gradable 40.7 % | **4 m 58 s** |
| `dataset` | manifest 33,453 rows / 3,717 photos; labels 5,094; by_card folds 19/19/19/18/18; leak check PASS | 7.0 s |
| `qc` | `dataset/qc.html` + 257 sample thumbnails | 26 s |
| `train` | scorer bundle `models/scorer-2026-11-17` (see metrics below) | **3.6 s** |

Full test suite after the run: **99 passed** (`.venv/bin/pytest -q`).

---

## Milestones (spec §15)

| # | Target | Measured | Verdict |
|---|---|---|---|
| M0 | every known URL fetched or explained; sha256+phash on every file | fetch log 8,833 photos + 93 pristine, all `status=ok`, **0 new** on re-run; sha256/phash non-null on all 8,833 rows | **PASS** |
| M1 | ≥1,500 listings across ≥30 cards; sha256 every row; provenance complete | corpus 94,072 rows; **5,011 listings** with bytes (`ingest_ok`) across **93 cards** (36,090 distinct item_ids total); sha256+phash on all 9,062 fetched rows (the 85,009 `not_fetched` rows have no bytes to hash) | **PASS** |
| M2 | ≥80 % of fetched single-card photos reach `register_quality ≥ 0.6`, per holder | overall **43.23 %** (3,687/8,529). Per holder — denominator is fetched single photos of that holder: none 100 % (2,024/2,024), sleeve 98.9 % (633/640), toploader 97.9 % (614/627), slab **40.7 %** (416/1,022), unknown **0 %** (0/4,216) | **FAIL** (overall 43.2 % < 80 %; the failure concentrates in slabs — 40.7 % — and in photos whose card was never found — unknown, 0 of 4,216) |
| M3 | centering measurable on ≥90 % of registered non-full-art photos; precision check | centering measurable on **104** photos = 1.2 % of fetched single, 2.8 % of registered (3,717). Synthetic precision check: **PASS** (mean abs error 0.25 % vs ±0.50 % target; p95 0.54 % reported, not rounded). The test-retest check is next-step N4, not slice 1, so only the synthetic check is reported here | **FAIL** (coverage 1.2 % ≪ 90 %) |
| M4 | tile rows and masks for every gradable photo | 3,471 gradable photos; 33,453 tile rows = 3,717 registered photos × 9 regions (`corner_tl..surface_art`); every region present | **PASS** |
| M5 | border and silhouette scores on ≥95 % of gradable photos | silhouette ≥1 score on 3,386/3,471 = **97.6 %**; border ≥1 score on 2,937/3,471 = **84.6 %** (foil cards and `surface_art` have no border score) | **FAIL** on border (84.6 % < 95 %), PASS on silhouette |
| M6 | manifest, `by_card` split, QC from one command; leak check passes | `dataset` emits manifest + `by_card` (93 cards, folds 19/19/19/18/18) + labels; `qc` emits the report; **leak check PASS** | **PASS** |
| M7 | (next step) ≥200 verified PSA **or** ≥500 rubric labels joined to gradable tiles | current: **0** labels at rank ≥2; 127 rank-1 labels on gradable tiles (234 label rows in the manifest, 22 physical groups) | not in slice 1 |
| M8 | `score` answers any sv01 listing; beats most-common-grade baseline | all five scored listings returned a score; `beats_baseline = true` (held-out MAE 0.6408 vs baseline 0.7273, strict `< 0.95 ×` threshold). `beats_baseline` **flipped** false→true this run: Task 15's bundle had `false` on 11 labelled listings (0.4917 vs 0.3636); this run has `true` on 22 (0.6408 vs 0.7273) | **PASS** (marginal; 22 labelled listings) |

---

## Scorer (newest bundle `models/scorer-2026-11-17`)

`metrics.json` (full, verbatim):

```json
{"n_listings": 22, "n_point_labels": 22, "n_range_labels": 0, "mae_heldout": 0.640819964349376,
 "within_one_heldout": 0.8636363636363636, "baseline_mae": 0.7272727272727273, "beats_baseline": true,
 "mae_seen": 0.6363636363636364, "spearman_raw": NaN, "by_holder": {"slab": 0.6887755102040815,
 "sleeve": 0.585434173669468, "toploader": 0.35714285714285765}, "slab_mae": 0.6887755102040815,
 "raw_spearman": NaN, "model_name": "hgb"}
```

- `trained_range = [8.0, 10.0]`; `label_basis = [1]` (title-declared grades only); `model_name = "hgb"`
  (HistGradientBoostingRegressor); `residual_q80 = 0.833…` (this is the interval half-width).
- **`beats_baseline` flip:** the bundle saved by Task 15 reported `false` (n_listings 11, held-out MAE
  0.4917 vs baseline 0.3636); this run's in-place `train` on the current manifest reports `true`
  (n_listings 22, held-out MAE 0.6408 vs baseline 0.7273). The flip is the dataset, not the model — the
  03:33 dataset attached more labels than the stale 02:43 bundle saw.
- The 22 labelled listings carry grades **8.0 (×3), 9.0 (×8), 10.0 (×11)** — all point labels, zero
  range labels — on 16 cards, by holder slab 14 / sleeve 7 / toploader 1. There are no labels below 8 and
  none on raw (holder=none) cards.

### Label counts by type and rank

| Cut | Counts |
|---|---|
| `labels.parquet` (5,094 rows) by `label_type` | `psa_grade` 3,593; `other_grade` 1,501 |
| by `label_source_rank` | rank 1 = 5,094 (all); `grade_source` = `title` for all 5,094 |
| corpus `label_source_rank` | rank 1 = 5,094; rank 0 = 88,978 (no label) |
| label `value` range | 4.5 … 10.0 (mode 9.0 ×2,373, then 10.0 ×1,612) |
| attached to manifest tiles | 234 rows carry `label_lo`, of which **127** are gradable (22 physical groups) |

The 5,094 title labels live almost entirely on slab listings whose photos did **not** register
(`aspect` / `holder_no_inner_quad`), so only 22 listings' labels reach the manifest.

---

## Funnel (denominator = 8,529 fetched single photos)

| Stage | Count | Share |
|---|---|---|
| corpus rows (discovered) | 94,072 | — |
| fetched photos (`ingest_ok`) | 9,062 | — |
| duplicates flagged | 533 | — |
| fetched single photos | 8,529 | 100.0 % |
| registered (`register_quality ≥ 0.6`) | 3,687 | 43.2 % |
| measurable centering | 104 | 1.2 % |
| gradable | 3,471 | 40.7 % |

### By holder

| Stage | unknown | none | sleeve | toploader | slab | missing | total |
|---|---|---|---|---|---|---|---|
| discovered | 4,216 | 2,024 | 640 | 627 | 1,022 | 85,543 | 94,072 |
| downloaded | 4,216 | 2,024 | 640 | 627 | 1,022 | 533 | 9,062 |
| registered | — | 2,024 | 633 | 614 | 416 | — | 3,687 |
| gradable | — | 1,924 | 606 | 545 | 396 | — | 3,471 |

### Register-reason table (fetched single photos; NaN = ok)

| Reason | Count | Share of 8,529 |
|---|---|---|
| ok (registered) | 3,717 | 43.6 % |
| `aspect` | 2,549 | 29.9 % |
| `holder_no_inner_quad` | 1,110 | 13.0 % |
| `area` | 921 | 10.8 % |
| `angle` | 140 | 1.6 % |
| `multi_card` | 87 | 1.0 % |
| `no_foreground` | 3 | 0.04 % |
| `not_convex` | 2 | 0.02 % |

Reconciliation: the table's `ok = 3,717` counts every quad found (`register_reason == None`), while the
funnel's `3,687` is the subset of those quads with `register_quality ≥ 0.6` — 30 quads fall below the
0.6 bar, so the two numbers differ.

Gradable reasons: ok 3,471; `register` (registration failed) 4,842; `resolution` 121; `blur` 95.
Centering reasons: measurable 104; not measured 4,812; `frame_occluded` 3,123; `is_back` 376;
`low_resolution` 114.

- Centering-measurable share: **104 / 8,529 = 1.2 %** (2.8 % of the 3,717 registered photos).
- Duplicate rate: **533 / 94,072 = 0.6 %**, pointing at 270 distinct originals (flagged, never dropped).
- Split/leak verdict: **PASS** — no `group`, `sha256`, or `phash_cluster` appears in more than one of
  the 5 `by_card` folds (33,453 manifest rows, 3,717 photos, 34,340 physical groups, 1,448 in the
  manifest).

---

## Five scored listings (each `cardlab score <id>`, JSON verbatim; `regions` map trimmed to a compact per-region summary)

Trimmed representation: the top-level fields are verbatim; the 18-entry `regions` object is collapsed to
"front"/"back" maps of `region → {photo, border(anomaly_border), silhouette(anomaly_silhouette)}` with
values rounded to 2 dp, and non-gradable regions omitted.

**1. Bare card — `128052210471`** (Meowscarada 015/198, holder none, in scope)
```json
{"score": 9.4, "interval": [8.5, 10.0], "trained_range": [8.0, 10.0], "can_tell": true, "reason": null,
 "label_basis": [1], "centering": {"lr": 0.496, "tb": 0.403}, "holder": "none", "card_id": "sv01-015", "in_scope": true}
```
front: corner_tl{0,0.11,1.0} corner_tr{0,0.04,1.0} corner_bl{0,0.0,1.0} corner_br{0,0.0,1.0} edge_t{—} edge_l{0,0.0,1.0} edge_r{0,0.0,0.0} edge_b{0,0.0,1.0} surface_art{0,null,null}
back: corner_tl{1,0.1,1.0} corner_tr{1,0.01,1.0} corner_bl{1,0.7,1.0} corner_br{1,0.11,1.0} edge_l{1,0.14,0.0} edge_r{1,0.0,1.0} edge_b{1,0.1,0.81} surface_art{1,null,null} (edge_t not gradable)

**2. Sleeved — `137653373903`** (Spidops ex 019/198, holder sleeve, in scope)
```json
{"score": 9.4, "interval": [8.5, 10.0], "trained_range": [8.0, 10.0], "can_tell": true, "reason": null,
 "label_basis": [1], "centering": {"unmeasurable": "frame_occluded"}, "holder": "sleeve", "card_id": "sv01-019", "in_scope": true}
```
front: corner_tl{1,null,0.83} corner_tr{0,null,1.0} corner_bl{1,null,0.57} corner_br{1,null,0.7} edge_t{0,null,1.0} edge_l{0,null,1.0} edge_r{0,null,1.0} edge_b{0,null,1.0} surface_art{0,null,null}
back: no gradable regions (no back photo)

**3. Slab — `117401417566`** (Skeledirge 038/198, holder slab, in scope)
```json
{"score": 9.4, "interval": [8.5, 10.0], "trained_range": [8.0, 10.0], "can_tell": true, "reason": null,
 "label_basis": [1], "centering": {"unmeasurable": "frame_occluded"}, "holder": "slab", "card_id": "sv01-038", "in_scope": true}
```
front: corner_tl{0,1.0,1.0} corner_tr{0,0.0,1.0} corner_bl{0,0.18,1.0} corner_br{0,0.0,1.0} edge_t{0,0.02,0.0} edge_l{0,0.28,0.0} edge_r{0,0.0,0.0} edge_b{0,0.0,0.0} surface_art{1,null,null}
back: no gradable regions

**4. Single photo — `128046230652`** (Spidops ex 019/198, one photo, holder none, in scope)
```json
{"score": 9.4, "interval": [8.5, 10.0], "trained_range": [8.0, 10.0], "can_tell": true, "reason": null,
 "label_basis": [1], "centering": {"unmeasurable": "frame_occluded"}, "holder": "none", "card_id": "sv01-019", "in_scope": true}
```
front: all four corners + all four edges gradable (silhouette 1.0), `surface_art` not gradable (reason `blur`)
back: no gradable regions (single photo)

**5. Lot (multi-card) — `117465499263`** (Arboliva 023/198, "MISCELLANEOUS CARDS & PRODUCTS", in scope)
```json
{"score": 9.4, "interval": [8.5, 10.0], "trained_range": [8.0, 10.0], "can_tell": true, "reason": null,
 "label_basis": [1], "centering": {"unmeasurable": "frame_occluded"}, "holder": "none", "card_id": "sv01-023", "in_scope": true}
```
front: corner_tl{0,0.23,1.0} corner_tr{0,0.06,1.0} corner_bl{0,0.0,1.0} corner_br{0,0.0,1.0} edge_t{0,0.11,1.0} edge_l{0,0.02,1.0} edge_r{1,0.48,0.0} edge_b{0,0.0,1.0} surface_art{0,null,null}
back: no gradable regions

Observations: all five return the same **9.4** because the model was trained on grades {8,9,10} and the
top of the range dominates; every interval is `[8.5, 10.0]`. The lot listing was scored as a single bare
card (its `multi_card` flag from the pipeline is not surfaced by `score`). Only the bare card had
measurable centering.

---

## Spec §19 revision triggers — verdicts

| # | Trigger | Measured value | Verdict |
|---|---|---|---|
| 1 | <60 % registration success | **43.2 %** (3,687/8,529) | **FIRES** — stop and fix stage 2 (the quad method) |
| 2 | `by_card` vs `by_photo` gap > 30 % | no `by_photo` split exists in slice 1 (it is next-step N4) | **not evaluable** — slice 1 builds only `by_card` |
| 3 | centering precision test fails | synthetic check PASS: mean 0.25 % (target ±0.50 %); p95 0.54 % (reported, not rounded) | does not fire (the method is accurate; the corpus gap is coverage, not arithmetic) |
| 4 | PSA approval denied | no PSA approval requested; no `psa_api` (rank 3) labels used — `label_basis=[1]` | **does not fire** — not applicable (no PSA approval was requested) |
| 5 | eBay access lost | `env-check` both names `True`; token 200; fetch, smoke and 5 score calls all succeeded | does not fire |
| 6 | framed subset too small for RQ1 | centering measurable on **104** photos (1.2 %); `frame_occluded` 3,123 | **FIRES** — add framed cards from a second set (P2) before any centering work |
| 7 | inner quad wrong on >10 % of audit sample for a holder | human audit **deferred** (QC grid audit pending owner review); machine proxy `holder_no_inner_quad` = 1,110/8,529 = **13.0 %** | **deferred** — the proxy measures a **missing** inner quad, not a wrongly placed one, so it cannot substitute for the audit |
| 8 | first scorer does not beat the baseline | `beats_baseline = true` (0.6408 < 0.95 × 0.7273) | does not fire (marginal: 22 listings, grades {8,9,10}) |
| 9 | held-out error much worse than seen error | held-out 0.6408 vs seen 0.6364 (gap 0.4 %) | does not fire |

**Two triggers fire** (§19 #1 and #6), and #7 is deferred pending the owner's audit. §19 #1 is a
build-stopping trigger; the fix (registration) is a stage-2 change that precedes any N-step.

---

## Top three error patterns seen in the data

1. **Registration is dominated by `aspect` (29.9 %) + `holder_no_inner_quad` (13.0 %) + `area` (10.8 %) —
   53.7 % of fetched single photos never register.** The QC sample grid shows the concrete cause: seller
   photos with the card at a perspective angle, non-card content (hands, table, multiple cards), and
   holders whose inner quad is obscured — each rendered as `register: 0.000 (aspect)`,
   `(holder_no_inner_quad)`, or `(area)`. This is the §19 #1 failure and the single largest yield loss.
2. **Centering is absent because the pristine frame does not line up with seller photos, not because the
   arithmetic is wrong.** Only 104 photos are centering-measurable; 3,123 are `frame_occluded` and the
   synthetic precision check passes (0.25 % mean error). The QC report's own words: "the measurement code
   is accurate … the missing values are a scene problem, not an arithmetic one." This is the §19 #6
   failure.
3. **The label pool is top-heavy and almost never reaches a tile.** 5,094 title labels exist but only 22
   physical groups (grades 8/9/10 only, holders slab/sleeve/toploader) reach the manifest, because the
   labelled slab listings are the very photos that fail registration. The scorer's own metrics record no
   per-listing held-out predictions, so the worst buckets are used instead: `register` (4,842 of 8,529
   non-gradable) and, among holders, slab MAE 0.689 (worst) vs sleeve 0.585 / toploader 0.357 (toploader
   n=1, not meaningful). Result: a scorer with `trained_range [8.0, 10.0]` that can only say 8.5–10.

---

## Recommended order for N1–N8

The §19 #1 stop (fix stage-2 registration) precedes all of these — it is not one of N1–N8 but it gates
everything, since 53.7 % of photos never register and every downstream stage inherits that loss.

1. **N1 — human rubric labels.** The scale is `[8.0, 10.0]` with 22 point labels, zero below 8 and zero
   on raw (holder=none) cards; only human labels can stretch the scale down and cover the bare cards PSA
   never grades.
2. **N4 — full QC, test-retest centering, `by_photo` split, the trainable gate.** There is no `by_photo`
   split to measure the §19 #2 memorisation gap today, and 127 gradable labels are far below the
   "trainable" bar; N4 makes the dataset honest enough to trust any later scorer.
3. **N5 — `getItem` galleries and back-photo prioritisation.** Four of the five scored listings had no
   gradable back view, and the back is the cheapest defect signal; more views per card is the fastest way
   to raise gradable coverage once registration is fixed.
4. **N2 — `anomaly_render`.** The gross-damage scorer only matters once N1 supplies damaged-card labels;
   with no labels below 8 it has nothing to learn from.
5. **N3 — `anomaly_patch`.** Localised surface defects build on N2's patch memory bank, so it follows N2.
6. **N6 — learned image features per region.** Worth it only after N1/N4 provide enough labelled,
   honestly split data to fit them; today's 22 listings would overfit instantly.
7. **N8 — PSA cert verification at volume.** It upgrades title grades to verified ones, but PSA covers
   only slabbed high grades, so it cannot fix the coverage problem N1 addresses — after N1.
8. **N7 — a second set held out entirely.** The real generalisation test, but it needs a scorer and a
   split that are stable first; held-out ≈ seen error today (0.6408 vs 0.6364) is uninformative at n=22.

---

## Smoke test and fixture note (owner steering)

Four smoke-test answers, verbatim:

- search returns `additionalImages` — **TRUE** in both the default and `EXTENDED` fieldgroups (contrary
  to the spec's 2026-11-14 note that only `getItem` carries them);
- `get_item` reports **3 images** for the sampled listing;
- `conditionDescriptors` exposes only **`Card Condition`** — no grader, grade or cert number anywhere —
  so slice 1 has no descriptor-based labels;
- the eBay token request returns **200** and `env-check` reports both key names `True`.

Fixture note: `tests/cardlab/test_collect.py` was **not** changed. Its `GRADED` fixture still carries the
original `Professional Grader` / `Grade` / `Certification Number` descriptors, and `RAW` carries
`Card Condition`; because the live API returns only `Card Condition`, the `GRADED` descriptor path is
exercised only by the fixture and never by real data. No fixture line was edited in this task.
