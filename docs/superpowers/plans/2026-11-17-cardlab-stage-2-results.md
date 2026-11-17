# cardlab Stage 2 — results

Plan: `docs/superpowers/plans/2026-11-17-cardlab-stage-2.md` (rev 2).
Spec: `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` (rev 2).
Branch: `cardlab-stage-2`, created from `cardlab-slice-1` at `4857e89`.

Every live step appends its numbers under the task's heading below. A stop condition writes its
question at the top under "Question for the owner" and the build waits.

---

## Question for the owner — Task 7 checks are in, and adoption is blocked by a slice-1 contract test

Both comparison passes ran to completion (rules v2 + v1 fallback, then the SAM second pass: 1,377 photos
cached, ~2.5 s a photo). **No default was adopted**: the plan's correctness check fails on the pooled
median, and adopting v2 also breaks a slice-1 contract test. The tree is green (216 tests) with
`registration_rules="v1"` still the default; the adoption commit was made and then reverted (`a7391bf`
→ `747243b`).

### What the live runs produced (mismatched titles excluded)

| Measure | Rules v1 | Rules v2 (+ v1 fallback) | + SAM |
|---|---|---|---|
| Single-photo registration | 29.0 % (5,030/17,348) | 63.4 % (10,996/17,348) | **65.5 % (11,357/17,348)** |
| Focus photos (`position == 0`, not mismatch) | 31.1 % (5,224) | 70.4 % | **73.4 % (7,682)** |
| Slab photos | 10.3 % | 68.3 % | **70.2 %** |
| PSA title-graded slab photos | 4.6 % | 68.3 % | **69.9 %** |
| Registration method share | rules 100 % | rules 51 % / direct 44 % / rules_v1 5 % | + sam 3 % |
| Usable PSA 8/9/10 listings (8 / 9 / 10) | 289 (40/168/81) | 1,918 (291/1,046/581) | **2,050 (313/1,109/628)** |

Focus-photo registration is 73.4 %, so the Step 8 stop rule (under 60 %) does not fire.

### Why adoption is blocked

1. **The correctness check fails on the pooled median.** New successes' median `identity_score` 0.643 vs
   the baseline's 0.705 → gap 0.065, over the 0.05 limit. `by_method`: `rules` PASS (n=1,394, 0.688),
   `sam` PASS (n=286, 0.722), `direct` FAIL (n=3,892, 0.630). No new success is below 0.3.
   **But the failure is a composition artefact.** Per holder, new versus existing successes:

   | Holder | New n | New median | Baseline median | Δ |
   |---|---|---|---|---|
   | none | 356 | 0.724 | 0.770 | −0.046 |
   | sleeve | 587 | 0.709 | 0.706 | +0.003 |
   | toploader | 434 | 0.654 | 0.629 | +0.025 |
   | slab | 4,195 | 0.633 | 0.652 | −0.019 |

   Every holder is within 0.05; the pooled median falls only because 75 % of the new successes are slab
   photos (low identity by nature: plastic between card and camera), where the baseline was 45 % bare
   cards. The audit page (`dataset/registration_audit.html`) is there for your eye.

2. **Adopting v2 breaks a slice-1 contract test.** With `registration_rules="v2"` as the default,
   `tests/cardlab/test_measure.py::test_silhouette_sees_a_nicked_corner` fails: a bare card with a 1.5 mm
   corner nick registers with `centering_tb` 0.269 (truth 0.5) and `silhouette_dev_mm` 3.06 (allowed
   1.0–2.0), `px_per_mm` 13.76 (14.0). The v2 contour-based coarse quad follows the nick instead of the
   card's true corners. That is a real geometry regression on bare cards, invisible to the identity check.
   Slice-1 tests may not be edited, and a failing slice-1 contract test is on the standing stop list.

### What I need from you

- **Fix and then adopt** (my recommendation): a targeted fix so the v2 coarse quad ignores a corner nick
  (fit each side's line to the contour between 15 % and 85 % of the side, as the mask path already does,
  instead of letting `approxPolyDP` cut the corner), then re-run the slice-1 contract test, the rules-v2
  pass and the check, and adopt if both pass.
- Or **adopt v2 now** on the strength of the per-holder parity and accept that the nicked-corner
  measurement stays wrong until a later task.
- Or **keep v1 as the default** and run the rest of the night's live steps (Task 8, embeddings, grader) on
  v1-registered data — which would discard the 2,050-versus-289 usable-listing gain.

Nothing downstream has been started: Task 8, the embedding runs and `train-grader` all wait on this.

---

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
