# Condition Scorer and Corpus Factory — Design Spec

**Date:** 2026-11-14
**Status:** Draft rev 3 — design agreed in conversation 2026-11-16; awaiting approval
**Author:** condition-model workstream
**Package:** `cardlab` (new)
**Scope:** gets us from "raw scraped listings" to "a 1–10 condition score for any sv01 eBay listing". Built as a thin slice that ends in a working score (§3.5), then widened into the full data factory.

---

## 1. Context

The project has three models: a **condition** model (this workstream), a **pricing** model conditioned on
condition, and a **decision** model that finds mispriced listings. This spec covers only the condition
model: the data pipeline that feeds it and a first scorer on top. Pricing and decision are out of scope, and
nothing here depends on them.

**What finished looks like** (as the project owner put it on 2026-11-16): the condition work is done when it
can take any eBay listing of a Scarlet & Violet base set (sv01) card and return a condition score from 1 to
10, or over whatever part of that range the training labels cover.

Three research questions drive the project. Two of them depend on this spec:

- **RQ1** — can a granular, self-administered condition scale detect value differences that discrete PSA
  grades hide? → this spec supplies the condition side only: the centering measurement, the per-region
  defect scores and the listing score. Joining them to sale prices belongs to the pricing work; the price
  columns are carried through untouched so that join stays possible.
- **RQ2** — how accurately can condition be estimated from seller-provided listing photos, given
  lighting/angle/quality variance? → answered by per-region quality/occlusion accounting, not by a single
  aggregate score. The listing score (§11a) always travels with that accounting.

### 1.1 What already exists

The repository contains three independent, partially-overlapping codebases. None of them can produce
trainable condition data alone.

| | **A — `cardprep`** (`lucas`) | **B — `ml_scraper`** (`Justin`/`ebaysold`) | **D — `collect_data.py`** (`Justin` only) |
|---|---|---|---|
| Job | image prep + single-card ML | data platform (entities, budget, queue, GUI) | one-file collector |
| Source | sold-comps `/v1/scrape?sold=true` | sold-comps (active / comps / item) | eBay Browse API |
| Store | Parquet per run | append-only JSONL + bronze + derived CSV | SQLite, 8 tables |
| Pristine images | none | URLs only, never downloaded | downloaded (`reference_images/`) |
| Listing photos | 1 per listing, downloaded | URLs only (`image_hash` permanently null) | up to 6 per listing, downloaded |
| Verified grades | none | `parse_grade` → `grade_bucket`, no PSA calls | PSA cert API → `card_grade` |
| Vision / ML | crop, center, blur, SigLIP, logistic filter | none | none |

**A has pixels and ML but no identity. B has identity and provenance but no pixels. D has pixels and
labels but no processing.** `cardlab` consumes all three read-only and owns only the missing middle.

**Where things are on disk** (checked 2026-11-16). `ML_DataScraper/` is B's own repository: `ml_scraper/`,
its `.env` and its `data/`. The team repository `BAC_ML_POKEMON_TEAM/` is checked out inside it, on branch
`lucas`, and holds A (`cardprep/`) and this spec. `cardlab` is added to the team repository next to
`cardprep`, and reads B's `data/` one level up. D exists only on the `Justin` branch and has never been
run, so there is no `cards.db` to read yet; its adapter waits until there is.

### 1.2 Measured inventory at the time of writing

Verified by reading `ML_DataScraper/data/` and the eBay OpenAPI spec on 2026-11-14.

| Item | Value |
|---|---|
| Cards in catalog | 258 (full sv01 roster) |
| Cards in scope | **6** — `sv01-253…258` (Miraidon ex, Koraidon ex, Nest Ball, Rare Candy, 2 basic energies) |
| Listings | 1,575, all **active** (all 6 cards) |
| Sale image URLs | 1,179 distinct, 15 shared with listings — **2,739 distinct photos in B in total** |
| Listing image URLs | 1,575, **all distinct image hashes** (no exact stock-photo reuse) |
| Photos downloaded | **0** (`data/store/images/` empty) |
| Sales | 1,192 (2026-08-01 → 2026-10-23) |
| Snapshots | 2,984 over 2 sweeps |
| `comps.jsonl`, `psa_queue.jsonl` | never created |
| PSA certs verified | **0** |
| Pristine images available | 258 (URLs); 600×825 WebP, ~95 KB each |

Grade distribution, counted from `listings.jsonl` and `sales.jsonl` on 2026-11-16:

- **91 graded listings:** PSA 10 ×23, PSA 9 ×33, PSA 8 ×4, PSA 7 ×1, PSA 5 ×1 (62 PSA), and 29 from other
  graders (CGC 25, BGS 2, SGC 1, ACE 1).
- **72 graded sales:** PSA 10 ×25, PSA 9 ×20, PSA 8 ×4, PSA 7 ×5, PSA 5 ×1 (55 PSA), and 17 from other
  graders.

56 of the 62 PSA-graded listings (90 %) sit at PSA 9–10, so **the labelled supply is concentrated at the
top of the scale**.

**Critical finding:** in `sales.jsonl`, `grade_source` is `'title'` for all 72 graded rows and `condition`
only ever contains `Pre-Owned` or `New (Other)`. The masterplan's assumption that eBay encodes the grade in
`condition` **does not hold for sold-comps data**. Every grade in the current corpus is an unverified title
regex.

### 1.3 What the pristine image actually is

`assets.tcgdex.net/en/sv/sv01/253/high.webp` is a **600×825 digital card asset**, not a scan:

- the gold starburst and fine etched "fingerprint" texture are **baked into the artwork as design**;
- perfectly orthographic, flat-lit, no perspective, no specular highlights, digital typesetting;
- 600 px wide vs ~1600 px for a listing photo — **2.7× lower resolution**;
- aspect 0.7273 vs the true card aspect **0.7159** (63×88 mm) — ~13 px short; some assets also carry a
  1 px outline.

Consequence: the pristine image is **useless as a pixel reference** and **valuable for identity, region
masks, and nominal geometry**.

---

## 2. Problem statement

We cannot train a condition model because we have no processed training data. Specifically:

1. No photos on disk — 1,575 URLs, zero bytes.
2. No verified labels — zero cert lookups; all grades are title-derived.
3. No card diversity — 6 artworks. Card identity is a near-perfect confound, so any whole-card model will
   memorise art instead of condition.
4. No geometry — no card quad, so centering cannot be measured and no region-aware defect scoring is
   possible.
5. No photo-quality accounting — blur threshold is an uncalibrated placeholder (`blur.py:100.0`), and glare,
   resolution and JPEG quality are not recorded at all.

`cardlab` exists to fix 1, 4 and 5 and to make 2 and 3 tractable.

## 3. Goals and non-goals

### 3.1 Goals

- **Score a listing.** Given any sv01 eBay listing, return a condition score on the PSA 1–10 scale, the
  range the score was trained on, what it was based on, and an honest "can't tell" when the photos cannot
  support a number (§11a).
- Produce, from the existing collectors, a **corpus of registered, region-tiled, quality-annotated card
  photos** with per-region defect scores and honest gradability flags.
- Compute **centering deterministically** with better precision than PSA's half-point scale.
- Produce **label-free supervised signal** (border whitening, silhouette deviation, structural damage,
  patch anomaly) so training can start before PSA labels arrive.
- Join labels from all sources with **provenance that cannot be silently upgraded**.
- Emit **manifests and card-grouped splits** that a trainer reads with no further joining.

### 3.2 Non-goals (explicitly out of scope for this spec)

- A scorer for cards outside sv01. The scorer is built card-agnostic so that widening is a data question
  (K14, N7), but nothing beyond sv01 is promised or tested here.
- A grade that claims PSA accuracy. The score is an estimate from seller photos, not a substitute for
  grading.
- Pricing model, decision model.
- The card-identity matcher (the pristine images make one possible; it is a separate spec).
- The annotation UI. `cardlab` defines the label file format; building the UI is separate work.
- Rewriting, merging, or modifying A, B or D. The Browse collector is a `cardlab` stage 0 module (P3), so
  D's `getItem` gap (§13.2) is left as it is rather than patched.

### 3.3 Anti-goals

Any of these makes the work a failure even if everything runs:

- A score that tracks the artwork instead of the wear. The honest test is cards the scorer never saw
  (§11.4).
- A confident number from photos that cannot support one. "Can't tell", with the reason, is a correct
  output.
- A scorer that looks accurate only because almost every label is a 9 or a 10. It has to beat "always
  answer the most common grade" on held-out cards (§11a.5).
- A pipeline that only works on the whole corpus at once. Everything the scorer needs must run on one new
  listing.
- A label quietly treated as better than its source (§6.2).

### 3.4 Approaches considered

1. **Full factory first, scorer later.** Build every stage (all four defect scorers, human labelling, the
   full QC report), then write a separate spec for the 1–10 scorer. Everything is measured and explainable
   before any model is trained, but no score exists until all of it is done, and some of it may turn out
   not to move the score.
2. **Thin slice to a real score, then widen.** Build only what a first scorer needs, train it, and let its
   mistakes order the rest. A working score arrives early; it will be rough and will mostly cover the top of
   the scale until better low-end labels arrive.
3. **One model on whole-card photos, no geometry.** Dropped: with this few distinct cards it memorises the
   artwork, which K5 already rules out.

**Picked: 2**, by the project owner on 2026-11-16, with approach 1's remaining pieces kept as ordered next
steps on top (§3.5). The finish line is a score, and approach 1 delays learning whether the method works
at all.

### 3.5 Build order

**Slice 1** ends in `cardlab score <listing>` returning a real answer.

| Stage | In slice 1 | Left for next steps |
|---|---|---|
| 0 acquire | `fetch` for the URLs B already holds; `collect` search (Tier 0) for sv01 rare+; `getItem` for a listing being scored and for a small back-photo sample | `getItem` galleries at scale (N5) |
| 1 ingest | all of §6 | — |
| 2 register | all of §7: holder, orientation, `is_back`, identity score | — |
| 3 measure | centering, silhouette, border whitening; the synthetic precision check | the test-retest check (N4) |
| 4 tiles | region boxes, masks, per-region quality, gradability; crops on demand | — |
| 5 score | `anomaly_border`, `anomaly_silhouette` | `anomaly_render` (N2), `anomaly_patch` (N3) |
| 6 dataset | label join (verified PSA where it exists, seller-declared, title), physical-card groups, `by_card` split, manifest, QC items 1, 2, 5, 6 and 8 | `by_photo` split, the rest of the QC report, the "trainable" gate (N4) |
| 7 scorer | all of §11a | — |

**Next steps**, in the order expected to matter. Re-order them after slice 1's error analysis (§11a.5).

| # | Step | Why |
|---|---|---|
| N1 | Human rubric labels, with the blind subset and the agreement check (§11.3) | stretches the scale below 8 and covers raw cards, where PSA labels do not exist |
| N2 | `anomaly_render`, with its synthetic-defect test (§10.1) | the only scorer aimed at gross physical damage |
| N3 | `anomaly_patch`, v0 then v1 (§10.2) | localised surface defects |
| N4 | Full QC report, test-retest centering, `by_photo` split, the "trainable" gate (§12, §16) | makes the dataset trustworthy enough for a scorer that is meant to be relied on |
| N5 | `getItem` galleries at scale, back-photo prioritisation (§13.1) | more views per card; the back is the cheapest defect signal |
| N6 | Learned image features per region (for example the SigLIP embeddings `cardprep` already uses) next to the measurements | catches what handcrafted measurements miss |
| N7 | A second Scarlet & Violet set, held out entirely | the real test of whether the scorer generalises beyond sv01 |
| N8 | PSA cert verification at volume (§11.3) | turns title grades into verified ones |

Each next step adds columns or features behind interfaces slice 1 already defines. None requires reworking
slice 1.

### 3.6 Whose call was what

**Decided by the project owner (2026-11-16):** condition only, no pricing; the finish line in §1; sv01 as
the scope; approach 2 with approach 1 as next steps; slabs are measured in v0 (P1); collect sv01 rare+
(P2); the Browse collector lives in `cardlab` (P3); the implementing agent tells the owner where `.env` is
and never handles the keys (§13.4).

**The spec writer's calls** (not confirmed; challenge any of them):

- The first scorer is built from region measurements with a small scikit-learn model and no GPU; learned
  image features wait for N6 (§11a.3).
- The first scorer trains on rank 1 labels, including title-declared grades, and says so (§11a.2).
- Seller-declared raw condition is mapped to grade ranges with the default table in §11a.2.
- `score` takes an eBay item id or URL, or local photo paths (§11a.4).
- A number needs at least two corners and two edges gradable (§11a.4).
- Generalisation is tested on held-out sv01 cards; a second set waits for N7.
- The defaults in §18: `GLARE_MAX`, one image in five labelled blind, 30 photos per counted card, nominal
  holder insets, tiles cropped on demand.

**Left to the builder:** the exact feature list per region; which scikit-learn model wins on held-out
cards; how `interval` is computed; every threshold marked "default"; command and argument shapes; module layout inside `cardlab`; test
fixtures.

---

## 4. Decisions

| # | Decision | Choice | Why | Revisit when |
|---|---|---|---|---|
| K1 | Integration shape | **Approach 3**: new `cardlab` package reads B and D read-only, owns its own store | zero rewrite risk; teammates' collectors keep working; factory independently testable. B and D duplicate listings, but that argument is better settled after 500 processed cards than before | if maintaining two read adapters costs more than merging them (~month 3) |
| K2 | Photo source for condition | **eBay Browse** (free, 4,800 calls/day) | photos-per-card is the binding constraint, not quota; Browse gives 1 free primary image and up to 6 via `getItem` | if eBay access becomes a problem |
| K3 | Card scope | collect **sv01 rare+ (93 cards)**; the scorer accepts any sv01 listing | ~15× current listings (an estimate, §13.1), spans rare → hyper so border and holo styles vary | if the framed subset is too small for RQ1 — then add framed cards from a second set (P2, §8.1) |
| K4 | Label strategy | **PSA verified** (anchor) + **human rubric** (primary for raw) + **title regex** (weak, never promoted) | only PSA gives verified truth; only rubric covers raw cards | PSA approval denied |
| K5 | Model input | **Region tiles at native resolution + numeric geometry**, not a whole-card resize | preserves corner detail, makes supervision multiplicative, and makes the tile layout *be* the PSA rubric | tile ablation shows whole-card wins |
| K6 | Centering | **deterministic geometry**, no ML | free, explainable, more granular than PSA | never as ML; ML only to repair unmeasurable cases |
| K7 | Anomaly features | **v0 handcrafted (no torch)**, **v1 patch memory bank (torch)**; slice 1 ships the border and silhouette scorers only (§3.5) | v0 ships without a GPU dependency and is enough to build/evaluate the pipeline; v1 is an upgrade behind the same interface | v0 recall insufficient |
| K8 | Failure handling | **flag, never drop** | registration failures are the most interesting rows to inspect; matches the masterplan rule | — |
| K9 | Derived image policy | keep source photos; tiles are a **bounded cache**, cropped on demand from source + warp (§9) | 24 GiB free disk; 24k photos ≈ 7 GB of source, but a full PNG tile set is an estimated 70–120 GB | hosted storage |
| K10 | Holders | register the **card inside** the holder (sleeve, toploader, slab) and carry `holder` as a covariate (§7.2a) | the largest quad is the holder; aspect alone does not catch sleeves or toploaders | if the inner quad fails QC for a holder type (§19) |
| K11 | Network boundary | only stage 0 touches the network | stages 1–7 stay offline and reproducible | — |
| K12 | Leak unit | the **physical card** (listing group), not the file hash (§6.2, §11.4) | one listing yields up to 6 photos of the same card; resized or relisted copies hash differently | — |
| K13 | Build order | thin slice to a listing score, then widen (§3.4, §3.5) | the finish line is a score; the first scorer's errors say what to build next | — |
| K14 | Scorer design | **card-agnostic**: built on the regions every card shares; the exact-card reference image is an optional extra, never a requirement | scoring "any listing" must not depend on recognising the card, and widening beyond sv01 becomes a data question | if held-out-card error is much worse than seen-card error (§19) |

### 4.1 Decisions confirmed 2026-11-16

| # | Decision | Outcome |
|---|---|---|
| P1 | Slabs in v0 | Inner-quad registration for slabs too, so verified labels have pixels; gated on QC by holder |
| P2 | Card scope | Keep sv01 rare+ (93). Centering is reported on the framed subset only, with its size in QC item 9; add framed cards from a second set if that subset is too small for RQ1 |
| P3 | Owner of the Browse collector | A `collect` module in `cardlab` stage 0, next to `fetch`: one owner and one call-budget ledger |
| P4 | Finish line | Score any sv01 eBay listing 1–10, or over the range the labels cover; condition only, no pricing |
| P5 | Build order | Thin slice to a working score first; the rest of the factory as next steps on top (§3.5) |

Alternatives not taken: P1 — slabs stay label-only and v0 is rubric-only; P2 — framed cards only (about 33
by a first count); P3 — patch `collect_data.py`, or a separate package.

---

## 5. Architecture

### 5.1 Boundary

Only stage 0 touches the network: `collect` runs the Browse search and `getItem` calls (P3), and `fetch`
downloads bytes for every URL that is already known. Stages 1–7 run offline and are reproducible
from what is on disk. `cardlab` never writes to `data/silver/` or `data/cards.db`. It owns one root:
`data/cardlab/`.

```
        READ-ONLY INPUTS
  B: data/silver/{cards,listings,images}.jsonl
  D: data/cards.db (cards, listings, photos, psa_certs)   — not present yet (§1.1)
  pristine: assets.tcgdex.net URLs from B's cards.jsonl
                    │
                    ▼
  0 acquire   → raw/ebay/ (collect: Browse search + getItem) and photos/, pristine/ (fetch: bytes for
                every known URL). The only stage on the network
                    │
                    ▼
  1 ingest    → corpus.parquet         one row per (item, photo), resolved card_id, provenance, labels
                    │
                    ▼
  2 register  → card quad (inside any holder), homography, orientation, holder, is_back, identity score,
                register_quality
                    │
                    ▼
  3 measure   → centering, silhouette, border whitening, px_per_mm   (photo-level geometry)
                    │
                    ▼
  4 tiles     → tile boxes + masks at native resolution; per-region quality and gradability (§8.4–8.5)
                    │
                    ▼
  5 score     → border, silhouette, low-freq render and patch anomaly scores
                    │
                    ▼
  6 dataset   → label join, card-grouped splits, manifests, QC report
                    │
                    ▼
  7 scorer    → trained scorer + frozen references; `score` turns one listing into a 1–10 score (§11a)
```

Each stage is a separate module with a declared contract, a Parquet input and a Parquet output. Stages never
delete rows; they add columns and flags. Every column has exactly one writing stage.

### 5.2 Directory layout

```
data/cardlab/
  raw/ebay/<set>.jsonl          Browse collector output (search results + getItem payloads)
  pristine/<set>/<local_id>.webp stage 0
  photos/<sha256>.<ext>          stage 0 (source bytes, kept)
  fetch_log.parquet              stage 0 (url, status, bytes, sha256, fetched_at)
  corpus.parquet                 stage 1
  registered.parquet             stage 2
  measured.parquet               stage 3
  tiles.parquet                  stage 4 (one row per (photo, tile): boxes, mask, quality, gradable)
  tiles/<sha256>/<tile>.png      stage 4 (bounded cache; tiles are cropped on demand, §9)
  scores.parquet                 stage 5
  dataset/
    manifest.parquet             stage 6 — the training input
    labels.parquet
    splits.json
    qc.html
  models/scorer-<version>/       stage 7 (model, frozen references, metrics.json)
```

### 5.3 Key spaces

| Constant | Value | Rationale |
|---|---|---|
| `CARD_ASPECT` | 0.715882 (63/88 mm) | true card geometry |
| `CANON_W`, `CANON_H` | 1024 × 1430 | fixed low-frequency comparison space (0.7161); analysis only — it may upsample, so it is never shipped as a tile |
| `NATIVE_WARP` | card long side in source px, never upscaled | tiles come from this |
| `PX_PER_MM` | derived per photo, nominal 14 | from quad area; calibration target |
| `MIN_REGION_PX` | 48 | below this a region is ungradable |
| `GLARE_MAX` | 0.35 | a region with more glare than this is ungradable (§8.5) |

---

## 6. Stage 1 — ingest

**Input:** B's JSONL, D's SQLite, Browse collector output, pristine URLs.
**Output:** `corpus.parquet`, one row per candidate photo.

### 6.1 Schema

```
photo_id            # "<source>:<item_id>:<position>"
item_id, item_group, card_id, source   # item_group = eBay item id normalised across B, D and Browse
position, url, local_path, sha256, phash, duplicate_of
card_set_id, card_local_id, is_back
match_confidence    # high | no_number | mismatch | unknown
holder              # none | sleeve | toploader | slab | unknown; seeded from the listing, confirmed in stage 2
is_slab             # derived: holder == slab
title, price, ended_at, buying_format, best_offer_accepted, seller
src_w, src_h, bytes
--- labels (joined, with provenance) ---
grade_raw, grader, grade_source        # title | descriptor | condition | psa_api | human | none
grade_bucket                           # raw | psa_9 | psa_10 | ... | unknown
psa_cert, psa_grade, psa_verified      # bool; true only if it came from the cert API
label_source_rank                      # 3=psa_verified 2=human 1=title 0=none
--- stage 1 ---
ingest_ok, ingest_reason
--- filled by later stages; each column has exactly one writing stage ---
quad_xy, warp_matrix, orientation, register_quality, register_reason     # stage 2
aspect_error, identity_score                                             # stage 2
centering_lr, centering_tb, centering_measurable, centering_reason       # stage 3
silhouette_dev_mm, border_kind, color_cast, px_per_mm                    # stage 3
sharpness, glare_frac, jpeg_quality          # stage 4, photo-level summaries of the tile rows
gradable, gradable_reason                    # stage 4, photo-level summary (§8.5)
anomaly_border, anomaly_silhouette, anomaly_render, anomaly_patch        # stage 5
```

### 6.2 Rules

- **`sha256` is written by stage 0 at download and carried into ingest before any processing.** It is the
  exact-dedupe key, and it is the only thing that cannot be recovered if a download is lost.
- **`sha256` is not the leak-proof split key.** It only matches byte-identical files; the same photo served
  at two sizes, or re-encoded on a relist, hashes differently. `phash` (64-bit perceptual hash, clustered
  at a small Hamming distance) catches those, and `item_group` ties together every photo of one listing
  across sources. The unit that splits respect is the **physical-card group**: the connected component
  over `item_group`, `phash` cluster and `psa_cert` (§11.4).
- Duplicate `sha256` across listings → keep the earliest-seen row, set `duplicate_of`; the duplicate is
  still available for splitting decisions but never counted twice in coverage stats.
- `card_id` is passed through from B/D. For rows from the Browse collector it is the card the search was run
  for, checked against the collector number in the title. When `match_confidence != high`, the row is kept and flagged.
- Pristine images are fetched once per card by stage 0 into `pristine/<set>/<local_id>.webp`. They are **not**
  processed further; they are reference and mask sources only.
- All labels are recorded with `grade_source` and `label_source_rank`. **A title regex can never produce
  `psa_verified = true`.**

### 6.3 Failure handling

Unreadable files, non-image payloads, and zero-byte downloads are recorded with `ingest_ok = false` and an
`ingest_reason`, never dropped. A URL that failed to download keeps its row for the same reason.

---

## 7. Stage 2 — registration

Find the card quadrilateral and warp it to a canonical rectangle. This is the gate for every later stage.

### 7.1 Method

1. **Coarse**: foreground mask (reuse `cardprep.crop` flood-fill as a starting point) → contour → minimum-area
   quadrilateral, or a superellipse/rounded-rect fit.
2. **Refine**: for each of the 4 sides, fit a line to the card edge with RANSAC over the full edge length,
   then intersect adjacent lines for the corners. Line fitting over hundreds of pixels is what buys subpixel
   corner accuracy; a per-pixel scan does not.
3. **Validate**: convex quad; corner angles 90° ± 8°; area ratio within [0.15, 0.95]; aspect error
   `|w/h − 0.715882| / 0.715882` ≤ 8 %.
4. **Warp**: `cv2.getPerspectiveTransform` → `NATIVE_WARP` (never upscaled), and a second warp to
   `CANON_W × CANON_H` for the low-frequency scorers (analysis only; this one may upsample).
5. **Orient**: a quad has no intrinsic "up", and `corner_tl` and `centering_tb` both need one. Rotate so the
   long side is vertical, then choose between the two remaining 180° candidates by SSIM at 64×90 against
   the pristine front and the universal back template (§7.2b). LAB histograms are rotation-invariant and
   cannot decide this. A low margin sets `orientation = null` and flags every top/bottom-dependent output.

`register_quality ∈ [0,1]` combines: line-fit residual, aspect error, quad convexity/angle error, and
agreement between the quad mask and the foreground mask.

### 7.2 Failure handling

`register_quality < 0.6` → `register_reason` set, row retained, and the photo-level `gradable` summary
(§8.5) comes out false. The QC report surfaces these rows for inspection. Registration failures are
expected to be concentrated in multi-card photos, holders with no visible inner quad, and heavy glare; the
reason string must distinguish them.

### 7.2a Holder policy (sleeves, toploaders, slabs)

Most raw cards worth listing are photographed inside a penny sleeve or a toploader, and every graded card is
inside a slab. In all three the largest quad is **the holder, not the card**. Registering it would measure
the holder and silently corrupt centering, silhouette and every edge tile. Aspect does not catch this: a
3×4 in toploader is 0.750 (4.8 % off) and a penny sleeve about 0.725 (1.3 % off), both inside the 8 % gate
in §7.1; only a slab (about 0.6) fails it. v0 rule:

1. Seed `holder` from the listing (title terms; eBay condition descriptors when available). Default
   `unknown`.
2. After the coarse quad, search for a second, concentric, card-shaped quad inset from the first. Nominal
   insets per side: sleeve ≈1.5 mm, toploader ≈6.5 mm, slab larger and asymmetric because of the label
   (nominal figures; measure real holders before encoding them). Classify
   `holder ∈ {none, sleeve, toploader, slab, unknown}`.
3. If an inner quad is found, **register the inner quad**. All geometry is then measured on the card.
   `holder` goes into the manifest as a covariate: plastic adds glare and softens edges, and QC and trainers
   must be able to stratify on it.
4. If the outer quad is holder-shaped and no inner quad is found, do not measure:
   `register_reason = "holder_no_inner_quad"`.
5. A slab row contributes its PSA label to `labels.parquet` whether or not its photo registers.
   Slabs take step 3 like any other holder (P1).

The 91 graded listings in the current corpus carry **title-regex grades (rank 1)**. They become rank 3 only
when the cert API confirms them, and they become training pairs only if their photos register under step 3.

### 7.2b Back-photo inference

`is_back` is set deterministically in this stage, because back tiling (§9) requires it. Every English
Pokémon card back is the same design: a distinctive blue border, the Pokémon logo, a Pokéball. Compare the
registered warp against one **universal back template** at low frequency (downsample to 64×90, LAB histogram
distance) and against the card's pristine *front* asset. Whichever is closer wins; ties and low margins set
`is_back = null` with a reason. No per-card reference is needed for the back. The same comparisons settle
orientation (§7.1 step 5).

### 7.3 Identity score

Because the warp already exists, identity becomes nearly free: compare the canonical warp with the card's
pristine asset at low frequency (downsample both to 64×90, compare LAB histograms + SSIM). Emit
`identity_score ∈ [0,1]`. This is a **flag**, not a proof; the real matcher is a later spec. It costs one
comparison per row and catches the ~2.5 % title-mismatch rate measured today. For `is_back = true` rows it
is null: the back carries no identity.

---

## 8. Stage 3 — measurement

Everything in this stage is deterministic. No ML.

### 8.1 Centering

Target: better precision than PSA's half-point scale.

1. For each side, take a search band centred on the **nominal frame position from the pristine asset**,
   ± 60 % of the nominal border width (enough to follow a card out to about 80/20). A fixed 3 % band is only
   ≈1.9 mm on the short axis and loses the wide border of exactly the off-centre cards this measurement
   exists for.
2. In each band, locate the **printed frame edge** — the boundary between the card's outer border and the
   art/inner frame. Detect as a step in LAB with subpixel refinement, then **fit a line over the full side
   length** and take the mean offset. A quadratic term is allowed to absorb mild lens distortion.
3. Distances from the card edge to the frame: `L, R, T, B` in mm via `px_per_mm`.
4. `centering_lr = L / (L + R)`, `centering_tb = T / (T + B)`.

**Precision model.** A naive per-pixel scan yields ±2–4 %, which straddles PSA's 9/10 boundary and is
useless. Line fitting over the full edge length averages hundreds of samples and brings this to **±0.5 %**,
which is the design target. The QC report must include an empirical precision check on synthetic warps
(known offsets, known noise) before any centering number is trusted.

Synthetic warps measure estimator **noise**, not **bias** (a shadow at the card edge, a sleeve edge, a card
that is not flat). So the QC report also runs a **test-retest check**: centering computed independently on
every front photo of the same `item_group` must agree within the claimed precision. For scale, with a
combined border of *B* mm, ±0.5 % is `0.005 · B · px_per_mm` pixels — about 0.4 px for a 6 mm combined
border at 14 px/mm, and proportionally less at the 8 px/mm floor.

**Reference tolerances** (checked 2026-11-16). PSA words these as approximate, so encode them as soft bands,
not cutoffs. Front: 10 → 55/45 (PSA's standards page gives the range 55/45–60/40) · 9 → 60/40 · 8 → 65/35 ·
7 → 70/30. Reverse: 10 → 75/25 · 9 and below → 90/10. The 9-and-below figures come from secondary guides,
which quote each as the tight end of a range; confirm them on PSA's page before encoding.

**Unmeasurable cases.** Full-art cards may run art to the edge with no measurable frame. Then
`centering_measurable = false` with a reason (`no_frame`, `frame_occluded`, `low_resolution`). **Never emit
a fabricated number.** The pristine asset supplies the nominal frame geometry when it exists.

By a first count about 60 of the 93 rare+ cards are secret rares (#199–258), many of them full-art. The
measurable fraction of K3 is counted from the pristine assets and published in QC item 9, and centering is
reported on that framed subset only (P2).

### 8.2 Silhouette and edge wear

- Compare the observed card outline with an ideal rounded rectangle in canonical space (corner radius taken
  from the pristine asset, else fitted). `silhouette_dev_mm` = maximum outward/inward deviation, in mm.
- Corner nicks, chips and bent corners are shape deviations, so this transfers across all cards without any
  per-card reference.

### 8.3 Border whitening

For each side, take the border band. Model its colour in LAB (median + MAD). Whitening = fraction of pixels
that are simultaneously lighter and less saturated than the band's own median by more than k·MAD. Report
per side, plus a score normalised against the card's cleanest side (self-reference — no labels needed).

On a standard-frame card this band is **not holo**, so the score is immune to the foil problem. That does
not hold everywhere: the six cards currently in scope are gold hyper rares whose border is etched foil, and
a full-art card has no border band at all. The pristine asset's region mask therefore sets
`border_kind ∈ {plain, foil, none}` per card; whitening is scored on `plain` only and reported as
unscoreable otherwise. The raw per-side fractions are kept next to the self-normalised score, because a
card worn evenly on all four sides normalises to nearly zero.

On the card **back** the signal is stronger: every English Pokémon card back is the same blue design, so a
single universal template works for the whole corpus.

### 8.3a Back-photo scoring

On the back, whitening is measured against a **single universal template** rather than per-card geometry,
because every English Pokémon card back is identical. This makes the back the cheapest and most reliable
defect signal in the project and the recommended first target for a trained model.

### 8.4 Per-region quality

| Metric | Definition |
|---|---|
| `px_per_mm` | `sqrt(card_area_px) / sqrt(63 × 88)`, from the registered quad |
| `sharpness` | Laplacian variance on each tile, normalised to a fixed tile size (replaces the uncalibrated global 100.0) |
| `glare_frac` | fraction of pixels with `L > 250` and low local chroma variance, per region |
| `jpeg_quality` | blockiness / high-frequency energy ratio, 1–100 estimate |
| `color_cast` | LAB distance between the observed border band and the pristine asset's border colour, on `plain` borders only. The border is not assumed neutral: gold and yellow borders are not |

Region boxes are static canonical geometry, so the per-region rows of this table are computed in stage 4
when tiles are cut; they are documented here because they are measurements.

The sharpness threshold is not a magic constant. `SHARPNESS_MIN_REL` (default `0.5`) multiplies a
**reference sharpness per (`card_id`, tile type)**: the corpus median for that pair, frozen with a version
in the run metadata and reused until it is deliberately re-baselined. Two reasons. Laplacian variance
tracks how busy the artwork is as much as how sharp the photo is, so the reference has to be per card. And
a reference that floats with every run would change old rows' flags whenever new photos arrive. A small
hand-labelled blur set (about 200 tiles) calibrates `SHARPNESS_MIN_REL` once.

### 8.5 Gradability

```
region_gradable = register_quality >= 0.6                 # photo-level, stage 2
        and px_per_mm >= 8                                 # photo-level, stage 3
        and region_px >= MIN_REGION_PX
        and sharpness >= SHARPNESS_MIN_REL * ref_sharpness[card_id, tile_type]
        and glare_frac <= GLARE_MAX                        # 0.35, per region
        and holder_policy_allows(tile)

photo.gradable = any(region_gradable)                     # written once, by stage 4
```

Gradability is **per region**, not per photo. A photo can be edge-gradable and surface-ungradable. The
photo-level `gradable` is only a summary: "gradable photos" in §15–16 counts it, while label counts use the
region-level flag.

The first draft allowed up to 65 % glare here while §10.3 rejected a region at 62 %. `GLARE_MAX = 0.35`
resolves that in favour of §10.3 (open question 6).

---

## 9. Stage 4 — tiling

Tiles are defined in **canonical card coordinates**, then extracted at native resolution — never upscaled.
A tile smaller than `MIN_REGION_PX` on its short side is marked ungradable.

| Tile | Canonical region | Native px on a 1300 px card | Grades |
|---|---|---|---|
| `corner_tl/tr/bl/br` | 12 % × 12 % of card, centred on the corner, **plus 4 % background** | ~180² | corners |
| `edge_t/l/r/b` | full side length × 6 % band, centred on the edge | ~1300 × 80 | edges |
| `surface_art` | central 60 % × 60 % | ~780² | surface |
| `surface_holo` | pristine-masked holo region | varies | surface (holo) |
| `full_canonical` | whole card, downsampled to at most 1024 × 1430, never upsampled | ≤ 1024 × 1430 | identity, gross damage |
| `back_full`, `back_edge_*` | back of the card, same tiling | — | edges/corners/surface |

Two non-negotiable rules:

- **Corner tiles include background and are shipped with an alpha/mask channel.** A tile cropped strictly
  inside the card cannot show a nicked corner; a tile without a mask teaches the model wood grain and
  carpet.
- **No upscaling.** If a region is below the resolution floor, it is flagged, not interpolated.

Every tile row carries: `photo_id`, `tile_name`, `path` (null until cached), `canonical_box`, `native_box`,
`px`, `mask_path`, `sharpness`, `glare_frac`, `gradable`.

**Storage.** Tiles are a cache, not a product. The tile row plus the photo's `warp_matrix` is enough to
crop any tile from the source photo on demand, and that is the default. A full PNG tile set is an
estimated 3–5 MB per photo (70–120 GB at 24k photos), and corner and edge tiles alone are about 1 MB per
photo (roughly 20 GB at 24k) — neither fits in 24 GiB next to 7 GB of sources. `tiles materialise` writes a
bounded cache (by split, by card, or by `--max-gb`) for the subset a training run needs.

---

## 10. Stage 5 — anomaly scoring

Label-free scoring. Four independent scorers, each emitting a per-region score in [0,1] plus a gradability
flag. They are deliberately complementary: no single scorer sees everything.

| Scorer | v0 (no torch) | Detects | Blind to |
|---|---|---|---|
| `anomaly_border` | colour-distance whitening (§8.3) | edge whitening, corner scuffs | interior damage |
| `anomaly_silhouette` | outline deviation from ideal rounded rect | nicks, chips, bent corners, edge loss | surface, centering |
| `anomaly_render` | SSIM + gradient orientation on σ-blurred canonical warp vs pristine asset | tears, missing chunks, heavy bends, large stains; creases and dents only once the synthetic-defect test (§10.1) shows they survive the blur | anything at high frequency |
| `anomaly_patch` | v0: LAB + LBP + gradient-orientation histograms per patch, robust z-score. v1: PatchCore memory bank over frozen ViT features | scratches, print lines, localised surface defects | global shape, occlusion |

### 10.1 Why `anomaly_render` is legitimate

Direct pixel diffing against a pristine asset is hopeless (§1.3). But after hard blurring (σ ≈ 8–16 px) the
frequencies that carry print rosette, holo etching and JPEG artefacts are discarded, leaving only gross
structure. That is what tears, missing chunks and heavy bends change. This scorer is cheap, needs no
labels, and is the only one that can see "the card is physically deformed", which no self-referential method
can detect because gross damage changes the baseline everywhere.

**Not yet shown.** In canonical space (about 16 px/mm) a σ of 8–16 px is a 0.5–1 mm blur, which may erase
a hairline crease along with the rosette. Lighting gradients and foil sheen are low-frequency too, so they
survive the blur and compete with real damage. Before this scorer is credited with creases or dents it
must pass a synthetic-defect test: creases, dents and tears of known size rendered onto clean warps and
scored at each σ. Until then it is specified for gross damage only.

### 10.2 Patch memory bank — the design constraint

A global patch bank will flag legitimate holo texture as anomalous. Therefore:

- **region-aware banks** (border / text box / art / holo field), using the pristine asset's region masks;
- **low-frequency patch features**, so the etched texture does not dominate;
- **rarity-aware grouping**, because a hyper rare's art region is not a common's;
- **cold start is allowed**: build the bank from robust statistics over the corpus itself
  (median/MAD per region per rarity), then flag outliers. This works with zero labels.
- **art regions are keyed per card and canonical position**: the same position on two cards is different
  artwork. A per-card bank needs a population of photos of that card (about 50); below that, fall back to
  the rarity-level bank and flag the score.
- **the scores are transductive**: banks and reference statistics are built from the same photos they
  score, test folds included. That is label-free and acceptable, but it is recorded in the run metadata so
  nobody reads these features as fold-independent.

### 10.3 Occlusion is reported, never invented

Glare occludes. It destroys information; it does not merely perturb it. So:

| Phenomenon | Treatment |
|---|---|
| Specular glare | detect → mask → **report coverage**. Never inpaint. |
| Holo / foil | region masks + low-frequency features + local contrast normalisation; report holo regions as unscoreable |
| Colour cast | correct toward the pristine asset's border colour, on `plain` borders only; no correction when the border is foil or absent |

The output for a heavily occluded region is `score: null, gradable: false, reason: "glare 62%"` — **not** a
confident number. Invariance training stops glare being mistaken for damage; it cannot recover the surface
underneath.

---

## 11. Stage 6 — dataset, labels, splits

### 11.1 Label sources

| Rank | Source | Covers | Trust |
|---|---|---|---|
| 3 | `psa_api` | slabbed cards with a cert number | verified truth |
| 2 | `human` | rubric labels on raw and slab crops | subjective; needs agreement measurement |
| 1 | `title` / `descriptor` / `condition` | any listing whose title names a grade, or whose seller filled in eBay's condition descriptors | seller-declared, unverified; **never promoted** |
| 0 | none | most raw listings | no signal |

`label_source_rank` is carried into the manifest so a trainer can filter to rank ≥ 2 without joins.

**Condition descriptors (to verify).** eBay requires trading-card sellers to declare grader and grade for a
graded card (cert number optional) and a card condition for an ungraded one. Whether Browse `getItem`
returns these is unconfirmed: grep `conditionDescriptors` in `buy_browse_v1_oas3.json` and add it to the
smoke test (§13.2). If it does, two gaps close: the PSA queue gets cert numbers (this spec otherwise has no
source for them), and raw cards, which are rank 0 today, get a weak ordinal label.

### 11.2 The slab/raw domain gap

Verified grades exist only on **slabs**; the deployment target is **loose cards in seller photos**. The
manifest carries `holder` (and the derived `is_slab`) and the dataset **emits two views**: `slab` and `raw`. Cross-view evaluation is
mandatory, not optional: a model trained on slabs and evaluated on slabs proves nothing about RQ2. Slab
photos are measured through the holder policy (§7.2a), so the `slab` view has pixels as well as labels.

Rubric labels on raw cards are therefore not a nice-to-have; they are the only labels that match the
deployment domain.

### 11.3 Label acquisition plan (parallel to build)

| Source | Rate | Notes |
|---|---|---|
| PSA cert API | ~100/day, approval-gated | queue in `psa_certs`; one call per cert, no retries. Cert numbers come from condition descriptors or from reading the slab label; source to be confirmed (§11.1) |
| Human rubric | ~10–15 s/image with anomaly triage | 500 images ≈ 2 h, not 8–10 h, because the human confirms ranked anomalies instead of hunting |
| Inter-annotator agreement | 100 images × 2 annotators | measures the label-noise ceiling before any model is trained on it |

**Triage bias.** An annotator who only confirms ranked anomalies never labels what the scorers missed, so
triaged labels cannot measure scorer recall. One image in five is therefore labelled **blind** (random
sample, no scores shown), and K7's "v0 recall insufficient" trigger is evaluated on that subset only.

The annotation UI is out of scope; `cardlab` defines only `labels.parquet`:
`photo_id, item_group, tile_name, label_type, value, annotator, labelled_at, seconds_spent, triaged`.
A per-card subgrade belongs to the physical card, so it is keyed on `item_group` with a null `tile_name`.

### 11.4 Splits

Two splits, both emitted, because they answer different questions:

1. **`by_card`** — group by `card_id`, k=5. Tests generalisation to unseen artwork. This is the deployment
   question for SV.
2. **`by_photo`** — all cards present in train, hold out **physical-card groups** (so every photo of one
   listing lands on the same side). Tests robustness to photo quality. Report
   alongside `by_card`; disagreement between the two is the signature of art memorisation.

In both cases the unit assigned to a side is the physical-card group from §6.2, so neither a duplicate
photo nor a second photo of the same card can sit on both sides of a split. The QC report asserts that no
group, `sha256` or `phash` cluster spans two sides.

### 11.5 Dataset outputs

```
manifest.parquet   one row per (photo, tile) with all metrics, labels, split assignment
labels.parquet     raw label records with annotator and provenance
splits.json        {"by_card": {...}, "by_photo": {...}}
qc.html            the QC report (below)
```

The manifest is the contract: a trainer reads it and nothing else.

---

## 11a. Stage 7 — scorer (slice 1)

This stage turns the corpus into what the project is for: a condition score for one listing.

### 11a.1 What goes in

- **Per region** (four corners, four edges, the surface, and the back when a back photo exists): the
  stage 3–5 measurements — silhouette deviation, border whitening per side, `anomaly_border`,
  `anomaly_silhouette` — plus that region's quality numbers (`sharpness`, `glare_frac`, `px_per_mm`).
- **Per listing:** centering L/R and T/B when measurable, `holder`, and how many regions were gradable.
- **Nothing that identifies the card.** `card_id`, rarity and the reference-image comparison are not inputs
  in slice 1 (K14).

One listing has several photos. For each region the scorer uses the **best gradable view** across the
listing's photos: the sharpest gradable tile of that region. A region with no gradable view is a missing
value, and the model must accept missing values.

### 11a.2 What it learns from

The target is the PSA 1–10 scale.

| Label | Target | Notes |
|---|---|---|
| `psa_api` (rank 3) | the grade | exact |
| title- or seller-declared PSA grade (rank 1) | the grade | exact but unverified |
| seller-declared raw condition (rank 1, if Browse returns it, §11.1) | a range, not a point | default mapping below |
| `human` (rank 2) | the subgrade | arrives with N1 |

Default mapping for raw condition, using eBay's category names (confirm both the names and the mapping
against the smoke-test response before trusting them): Near Mint or Better → 7–10 · Lightly Played → 5–6 ·
Moderately Played → 3–4 · Heavily Played → 1–2. A range label is trained as an interval, not as its
midpoint. Grades from other graders stay in `labels.parquet` but are not trained on in slice 1, because
their scales differ.

This is the one place slice 1 trains on rank 1 labels. They are still never promoted (§6.2): every score
carries `label_basis`, the label ranks its scorer was trained on, and accuracy is reported separately on
verified labels as they arrive.

### 11a.3 The model

A small ordinal model over those features: gradient-boosted trees or ordinal regression from scikit-learn,
whichever does better on held-out cards. No GPU and no torch in slice 1; learned image features per region
are next step N6.

It is saved as `models/scorer-<version>/`: the model, the frozen references it depends on (the sharpness
references from §8.4 and the border statistics), the label ranks it was trained on, and `metrics.json`. A
saved scorer runs on one new listing with nothing but that folder.

### 11a.4 What comes out

`cardlab score <eBay item id or URL>` (or `--photos <paths>` for local files) runs stage 0 `getItem` for
that listing, runs stages 2–5 on its photos, and returns:

```
score            # 1–10, clipped to trained_range; null when it can't tell
interval         # e.g. [8, 10]: the grades the scorer considers plausible
trained_range    # e.g. [7, 10]: the grades the training labels actually covered
can_tell         # false when coverage is below the minimum
reason           # e.g. "2 of 9 regions gradable: glare on surface, corners below the resolution floor"
label_basis      # the label ranks this scorer was trained on
regions          # per region: gradable or not, the measurements, which photo was used
centering        # L/R and T/B, or unmeasurable with the reason
holder           # none | sleeve | toploader | slab | unknown
card_id          # the sv01 card the listing was matched to, or null
in_scope         # false when the listing could not be matched to an sv01 card
```

Minimum coverage for a number (default): at least two corners and two edges gradable. Below that,
`can_tell = false` and `score = null`.

**Which card it is.** The scorer does not need to know (K14), but two measurements do: centering needs the
nominal frame position and border whitening needs `border_kind`, and both come from the card's reference
image. So `score` tries to resolve `card_id` from the collector number in the listing title against the
sv01 roster, and checks the match with `identity_score` (§7.3). When that fails, those two measurements are
reported as unmeasurable, the score is built from the rest, and `in_scope = false` tells the caller the
listing was not recognised as an sv01 card.

A slab listing already states its grade. The scorer scores the card anyway, because slabs are where it is
checked against a known answer.

### 11a.5 How it is judged

- **Split:** `by_card` (§11.4). Every reported number is on cards the scorer never saw.
- **Against PSA-graded listings:** mean absolute error, and the share within one grade.
- **Against raw listings:** whether scores rise with seller-declared condition (rank correlation), since
  there is no exact answer.
- **Baseline:** "always answer the most common grade". With most labels at 9–10 this baseline looks good,
  so the scorer passes slice 1 only if it beats it on held-out cards.
- **Breakdowns:** slab and raw are reported separately (§11.2), and so is each `holder`.
- **Seen versus unseen:** error on training cards is reported next to error on held-out cards. A large gap
  means the scorer is leaning on something card-specific.

Slice 1 makes no accuracy promise beyond beating the baseline. Its job is to exist, to be honest about its
range, and to show where it is wrong. That error analysis orders the next steps (§3.5).

---

## 12. QC report

Slice 1 renders items 1, 2, 5, 6 and 8; the rest arrive with N4 (§3.5).

`qc.html` must render, without manual work:

1. **Coverage funnel** — discovered → downloaded → registered → gradable, per stage, with rejection reasons,
   broken down by `holder`.
2. **Centering** — L/R and T/B distributions; count measurable vs reason.
3. **Anomaly distributions** — per scorer, per card, per rarity. Cards whose whole distribution is shifted
   are a red flag for registration error.
4. **Label coverage** — counts by `label_source_rank`, per card.
5. **Duplicate rate** — rows collapsed by `sha256`.
6. **Random sample grid** — 100 photos with quad overlay, tiles, and scores. This is how a human audits the
   factory.
7. **Centering precision** — the synthetic-warp check and the test-retest check (§8.1), with the measured
   precision stated next to the ±0.5 % target.
8. **Split-leak assertion** — pass/fail, with any offending groups listed (§11.4).
9. **Scope measurability** — per card: `border_kind`, whether a frame exists, and the share of photos with
   measurable centering (feeds P2).

---

## 13. Data acquisition plan

### 13.0 Fetch what is already discovered

B holds 2,739 distinct image URLs with zero bytes on disk: 1,575 from active listings and 1,179 from sales
(15 shared). Fetching them requires no eBay keys and gives
stages 2–7 real photos to be developed against while the Browse collector is being built. URLs of ended
listings may not live indefinitely (retention is unverified; the oldest sale is 2026-08-01), so this runs
first, as M0. The sale rows carry sale prices, which this spec does not use but passes through.

### 13.1 Photo tiers

| Tier | Photos/listing | Calls | Yield at 93 cards | Budget |
|---|---|---|---|---|
| 0 — search image only | 1 (front) | 0 extra | ~24k front photos | free |
| 1 — `getItem` galleries | up to 6 (front, back, close-ups) | **1 per listing** | 24k → 5 days; 5k → just over 1 day (at 4,800/day) | +1 each |

**Tier 0 is a 15× scale-up over the current 1,575 at zero incremental cost**, since the search
`image.imageUrl` can be rewritten `s-l500` → `s-l1600`. The ~24k figure extrapolates the per-card listing
count of six hyper rares (sold and active, via sold-comps) to 93 cards of active-only Browse listings, so
treat it as a guess until one search sweep has measured it. `s-l1600` is also a ceiling, not a guarantee:
the delivered size depends on what the seller uploaded.

Tier 1 is sampled, not exhaustive: prioritise listings likely to contain a back (multiple
`additionalImages`, or "back" in the title), then fill by anomaly score.

### 13.2 Verified facts about eBay Browse

From the live OpenAPI spec (`buy_browse_v1_oas3.json`), 2026-11-14:

- `fieldgroups` accepts `MATCHING_ITEMS` (default), `EXTENDED`, `FULL`, and the four `*_REFINEMENTS`.
- **`EXTENDED` adds only `shortDescription` and `itemLocation.city`.**
- `additionalImages` exists on both `ItemSummary` and `Item`, but **no fieldgroup enables it in search**.
  Extra photos require `GET /buy/browse/v1/item/{itemId}` — **+1 call per listing.**
- `getItems` (batch) is restricted to approved partners; assume one call per item.
- Search limit is 200/page; `limit`, `offset`, `filter`, `sort`, `q`, `category_ids` all available.

Consequence: `collect_data.py:604` reads `additionalImages` from search results and therefore almost
certainly obtains **1 photo per listing**, front only. Confirm with a 3-call smoke test once keys exist:

1. `search?q=<card>&limit=5` → is `additionalImages` present?
2. `search?...&fieldgroups=EXTENDED` → does it appear?
3. `item/{itemId}` on one result → how many images?
4. the same `item/{itemId}` response (no extra call) → is `conditionDescriptors` present, and does it carry
   grader, grade and cert number, or a card condition (§11.1)?

### 13.3 Budget

| Resource | Limit | Plan |
|---|---|---|
| eBay Browse | 4,800/day | 93 cards × ~2 pages ≈ 200 calls; + 5k `getItem` ≈ 1–2 days |
| PSA API | ~100/day, approval-gated | 1,000 verified labels ≈ 10 days of lookups |
| sold-comps | 100/mo free, $9 = 2,000/mo | not used for condition work; needed for price continuity later |
| tcgdex | unmetered | 258 pristine images ≈ 25 MB |

### 13.4 Prerequisite: credentials

A `.env` already exists at the root of B's repository, `ML_DataScraper/.env` (checked 2026-11-16; its
contents were not read). B loads it from there, and B's `.env.example` already names `EBAY_CLIENT_ID` and
`EBAY_CLIENT_SECRET`. The eBay keys are in hand but not yet in that file. **The collector cannot run until
both are present.**

`cardlab` reads the same file, so the keys live in one place. The implementing agent does this before any
collector work:

1. Confirm the file exists and that `.env` is ignored by git in both repositories. On a machine where it is
   missing, create it from `.env.example`.
2. **Tell the user the absolute path of the file and stop.** The agent never reads, writes, asks for, or
   echoes key values. The user adds `EBAY_CLIENT_ID` (the keyset's App ID) and `EBAY_CLIENT_SECRET` (the
   keyset's Cert ID) and confirms. Browse mints its OAuth application token from those two.
3. Once confirmed, check that both names are set, without printing them, and run the smoke test (§13.2).

---

## 14. Environment

Parent tree venv is **Python 3.12.14** with numpy 2.5.4, pandas 3.1.0, Pillow 13.0.0, requests 2.34.2,
pyarrow 26.0.0, streamlit 1.66.1.

**Missing: `cv2`, `torch`, `sklearn`.** `cardlab` v0 needs `opencv-python-headless` and `scikit-image`
(for SSIM), and the scorer needs `scikit-learn` (§11a.3). `torch` is needed only for the v1 patch bank (§10.2) and must not be a v0 dependency.

The team repository has no venv yet. Its `pyproject.toml` already declares opencv, torch and scikit-learn
for `cardprep`, so `cardlab` gets its own venv there (`pip install -e ".[dev]"`) and adds `scikit-image`.

Disk: 24 GiB free. 24k source photos ≈ 7 GB; tiles are a bounded cache (§9). `phash` is computed with
`cv2.dct`, so it adds no dependency.

---

## 15. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Fetch | every URL already in B has bytes on disk or a recorded failure reason; `sha256` and `phash` on every file. Needs no eBay keys |
| M1 | Ingest | corpus.parquet with ≥1,500 listings across ≥30 cards, `sha256` on every row, provenance complete. **Requires `.env` to be created and the eBay keys filled in (§13.4)** — with the current 6-card corpus M1 cannot pass |
| M2 | Registration | ≥80 % of fetched single-card photos reach `register_quality ≥ 0.6` on the **card** quad, reported per `holder`; failures carry a reason |
| M3 | Measurement | centering measurable on ≥90 % of registered non-full-art photos, with the synthetic and test-retest precision checks (§8.1) |
| M4 | Tiling | every gradable photo has its tile rows and masks, and any tile can be cropped on demand at native resolution |
| M5 | Scoring | slice 1: the border and silhouette scorers emit per-region scores for ≥95 % of gradable photos. Next steps: all four do |
| M6 | Dataset | slice 1: manifest, `by_card` split and the slice-1 QC items (§12) from one command. Next steps: `by_photo` and the full QC report |
| M7 | Labels | ≥200 verified PSA labels **or** ≥500 rubric labels joined **to gradable tiles**; `by_card` split populated |
| M8 | Scorer | `cardlab score <listing>` returns a score, or a reasoned "can't tell", for any sv01 listing, and beats the most-common-grade baseline on held-out cards (§11a.5) |

**Slice 1 is M0–M4, the slice-1 halves of M5 and M6, and M8.** M7 and the next-step halves of M5 and M6
follow (§3.5).

M0 is unblocked today. M1 needs the eBay keys in `.env` and the smoke test (§13.2). M2–M6 need no PSA
approval and no human annotation, and can be developed against the M0 photos. M8 needs M6 and whatever
labels exist by then. M7 is gated on PSA approval or annotation time; it is a next step, but label
collection can start in parallel.

---

## 16. Definition of "trainable"

Slice 1 trains its first scorer before this bar is met, on rank 1 labels and up, and says so in
`label_basis` (§11a.2). This definition gates the later scorer that is meant to be relied on (N4).

The dataset is marked `trainable = true` in `manifest.parquet` metadata only when all hold:

1. ≥3,000 gradable photos across ≥30 cards, each of those cards with ≥30 gradable photos;
2. ≥500 labels at `label_source_rank ≥ 2` **attached to gradable tiles**, of which ≥100 are on
   `holder != slab`;
3. both splits populated with ≥5 cards per fold in `by_card`;
4. QC report renders, the split-leak assertion passes, and the 100-photo audit sample has been reviewed by
   a human.

Until then the dataset is emitted with `trainable = false` and a coverage report explaining which criterion
fails. **A dataset that says "not trainable yet, here is what is missing" is a deliverable; a dataset that
silently pretends to be trainable is not.**

---

## 17. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| **Resolution ceiling.** ~14 px/mm; a 0.1 mm hairline is ~1.4 px | High | state it: corners/edges/whitening detectable, fine surface scratching not. Do not promise what the data cannot show |
| **Registration error propagates** into centering, warp and every anomaly score | High | explicit `register_quality`, reject path, and the per-card shift check in QC report item 3 |
| **6→93 cards still small for a grade head** | High | `by_card` split is the honest metric; defect scores transfer across artwork better than grades do |
| **Slab→raw domain gap** | High | separate views, mandatory cross-view eval, prioritise rubric labels on raw |
| **Weak labels mistaken for truth** | Medium | `label_source_rank`, `psa_verified`, never promoted |
| **Holo texture flagged as defect** | Medium | region-aware banks, low-frequency features, report holo as unscoreable |
| **Glare occludes surface** | Medium | report coverage; never inpaint |
| **Centering ±0.5 % not achieved** | Medium | synthetic-offset precision test gates the number before it is trusted |
| **Holder mistaken for the card** (sleeve, toploader, slab) | High | inner-quad registration, `holder` covariate, QC funnel by holder (§7.2a) |
| **Most of K3 has no measurable frame or plain border** | High | count from pristine masks (QC item 9); report centering on the framed subset only; add a second set if that subset is too small (P2) |
| **Train/test leak through the same physical card** | Medium | physical-card groups, QC assertion (§6.2, §11.4) |
| **eBay keys** | Low | keys in hand; the user adds them to the existing `.env` (§13.4); M0 needs none; sold-comps remains a fallback source |
| **24 GiB disk** | Medium | tiles are cropped on demand; the materialised cache is bounded (§9) |
| **Two read adapters drift** | Low | contract tests against B and D fixtures |
| **Labels cover only the top of the scale** (most are 9–10) | High | every score carries `trained_range`; the baseline check (§11a.5); seller-declared condition and N1 rubric labels extend the range |
| **First scorer trained on unverified grades** | Medium | `label_basis` on every score; separate accuracy on verified labels as they arrive; never promoted |

---

## 18. Open questions (all with defaults; none blocking)

1. **Exact PSA centering tolerances** — the 10 is confirmed (§8.1). The 9-and-below figures (60/40, 65/35,
   70/30 front; 90/10 reverse) come from secondary guides; confirm them on PSA's page before encoding.
2. **Back-photo prioritisation** — default: `getItem` order = listings with ≥2 `additionalImages`, then
   random. Revisit after 1,000 galleries.
3. **Rubric granularity** — default: per-region severity 0–3 plus a per-card subgrade 1–10. Confirm with the
   team's existing rubric if one exists.
4. **Card scope beyond sv01** — default sv01 rare+; a second set comes in as a held-out test once M8 passes
   (N7).
5. **Whether to keep the sold-comps collector in the image path at all** — yes: its 1,575 photos are the
   first real pixels the pipeline sees (§13.0).
6. **`GLARE_MAX`** — default 0.35 (at most 35 % of a region under glare). The first draft carried two
   conflicting values (§8.5).
7. **Condition descriptors in Browse** — default: treat as rank 1 if present; verify with the smoke test
   (§13.2).
8. **Holder insets** — default: the nominal values in §7.2a; measure a real sleeve, toploader and slab.
9. **Raw-condition mapping** — default: the table in §11a.2; confirm eBay's category names with the smoke
   test and sanity-check the ranges on a few dozen listings.
10. **Minimum coverage for a score** — default: two corners and two edges gradable (§11a.4). Revisit once
    slice 1 shows how often listings fall below it.

---

## 19. Revision triggers

| If | Then |
|---|---|
| <60 % registration success | the quad method, not the dataset, is the problem — stop and fix stage 2 |
| `by_card` vs `by_photo` gap > 30 % | art memorisation confirmed; expand card scope before any training run |
| centering precision test fails | do not ship centering numbers; fall back to a learned centering head |
| PSA approval denied | rubric labelling becomes the only label path; re-plan §11.3 |
| eBay access lost | Tier 0 disappears; sold-comps 1-photo path only; scope shrinks accordingly |
| framed subset too small for RQ1 | add framed cards from a second set (P2) |
| inner quad wrong on > 10 % of the audit sample for a holder type | fall back to flag-and-exclude for that holder; re-plan label yield |
| first scorer does not beat the baseline | do not widen yet; check labels and registration on the audit sample, then pull N1 (labels) forward |
| held-out-card error much worse than seen-card error | the scorer is leaning on something card-specific; find and remove it before adding features |

---

## 20. Changelog

**rev 2 — 2026-11-16 (review fixes).**

- Added stage 0 (`collect` + `fetch`) as the only network-touching stage, and M0 for the photos already discovered (§5, §13.0, §15).
- Replaced the slab policy with a holder policy covering sleeves, toploaders and slabs; added orientation (§7.1, §7.2a).
- The split leak unit is now the physical card, via `item_group`, `phash` and `psa_cert` (§6.2, §11.4).
- Border assumptions: `border_kind`, pristine-referenced colour cast, pristine-centred centering band (§8.1, §8.3, §8.4).
- `gradable` has one writer and a photo-level definition; the glare threshold is consistent (§6.1, §8.5).
- Tiles are a bounded cache rather than a full materialised set (§9, K9).
- `anomaly_render` claims narrowed pending a synthetic-defect test (§10.1).
- Label counts in M7 and §16 now require gradable tiles; a blind labelling subset is added (§11.3, §15, §16).
- Recorded the condition-descriptor lead as a possible label source (§11.1).
- Corrected the grade-distribution arithmetic, the `getItem` day counts and the 15×/16× mismatch (§1.2, §13.1, K3).
- Recorded three confirmed decisions in §4.1 (P1–P3): slabs measured in v0, card scope, collector owner.

**rev 3 — 2026-11-16 (design agreed).**

- Finish line set: a 1–10 score for any sv01 eBay listing; condition only (§1, §3.1, P4).
- Build order: a thin slice to a working scorer, then the rest of the factory as next steps (§3.4, §3.5, K13, P5).
- Added stage 7, the scorer (§11a), anti-goals (§3.3), and a baseline the scorer must beat (M8).
- The scorer is card-agnostic (K14); generalisation is tested on held-out sv01 cards.
- Pricing removed as a driver; the price columns are passed through only (§1, §13.0).
- The eBay keys go in the existing `.env`; the implementing agent points to it and never reads it (§13.4).
- Recorded whose call each choice was (§3.6).

**rev 3.1 — 2026-11-16 (facts corrected after reading the repositories).**

- Recorded where the three codebases and the data actually sit on disk; D has never run (§1.1, §5.1).
- Grade distribution recounted from the data: 91 graded listings and 72 graded sales (§1.2).
- B holds 2,739 distinct photo URLs, not 1,575: the sales table has its own images (§1.2, §13.0).
- A `.env` does exist, at the root of B's repository (§13.4).
