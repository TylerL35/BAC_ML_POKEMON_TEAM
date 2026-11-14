# Condition Corpus Factory — Design Spec

**Date:** 2026-11-14
**Status:** Draft, awaiting review
**Author:** condition-model workstream
**Package:** `cardlab` (new)
**Scope:** gets us from "raw scraped listings" to "processed, labelled, split-ready training data for the Pokémon card condition model".

---

## 1. Context

The project has three models: a **condition** model (this workstream), a **pricing** model conditioned on
condition, and a **decision** model that finds mispriced listings. This spec covers only the input side of
the condition model.

Three research questions drive the project. Two of them are decided inside this spec:

- **RQ1** — can a granular, self-administered condition scale detect value differences that discrete PSA
  grades hide? → answered by the centering measurement and the per-region defect scores.
- **RQ2** — how accurately can condition be estimated from seller-provided listing photos, given
  lighting/angle/quality variance? → answered by per-region quality/occlusion accounting, not by a single
  aggregate score.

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

### 1.2 Measured inventory at the time of writing

Verified by reading `ML_DataScraper/data/` and the eBay OpenAPI spec on 2026-11-14.

| Item | Value |
|---|---|
| Cards in catalog | 258 (full sv01 roster) |
| Cards in scope | **6** — `sv01-253…258` (Miraidon ex, Koraidon ex, Nest Ball, Rare Candy, 2 basic energies) |
| Listings | 1,575 (all 6 cards) |
| Listing image URLs | 1,575, **all distinct image hashes** (no exact stock-photo reuse) |
| Photos downloaded | **0** (`data/store/images/` empty) |
| Sales | 1,192 (2026-08-01 → 2026-10-23) |
| Snapshots | 2,984 over 2 sweeps |
| `comps.jsonl`, `psa_queue.jsonl` | never created |
| PSA certs verified | **0** |
| Pristine images available | 258 (URLs); 600×825 WebP, ~95 KB each |

Grade distribution of the 91 graded listings: PSA 10 ×23, PSA 9 ×33, PSA 8 ×4, PSA 7 ×1, PSA 5 ×1,
other graders / half-grades ×10 — i.e. **90 % of labelled supply sits at PSA 9–10**.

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

- Produce, from the existing collectors, a **corpus of registered, region-tiled, quality-annotated card
  photos** with per-region defect scores and honest gradability flags.
- Compute **centering deterministically** with better precision than PSA's half-point scale.
- Produce **label-free supervised signal** (border whitening, silhouette deviation, structural damage,
  patch anomaly) so training can start before PSA labels arrive.
- Join labels from all sources with **provenance that cannot be silently upgraded**.
- Emit **manifests and card-grouped splits** that a trainer reads with no further joining.

### 3.2 Non-goals (explicitly out of scope for this spec)

- The composite 1–10 grade head and any supervised grade regressor.
- Pricing model, decision model.
- The card-identity matcher (the pristine images make one possible; it is a separate spec).
- The annotation UI. `cardlab` defines the label file format; building the UI is separate work.
- Rewriting, merging, or modifying A, B or D. Only the `getItem` photo path in D is patched, and that patch
  is described in §13.2, not here.

---

## 4. Decisions

| # | Decision | Choice | Why | Revisit when |
|---|---|---|---|---|
| K1 | Integration shape | **Approach 3**: new `cardlab` package reads B and D read-only, owns its own store | zero rewrite risk; teammates' collectors keep working; factory independently testable. B and D duplicate listings, but that argument is better settled after 500 processed cards than before | if maintaining two read adapters costs more than merging them (~month 3) |
| K2 | Photo source for condition | **eBay Browse** (free, 4,800 calls/day) | photos-per-card is the binding constraint, not quota; Browse gives 1 free primary image and up to 6 via `getItem` | if eBay ToS/keys become a problem |
| K3 | Card scope | **sv01 rare+ (93 cards)**, expandable | 16× current listings, spans rare → hyper so border and holo styles vary | after 5k processed photos |
| K4 | Label strategy | **PSA verified** (anchor) + **human rubric** (primary for raw) + **title regex** (weak, never promoted) | only PSA gives verified truth; only rubric covers raw cards | PSA approval denied |
| K5 | Model input | **Region tiles at native resolution + numeric geometry**, not a whole-card resize | preserves corner detail, makes supervision multiplicative, and makes the tile layout *be* the PSA rubric | tile ablation shows whole-card wins |
| K6 | Centering | **deterministic geometry**, no ML | free, explainable, more granular than PSA | never as ML; ML only to repair unmeasurable cases |
| K7 | Anomaly features | **v0 handcrafted (no torch)**, **v1 patch memory bank (torch)** | v0 ships without a GPU dependency and is enough to build/evaluate the pipeline; v1 is an upgrade behind the same interface | v0 recall insufficient |
| K8 | Failure handling | **flag, never drop** | registration failures are the most interesting rows to inspect; matches the masterplan rule | — |
| K9 | Derived image policy | keep source photos, regenerate derived tiles | 24 GiB free disk; 24k photos ≈ 7 GB | hosted storage |

---

## 5. Architecture

### 5.1 Boundary

`cardlab` never touches the network, never writes to `data/silver/` or `data/cards.db`. It owns one root:
`data/cardlab/`.

```
        READ-ONLY INPUTS
  B: data/silver/{cards,listings,images}.jsonl
  D: data/cards.db (cards, listings, photos, psa_certs)
  pristine: assets.tcgdex.net URLs from B's cards.jsonl
  ebay: data/cardlab/raw/ebay/*.jsonl   (owned; written by the Browse collector)
                    │
                    ▼
  1 ingest    → corpus.parquet         one row per (item, photo), resolved card_id, provenance, labels
                    │
                    ▼
  2 register  → quad, homography, register_quality
                    │
                    ▼
  3 measure   → centering, silhouette, per-region quality, px_per_mm
                    │
                    ▼
  4 tiles     → canonical tiles + masks at native resolution
                    │
                    ▼
  5 score     → border whitening, silhouette deviation, low-freq render diff, patch anomaly, identity score
                    │
                    ▼
  6 dataset   → label join, card-grouped splits, manifests, QC report
```

Each stage is a separate module with a declared contract, a Parquet input and a Parquet output. Stages never
delete rows; they add columns and flags.

### 5.2 Directory layout

```
data/cardlab/
  raw/ebay/<set>.jsonl          Browse collector output (search results + getItem payloads)
  pristine/<set>/<local_id>.webp
  corpus.parquet                 stage 1
  registered.parquet             stage 2
  measured.parquet               stage 3
  tiles/<sha256>/<tile>.png      stage 4 (derived, regenerable)
  scores.parquet                 stage 5
  dataset/
    manifest.parquet             stage 6 — the training input
    labels.parquet
    splits.json
    qc.html
```

### 5.3 Key spaces

| Constant | Value | Rationale |
|---|---|---|
| `CARD_ASPECT` | 0.715882 (63/88 mm) | true card geometry |
| `CANON_W`, `CANON_H` | 1024 × 1430 | fixed low-frequency comparison space (0.7161) |
| `NATIVE_WARP` | card long side in source px, never upscaled | tiles come from this |
| `PX_PER_MM` | derived per photo, nominal 14 | from quad area; calibration target |
| `MIN_REGION_PX` | 48 | below this a region is ungradable |

---

## 6. Stage 1 — ingest

**Input:** B's JSONL, D's SQLite, Browse collector output, pristine URLs.
**Output:** `corpus.parquet`, one row per candidate photo.

### 6.1 Schema

```
photo_id            # "<source>:<item_id>:<position>"
item_id, card_id, source
position, url, local_path, sha256, duplicate_of
card_set_id, card_local_id, is_back
match_confidence    # high | no_number | mismatch | unknown
is_slab             # from title/slab detection if available; default null (unknown)
title, price, ended_at, buying_format, best_offer_accepted, seller
src_w, src_h, bytes
--- labels (joined, with provenance) ---
grade_raw, grader, grade_source        # title | condition | psa_api | human | none
grade_bucket                           # raw | psa_9 | psa_10 | ... | unknown
psa_cert, psa_grade, psa_verified      # bool; true only if it came from the cert API
label_source_rank                      # 3=psa_verified 2=human 1=title 0=none
--- filled by later stages, never overwritten ---
quad_xy, warp_matrix, register_quality, register_reason
aspect_error
centering_lr, centering_tb, centering_measurable, centering_reason
silhouette_dev_mm, sharpness, glare_frac, jpeg_quality, color_cast
px_per_mm, gradable, gradable_reason
anomaly_border, anomaly_silhouette, anomaly_render, anomaly_patch, identity_score
```

### 6.2 Rules

- **`sha256` is written at ingest, before any processing.** It is the dedupe key and the leak-proof split
  key, and it is the only thing that cannot be recovered if a download is lost.
- Duplicate `sha256` across listings → keep the earliest-seen row, set `duplicate_of`; the duplicate is
  still available for splitting decisions but never counted twice in coverage stats.
- `card_id` is passed through from B/D. When `match_confidence != high`, the row is kept and flagged.
- Pristine images are downloaded once per card into `pristine/<set>/<local_id>.webp`. They are **not**
  processed further; they are reference and mask sources only.
- All labels are recorded with `grade_source` and `label_source_rank`. **A title regex can never produce
  `psa_verified = true`.**

### 6.3 Failure handling

Unreadable files, non-image payloads, and zero-byte downloads are recorded with `gradable = false` and a
`gradable_reason`, never dropped.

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
   `CANON_W × CANON_H` for the low-frequency scorers.

`register_quality ∈ [0,1]` combines: line-fit residual, aspect error, quad convexity/angle error, and
agreement between the quad mask and the foreground mask.

### 7.2 Failure handling

`register_quality < 0.6` → `gradable = false`, `gradable_reason` set, row retained. The QC report surfaces
these rows for inspection. Registration failures are expected to be concentrated in multi-card photos,
slab photos, and heavy glare; the reason string must distinguish them.

### 7.2a Slab policy

On a photograph of a graded slab, the largest quad is **the slab, not the card**. Registering it would
measure the holder, not the card, and silently corrupt centering and every geometry-derived score. v0 rule:

1. Detect slab (`is_slab` from the listing, or a slab-shaped quad with an inset card region).
2. If `is_slab` is true, **do not measure**. Set `gradable = false`, `gradable_reason = "slab_unsupported"`.
3. The row still contributes its **verified PSA label** to `labels.parquet` — the label is usable even when
the photo is not.

A card-inside-slab crop is a later enhancement, not a v0 requirement. This keeps 91 slabbed listings in the
label set without letting them poison the geometry.

### 7.2b Back-photo inference

`is_back` is set deterministically in this stage, because back tiling (§9) requires it. Every English
Pokémon card back is the same design: a distinctive blue border, the Pokémon logo, a Pokéball. Compare the
registered warp against one **universal back template** at low frequency (downsample to 64×90, LAB histogram
distance) and against the card's pristine *front* asset. Whichever is closer wins; ties and low margins set
`is_back = null` with a reason. No per-card reference is needed for the back.

### 7.3 Identity score

Because the warp already exists, identity becomes nearly free: compare the canonical warp with the card's
pristine asset at low frequency (downsample both to 64×90, compare LAB histograms + SSIM). Emit
`identity_score ∈ [0,1]`. This is a **flag**, not a proof; the real matcher is a later spec. It costs one
comparison per row and catches the ~2.5 % title-mismatch rate measured today.

---

## 8. Stage 3 — measurement

Everything in this stage is deterministic. No ML.

### 8.1 Centering

Target: better precision than PSA's half-point scale.

1. From the registered quad, take a 3 % inward band on each side.
2. In each band, locate the **printed frame edge** — the boundary between the card's outer border and the
   art/inner frame. Detect as a step in LAB with subpixel refinement, then **fit a line over the full side
   length** and take the mean offset. A quadratic term is allowed to absorb mild lens distortion.
3. Distances from the card edge to the frame: `L, R, T, B` in mm via `px_per_mm`.
4. `centering_lr = L / (L + R)`, `centering_tb = T / (T + B)`.

**Precision model.** A naive per-pixel scan yields ±2–4 %, which straddles PSA's 9/10 boundary and is
useless. Line fitting over the full edge length averages hundreds of samples and brings this to **±0.5 %**,
which is the design target. The QC report must include an empirical precision check on synthetic warps
(known offsets, known noise) before any centering number is trusted.

**Reference tolerances** (front; confirm against PSA's current published standards before encoding as
thresholds): 10 → 55/45 or better · 9 → 60/40 · 8 → 65/35 · 7 → 70/30.

**Unmeasurable cases.** Full-art cards may run art to the edge with no measurable frame. Then
`centering_measurable = false` with a reason (`no_frame`, `frame_occluded`, `low_resolution`). **Never emit
a fabricated number.** The pristine asset supplies the nominal frame geometry when it exists.

### 8.2 Silhouette and edge wear

- Compare the observed card outline with an ideal rounded rectangle in canonical space (corner radius taken
  from the pristine asset, else fitted). `silhouette_dev_mm` = maximum outward/inward deviation, in mm.
- Corner nicks, chips and bent corners are shape deviations, so this transfers across all cards without any
  per-card reference.

### 8.3 Border whitening

For each side, take the border band. Model its colour in LAB (median + MAD). Whitening = fraction of pixels
that are simultaneously lighter and less saturated than the band's own median by more than k·MAD. Report
per side, plus a score normalised against the card's cleanest side (self-reference — no labels needed).

This band is **not holo**, so the score is immune to the foil problem. On the card **back** it is even
stronger: every English Pokémon card back is the same blue design, so a single universal template works for
the whole corpus.

### 8.3a Back-photo scoring

On the back, whitening is measured against a **single universal template** rather than per-card geometry,
because every English Pokémon card back is identical. This makes the back the cheapest and most reliable
defect signal in the project and the recommended first target for a trained model.

### 8.4 Per-region quality

| Metric | Definition |
|---|---|
| `px_per_mm` | `sqrt(card_area_px) / sqrt(63 × 88)`, from the registered quad |
| `sharpness` | Laplacian variance on each tile, normalised to a fixed tile size (replaces the uncalibrated global 100.0) |

The absolute sharpness threshold is not a magic constant. `SHARPNESS_MIN_REL` (default `0.5`) multiplies the
**median sharpness of the same tile type across the corpus**, computed once per run and stored in the run
metadata. This keeps the gate meaningful when the source population changes.
| `glare_frac` | fraction of pixels with `L > 250` and low local chroma variance, per region |
| `jpeg_quality` | blockiness / high-frequency energy ratio, 1–100 estimate |
| `color_cast` | grey-world distance measured on the border band, which is nominally neutral |

### 8.5 Gradability

```
gradable = register_quality >= 0.6
        and px_per_mm >= 8
        and sharpness >= SHARPNESS_MIN_REL * median_sharpness[tile_type]
        and (1 - glare_frac) >= 0.35   # per region, not per photo
        and slab_policy_allows(tile)
```

Gradability is **per region**, not per photo. A photo can be edge-gradable and surface-ungradable.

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
| `full_canonical` | whole card, fixed 1024 long side | 1024 × 1430 | identity, gross damage |
| `back_full`, `back_edge_*` | back of the card, same tiling | — | edges/corners/surface |

Two non-negotiable rules:

- **Corner tiles include background and are shipped with an alpha/mask channel.** A tile cropped strictly
  inside the card cannot show a nicked corner; a tile without a mask teaches the model wood grain and
  carpet.
- **No upscaling.** If a region is below the resolution floor, it is flagged, not interpolated.

Every tile row carries: `photo_id`, `tile_name`, `path`, `canonical_box`, `native_box`, `px`, `mask_path`,
`sharpness`, `glare_frac`, `gradable`.

---

## 10. Stage 5 — anomaly scoring

Label-free scoring. Four independent scorers, each emitting a per-region score in [0,1] plus a gradability
flag. They are deliberately complementary: no single scorer sees everything.

| Scorer | v0 (no torch) | Detects | Blind to |
|---|---|---|---|
| `anomaly_border` | colour-distance whitening (§8.3) | edge whitening, corner scuffs | interior damage |
| `anomaly_silhouette` | outline deviation from ideal rounded rect | nicks, chips, bent corners, edge loss | surface, centering |
| `anomaly_render` | SSIM + gradient orientation on σ-blurred canonical warp vs pristine asset | creases, dents, bends, tears, missing chunks | anything at high frequency |
| `anomaly_patch` | v0: LAB + LBP + gradient-orientation histograms per patch, robust z-score. v1: PatchCore memory bank over frozen ViT features | scratches, print lines, localised surface defects | global shape, occlusion |

### 10.1 Why `anomaly_render` is legitimate

Direct pixel diffing against a pristine asset is hopeless (§1.3). But after hard blurring (σ ≈ 8–16 px) the
frequencies that carry print rosette, holo etching and JPEG artefacts are discarded, leaving only gross
structure. That is exactly what creases, bends, dents and tears change. This scorer is cheap, needs no
labels, and is the only one that can see "the card is physically deformed", which no self-referential method
can detect because a crease changes the baseline everywhere.

### 10.2 Patch memory bank — the design constraint

A global patch bank will flag legitimate holo texture as anomalous. Therefore:

- **region-aware banks** (border / text box / art / holo field), using the pristine asset's region masks;
- **low-frequency patch features**, so the etched texture does not dominate;
- **rarity-aware grouping**, because a hyper rare's art region is not a common's;
- **cold start is allowed**: build the bank from robust statistics over the corpus itself
  (median/MAD per region per rarity), then flag outliers. This works with zero labels.

### 10.3 Occlusion is reported, never invented

Glare occludes. It destroys information; it does not merely perturb it. So:

| Phenomenon | Treatment |
|---|---|
| Specular glare | detect → mask → **report coverage**. Never inpaint. |
| Holo / foil | region masks + low-frequency features + local contrast normalisation; report holo regions as unscoreable |
| Colour cast | correct using the border band as a neutral reference |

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
| 1 | `title` / `condition` | any listing whose title names a grade | unverified; **never promoted** |
| 0 | none | most raw listings | no signal |

`label_source_rank` is carried into the manifest so a trainer can filter to rank ≥ 2 without joins.

### 11.2 The slab/raw domain gap

Verified grades exist only on **slabs**; the deployment target is **loose cards in seller photos**. The
manifest carries `is_slab` and the dataset **emits two views**: `slab` and `raw`. Cross-view evaluation is
mandatory, not optional: a model trained on slabs and evaluated on slabs proves nothing about RQ2.

Rubric labels on raw cards are therefore not a nice-to-have; they are the only labels that match the
deployment domain.

### 11.3 Label acquisition plan (parallel to build)

| Source | Rate | Notes |
|---|---|---|
| PSA cert API | ~100/day, approval-gated | queue in `psa_certs`; one call per cert, no retries |
| Human rubric | ~10–15 s/image with anomaly triage | 500 images ≈ 2 h, not 8–10 h, because the human confirms ranked anomalies instead of hunting |
| Inter-annotator agreement | 100 images × 2 annotators | measures the label-noise ceiling before any model is trained on it |

The annotation UI is out of scope; `cardlab` defines only `labels.parquet`:
`photo_id, tile_name, label_type, value, annotator, labelled_at, seconds_spent`.

### 11.4 Splits

Two splits, both emitted, because they answer different questions:

1. **`by_card`** — group by `card_id`, k=5. Tests generalisation to unseen artwork. This is the deployment
   question for SV.
2. **`by_photo`** — all cards present in train, hold out photos. Tests robustness to photo quality. Report
   alongside `by_card`; disagreement between the two is the signature of art memorisation.

In both cases the grouping key includes `sha256`, so a duplicate photo can never appear on both sides of a
split.

### 11.5 Dataset outputs

```
manifest.parquet   one row per (photo, tile) with all metrics, labels, split assignment
labels.parquet     raw label records with annotator and provenance
splits.json        {"by_card": {...}, "by_photo": {...}}
qc.html            the QC report (below)
```

The manifest is the contract: a trainer reads it and nothing else.

---

## 12. QC report

`qc.html` must render, without manual work:

1. **Coverage funnel** — discovered → downloaded → registered → gradable, per stage, with rejection reasons.
2. **Centering** — L/R and T/B distributions; count measurable vs reason.
3. **Anomaly distributions** — per scorer, per card, per rarity. Cards whose whole distribution is shifted
   are a red flag for registration error.
4. **Label coverage** — counts by `label_source_rank`, per card.
5. **Duplicate rate** — rows collapsed by `sha256`.
6. **Random sample grid** — 100 photos with quad overlay, tiles, and scores. This is how a human audits the
   factory.

---

## 13. Data acquisition plan

### 13.1 Photo tiers

| Tier | Photos/listing | Calls | Yield at 93 cards | Budget |
|---|---|---|---|---|
| 0 — search image only | 1 (front) | 0 extra | ~24k front photos | free |
| 1 — `getItem` galleries | up to 6 (front, back, close-ups) | **1 per listing** | 24k → 6 days; 5k → 1 day | +1 each |

**Tier 0 is a 15× scale-up over the current 1,575 at zero incremental cost**, since the search
`image.imageUrl` can be rewritten `s-l500` → `s-l1600`.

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

### 13.3 Budget

| Resource | Limit | Plan |
|---|---|---|
| eBay Browse | 4,800/day | 93 cards × ~2 pages ≈ 200 calls; + 5k `getItem` ≈ 1 day |
| PSA API | ~100/day, approval-gated | 1,000 verified labels ≈ 10 days of lookups |
| sold-comps | 100/mo free, $9 = 2,000/mo | not used for condition work; needed for price continuity later |
| tcgdex | unmetered | 258 pristine images ≈ 25 MB |

### 13.4 Prerequisite: credentials

`data/` in the parent tree has `.env` containing **only** `SOLDCOMPS_API_KEY`. eBay keys exist in
`.env.example` but are not filled in. **The collector cannot run until `EBAY_CLIENT_ID` and
`EBAY_CLIENT_SECRET` are present.**

---

## 14. Environment

Parent tree venv is **Python 3.12.14** with numpy 2.5.4, pandas 3.1.0, Pillow 13.0.0, requests 2.34.2,
pyarrow 26.0.0, streamlit 1.66.1.

**Missing: `cv2`, `torch`, `sklearn`.** `cardlab` v0 needs `opencv-python-headless` and `scikit-image`
(for SSIM). `torch` is needed only for the v1 patch bank (§10.2) and must not be a v0 dependency.

Disk: 24 GiB free. 24k source photos ≈ 7 GB; tiles are derived and regenerable.

---

## 15. Milestones

| # | Milestone | Done when |
|---|---|---|
| M1 | Ingest | corpus.parquet with ≥1,500 listings across ≥30 cards, `sha256` on every row, provenance complete. **Requires eBay keys (§13.4)** — with the current 6-card corpus M1 cannot pass |
| M2 | Registration | ≥80 % of downloadable photos reach `register_quality ≥ 0.6`; failures carry a reason |
| M3 | Measurement | centering measurable on ≥90 % of registered non-full-art photos, with an empirical precision check |
| M4 | Tiling | all gradable photos produce the tile set at native resolution with masks |
| M5 | Scoring | all four scorers emit per-region scores for ≥95 % of gradable photos |
| M6 | Dataset | manifest + splits + QC report generated end-to-end from one command |
| M7 | Labels | ≥200 verified PSA labels **or** ≥500 rubric labels joined; `by_card` split populated |

M1–M6 need no PSA approval and no human annotation. **M7 is the only gated milestone**, and it runs in
parallel from week one.

---

## 16. Definition of "trainable"

The dataset is marked `trainable = true` in `manifest.parquet` metadata only when all hold:

1. ≥3,000 gradable photos across ≥30 cards;
2. ≥500 labels at `label_source_rank ≥ 2`, of which ≥100 are on `is_slab = false`;
3. both splits populated with ≥5 cards per fold in `by_card`;
4. QC report renders and the 100-photo audit sample has been reviewed by a human.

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
| **eBay keys / ToS** | Medium | Tier 0 needs no extra calls; sold-comps remains a fallback source |
| **24 GiB disk** | Low | keep source, regenerate derived; prune derived on demand |
| **Two read adapters drift** | Low | contract tests against B and D fixtures |

---

## 18. Open questions (all with defaults; none blocking)

1. **Exact PSA centering tolerances** — default to 55/45, 60/40, 65/35, 70/30 and verify against PSA's
   current published standards before encoding.
2. **Back-photo prioritisation** — default: `getItem` order = listings with ≥2 `additionalImages`, then
   random. Revisit after 1,000 galleries.
3. **Rubric granularity** — default: per-region severity 0–3 plus a per-card subgrade 1–10. Confirm with the
   team's existing rubric if one exists.
4. **Card scope beyond sv01** — default sv01 rare+; expand when M6 passes.
5. **Whether to keep the sold-comps collector in the image path at all** — default yes, as a 1-photo
   fallback.

---

## 19. Revision triggers

| If | Then |
|---|---|
| <60 % registration success | the quad method, not the dataset, is the problem — stop and fix stage 2 |
| `by_card` vs `by_photo` gap > 30 % | art memorisation confirmed; expand card scope before any training run |
| centering precision test fails | do not ship centering numbers; fall back to a learned centering head |
| PSA approval denied | rubric labelling becomes the only label path; re-plan §11.3 |
| eBay access lost | Tier 0 disappears; sold-comps 1-photo path only; scope shrinks accordingly |
