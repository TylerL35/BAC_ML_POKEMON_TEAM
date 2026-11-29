# BAC ML Pokémon Team — accurate project summary

Status source: branch `cardlab-stage-2` at `7949ad3` (2026-11-18), 347 tests passing.
Every number below is taken from the committed results files in `docs/superpowers/plans/` or read
directly from the code named in the margin. Where the plan and the code disagree, the code wins and
the difference is called out.

> Scope: this document describes the Pokémon card condition pipeline in this repository. The AnyMaps
> project is a separate codebase and is not verifiable from here, so it is deliberately not covered.

---

## 1. What the project is

A system that estimates the condition grade of a Pokémon card from the photos in an eBay listing.
The full product is three models:

1. **Condition** — how good is the card in these photos? *(this repository; the only one built)*
2. **Pricing** — what is a card in that condition worth? *(specified, not built)*
3. **Decision** — which listings are mispriced? *(specified, not built)*

The work spans two project phases — the repo calls them **slice 1** and **stage 2**, distinct from the
numbered pipeline stages 0–11 inside each phase:

- **Slice 1 — data factory.** Turn haphazard eBay listings into a clean, labelled, geometrically
  standardised corpus: collect, fetch, register, measure, deduplicate, split, embed, QC.
- **Stage 2 — conditioner.** Predict PSA 8 / 9 / 10 from that corpus, plus a local grading service
  teammates can run.

### Scope, exactly

- Set: **Scarlet & Violet base (sv01)**, the **93** rare-and-above cards.
- Grades: **PSA 8, 9, 10** only — the range where labelled data exists and where pricing depends on it.
- Source: eBay Browse API (graded listings first), plus a handed HD pristine card-image database.
- Quota: the call ledger hard-stops at **4,800 eBay calls/day** (`cardlab/config.py`).

### Corpus, as measured

| Measure | Value |
|---|---|
| Distinct listings seen | 36,090 (94,072 corpus rows) |
| Listings with downloaded photos | 5,011 across 93 cards (slice 1) |
| Usable PSA 8/9/10 listings, last refresh | **2,001** (295 / 1,068 / 638) |
| Registered single photos, `register_quality ≥ 0.6` (dataset view) | 11,587 |
| Eligible centering rows (`recenter` view — a different denominator, explained in §4) | 11,753 fronts / 794 backs |
| Training manifest | 121,068 (photo, region) rows, 13,452 photos, 7,462 labels |
| Fold sizes | 19 / 19 / 19 / 18 / 18 cards; cross-fold leak check **PASS** |

---

## 2. Data factory: what each stage actually does

| Stage | Command | Real behaviour |
|---|---|---|
| 0 | `collect`, `galleries`, `fetch` | Browse search per in-scope card; PSA-graded listings always fetched and excluded from `--limit-per-card`; full photo gallery per listing (backs included); downloads photos + the pristine reference for each card; 5 GiB disk guard |
| 1 | `ingest` | Joins candidates to the fetch log → `corpus.parquet`, flags titles naming another set (`match_confidence`) |
| 2 | `register` | Finds the card quad — detail in §3 |
| 3 | `measure` | Centering, silhouette deviation, whitening, colour cast, px/mm — detail in §4 |
| 4 | `regions` | Cuts 9 regions per side straight from the source photo |
| 5 | `anomaly` | Label-free per-region scores, normalised within the photo |
| 6 | `dataset` | Groups duplicate photos (pHash), splits by physical card, builds labels + manifest |
| 9 | `embed` | Frozen DINOv3 ConvNeXt-Tiny per region (SigLIP 2 as comparison), cached by `(sha256, region, model)` |
| 11 | `train-grader` | Trains and compares feature variants, applies the keep rule — detail in §6 |
| — | `score`, `export-runtime`, `serve` | Single-listing answer; runtime bundle; FastAPI service — §8 |

Diagnostics: `env-check`, `smoke`, `qc`, `regcheck`, `slab-bench`, `centering-refs`, `recenter`,
`centering-check`, `centering-audit`.

---

## 3. Registration (finding the card)

The primary path is **not** "Canny, then keep the biggest rectangle". It is a two-step geometric fit:

1. **Foreground mask** (`cardprep/crop.py`): Canny (40/120) on a bilateral + median-smoothed copy,
   edges dilated, then a **flood fill inward from the border seeds** in LAB colour. Edge pixels act as
   walls, so the fill stops at the card. Components under 1 % of the frame are dropped.
2. **Coarse quad**: the largest component's silhouette, reduced to four convex points. A component is
   "card-shaped" when its bounding aspect is within **25 %** of 63:88 (`_CARD_SHAPE_TOL = 0.25`).
   A second card-shaped component at ≥ **40 %** of the largest area → `multi_card`.
3. **Sub-pixel edges**: **200 gradient normals per side** (800 samples). Each samples the **Sobel**
   magnitude and takes the strongest step. One **RANSAC** line per side (1.0 px tolerance, 200
   iterations) discards outliers; the four corners are the line intersections.
4. **Flatten**: homography to a canonical 1024×1430 card with a margin (`geometry.warp_matrix`).

**Gates** (each refuses with a reason rather than guessing):

| Gate | Threshold | Reason |
|---|---|---|
| Convexity | quad must be convex | `not_convex` |
| Photo edge | corner within **2 px** of the frame | `cut_off` |
| Raw angle | corner off 90° by > **25°** | `angle` |
| Final angle | corner off 90° by > **8°** | `angle` |
| Area share | < **15 %** or > **99.5 %** (v2; v1 used 95 %) | `area` |
| Aspect | within **8 %** of true card shape (the 25 % above is only the pre-filter) | `aspect` |
| Composite | `register_quality < 0.6` (residual, aspect, angle, mask IoU) | — |

Gates are checked in a fixed order and the **first** failure is reported, which is what makes the
rejection reasons mutually exclusive in the corpus.

**Holders are modelled, not ignored.** Holder classification distinguishes sleeve / toploader / slab.
Slabs get a dedicated path: find the holder quad, then step inward across 0.4–2.2 mm insets to the card
well using per-grader ratios, plus a **direct Canny slab search** (threshold pairs 30/90, 50/150,
80/200) with a **glare mask** (LAB L > 250, dilated) whose pixels are zeroed so plastic glare is not
taken for an edge. The "edges inside other edges" logic is SAM mask containment.

**Rules v1 → v2 → SAM.** v1 used the outer silhouette; v2 uses the card's true shape with a v1
fallback; SAM 2.1 (hiera-small) rescues the remaining failures, **skipping `multi_card`, `cut_off`
and `no_foreground`** (verbatim in `_SEGMENTER_SKIP_REASONS`), cached by sha256 so re-runs cost zero
model calls.

| Registration result | v1 | v2 + fallback | + SAM (adopted) |
|---|---|---|---|
| Single-photo registration | 29.0 % | 63.4 % | **66.0 %** (11,452/17,348) |
| Focus photos | 31.1 % | 70.4 % | **73.7 %** |
| Slab photos | 10.3 % | 68.3 % | **69.9 %** |

Methods used: rules 5,481 · direct 4,801 · rules-v1 637 · sam 533. Adoption was gated on identity
parity per holder (all within 0.05).

**Identity and orientation.** The pristine reference supplies both: back detection, 90°/180°
correction (`undecided` when the SSIM margin is too small), and `identity_score` = grey SSIM +
LAB-histogram distance. Listings flagged `match_confidence == "mismatch"` (title names another set)
carry no label — **842 of 3,082** title-graded PSA listings were excluded this way.

---

## 4. Centering, measured honestly

Two "front" denominators appear in the centering results and both are correct: `recenter` counts over
every registered row by side (11,753 fronts / 794 backs), while `centering_check` counts over *eligible*
rows by `is_back` (9,195 fronts / 794 backs). Coverage figures use the second.

**How it works.** The card's **artwork** is aligned to the pristine reference with ECC, with bright
glare masked out of the input. The border widths are then read **relative to the reference frame**.
This is the `align` mode and it is the measurement — the overlay images in `centering_check.html` are
diagnostics, not the method. A second `edge` mode searches the border edge directly along scanlines.

**Reference frames** (measured, not assumed): fronts 2.37 / 2.37 / 2.34 / 2.34 mm from 93 card
references; backs 3.20 / 3.20 / 3.66 / 3.66 mm from 297 real backs. Alignment threshold 0.50, set by
calibration (wrong-card p99 = 0.42, right-card p50 = 0.5335).

**Results against the targets** — five of six fail, and the reason is upstream of the measurement:

| Target | Result |
|---|---|
| Back coverage ≥ 70 % | **88.0 % PASS** |
| Front coverage ≥ 70 % | **42.9 % FAIL** (align-only 28.3 %) |
| PSA 10 worse than 60/40 ≤ 5 % | **55.0 % FAIL** — but **19.1 %** with the `edge` fallback excluded |
| Grades separate | FAIL (medians 8: 0.112, 9: 0.111, 10: 0.117) |
| Consistency ≥ 0.80 | FAIL 0.107; **0.562** align-only |
| Timing p95 ≤ 1,000 ms | 2,375 ms on a machine also running the test suite; align p50 247 ms, edge p50 925 ms |

Two causes, both outside the centering code:
1. **The `edge` fallback has no plausibility guard.** It produced a ratio of −0.355 and a negative
   border, and accounts for **181 of 202** PSA 10 outliers. It also once measured a card back that
   registration had labelled a front.
2. **The registration quad is the remaining error.** On slabs it sits on the inner window; on some
   fronts it clips an edge. **~0.5 mm of quad error ≈ 10 points of centering.** This is stage-2 work.

**Does it help the grader?** A little, never alone. Centering-only AUC 0.491 (no signal), but adding
the columns lifts `measure` 0.3302 → 0.3659 balanced and `measure+dinov3` 0.3648 → 0.3745.

---

## 5. Regions and features

**9 regions per side** — `corner_tl`, `corner_tr`, `corner_bl`, `corner_br`, `edge_t`, `edge_l`,
`edge_r`, `edge_b`, `surface_art` — warped straight from the source photo so their masks line up with
the measurement.

**6 scores per region** (exactly six):

| Feature | What it captures |
|---|---|
| `anomaly_border` | LAB colour distance from the expected border colour — edge whitening, corner scuffs |
| `anomaly_silhouette` | outline deviation from the ideal rounded rectangle — nicks, chips, bent corners |
| `whitening_frac` | share of border pixels matching the whitening mask |
| `outline_dev_mm` | largest outline deviation in mm inside the region |
| `sharpness` | Laplacian variance, downscaled, judged against a **per-card, per-region reference** |
| `glare_frac` | share of glare pixels in the region |

That gives **108 region features + 8 global** (centering lr/tb deviation, px/mm, gradable count, four
holder one-hots) = **116 measurement columns**, plus 36 network-probe columns
(`nn_p10`, `nn_grade` per region per side).

Only **2 of the 4** anomaly scorers the design specifies exist (`anomaly_border`,
`anomaly_silhouette`); `anomaly_render` and `anomaly_patch` are specified but not implemented.

Per-region **gradability** is a fixed-order rule chain and the first failure names the reason:
`register` (`register_quality < 0.6`), `resolution` (`px_per_mm < 8`), `region_px` (under 48 px),
`blur` (sharpness under `0.5 ×` the per-card, per-region reference), `glare` (glare over 35 %).

---

## 6. Models

**Region embeddings:** frozen DINOv3 ConvNeXt-Tiny (SigLIP 2 as a comparison), unit-normalised, cached.

**Per-region probes (not a CNN):** each region vector → **PCA to 32 components → StandardScaler →
class-balanced logistic regression** → 3 class probabilities. Emits `nn_p10` (P of grade 10) and
`nn_grade` (expected grade) per region per side. There is **no trained convolutional network
anywhere**: torch is used inference-only (`no_grad`) for DINOv3 and SAM 2.1.

**Grader:** `HistGradientBoostingClassifier` versus class-balanced `LogisticRegression`, selected per
variant. Variants are `measure` (slice-1 features alone) and `measure+<encoder>` for each available
encoder (DINOv3, with SigLIP 2 as the comparison). A network variant is kept only if its held-out
balanced accuracy beats `measure` by ≥ **0.03**.

**Leak rule (`nested_outputs`):** fold *f* is scored with probe outputs trained only on folds ≠ *f*,
so the network columns cannot leak the fold's labels.

**Training protocol:** 5 folds **by physical card** (`split_by_card`, seed 0) — a card is never in two
folds, and duplicate photos/listings of one card ride together — then a **final refit on all cards**
(the "6th" model). Reported metrics: exact agreement, balanced accuracy (mean recall), within-one, and
10-vs-not.

| Bundle | Variant | Exact | Balanced | Within one | 10-vs-not |
|---|---|---|---|---|---|
| b-align | measure | 0.4292 | 0.3659 | 0.9170 | 0.6070 |
| b-align | **measure+dinov3 (shipped)** | **0.4456** | **0.3745** | 0.9251 | 0.6257 |

Chance for three grades is 0.333. **The grader is a real but weak signal: +0.04 balanced accuracy over
chance on cards it has never seen.** That is the headline result of the branch.

---

## 7. What is verified and what is not

**Verified:** pipeline stages run end-to-end on real data; 347 tests pass (synthetic cards, mocked
HTTP, no keys or network needed); registration, centering arithmetic (≤0.0088 on synthetic), region
cutting, dedup/split/leak check, embedding cache, probe and grader training, service API/job store,
and the demo page all have tests.

**Not verified / not built:**

- The Docker service has **never been exercised on real jobs**. No runtime bundle has been exported;
  no `docker compose up`; no examples in `docs/api/examples/`. The service is tested against fakes
  only.
- **Pricing and decision models do not exist.** `score` returns
  `{score, interval, can_tell, trained_range}` — no value, no EV, no mispricing call. Sold-comps
  fetching exists in the handed `cardprep` stage-1 code with a separate API key.
- **CNN fine-tuning** is future work (planned once ~3,000 labelled cards exist; the corpus has ~2,001
  usable listings).
- **Slab registration** still lands on the holder window often enough to block front centering.

---

## 8. Service and demo

- **API:** FastAPI behind `cardlab serve --data-root <runtime> --jobs <dir>`. Endpoints:
  `/v1/health`, `/v1/cards`, `/v1/cards/{id}/reference`, `POST /v1/jobs` (photos or eBay URL),
  `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/files/{name}`, plus `GET /` for the demo page.
- **Job model:** on-disk job store, background worker, one child process per job.
  `job.attempts` counts dispatches; a crashed child is retried **once**, then the job fails as
  `worker_crashed` while the next queued job still completes.
- **Result schema v1** (`docs/api/result-v1.schema.json`, guide in `docs/api/v1.md`): every value
  present-or-`null`-with-a-reason, including per-photo registration, centering, region and timing data
  so a frontend can render intermediate states.
- **Packaging:** `service/Dockerfile`, `docker-compose.yml`, `entrypoint.sh`, teammate README.
- **Demo page:** a single static page served at `/` (no build step) for a live demo; it is the owner's
  own work and is tested separately.

---

## 9. Corrections to the common verbal description

| Often said | Accurate version |
|---|---|
| "A small CNN per region predicts the grade" | PCA(32) + logistic regression per region on **frozen** DINOv3 features; no CNN is trained |
| "5 folds split by card type" | 5 folds **by individual physical card**; grouping exists to keep duplicate listings/photos together |
| "Centering overlays the card edges on the reference" | Centering is **ECC alignment of the artwork** to the reference, measured against the reference frame; the overlays are diagnostics |
| "We mask glare so it isn't taken as an edge" | True in the **direct slab search** and the centering ECC mask; the primary rules path uses the foreground mask and gradient profiles |
| "Slabs break it because we take the largest object" | Slabs have a dedicated holder path (inner-well search + direct Canny). The remaining failure is quad placement on the slab window |
| "Aspect must be within 25 %" | 25 % is the coarse component pre-filter; the acceptance gate is 8 % |
| "Pricing model: image + grade" | Pricing is specified only; no price model exists in this branch |

---

## 10. How to reproduce

```bash
source .venv/bin/activate
pytest -q                      # 347 passed
cardlab --help                 # every stage, 20+ commands
```

Data lives under `CARDLAB_DATA_ROOT` (default `../data`): `corpus.parquet`, `measured.parquet`,
`tiles.parquet`, `embeddings/`, `models/grader-*`, and HTML reports such as
`dataset/centering_check.html`.

### Sources

- `README.md` — setup, commands, current results
- `docs/superpowers/specs/` — condition corpus factory, stage 2, centering, local service, demo
- `docs/superpowers/plans/*-results.md` — every live number quoted above
- `docs/api/v1.md`, `docs/api/result-v1.schema.json` — service contract
- Code: `cardlab/{register,measure,centering,regions,anomaly,dataset,probe,grader,score_listing}.py`
