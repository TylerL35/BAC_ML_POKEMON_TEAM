# cardlab neural stage, steps 1–2: corner network and more data (design)

**Date:** 2026-11-29
**Status:** draft for owner approval.
**Builds on:** `2026-11-17-cardlab-stage-2-design.md`, `2026-11-18-cardlab-centering-design.md`, and the
results in `plans/2026-11-17-cardlab-stage-2-results.md` and `plans/2026-11-18-cardlab-centering-results.md`.
**Branch:** new branch `cardlab-neural` from `cardlab-stage-2` (`7949ad3`). *(My call.)*

Step 3, the grader network, is still being designed with the owner. This document fixes only its
evaluation rules (§6), because steps 1 and 2 are judged partly by what they make possible there.

---

## 1. Intent

The project is for the owner's ML club. The owner wants two things:

1. **Higher grading accuracy.** The team's internal bar is beating "always guess PSA 9" on exact
   accuracy, on cards the model has never seen. This is an internal metric, not presentation material.
2. **Real machine learning, explained.** Neural networks the team trains itself, where every architecture
   choice can be justified on a slide by a fact about this data.

Today, no network is trained anywhere. DINOv3 and SAM 2.1 run frozen, and the grader is gradient boosting
over hand-built features.

Why the grader is weak today, from the committed results:

| Finding | Number | What it means for this work |
|---|---|---|
| Always-9 exact accuracy on stage 2's evaluation groups | 765 / 1,409 = **54.3 %** | The bar to beat. Today's best exact is 44.6 %. |
| DINOv3 variant, cards seen in training vs never seen | **0.968** vs **0.441** exact | The model memorises *which card* it is looking at. More distinct cards is the cure. |
| Labelled physical cards, per grade (8 / 9 / 10) | 223 / 765 / 421 | Grade 8 is the binding shortage. |
| ~0.5 mm of card-outline (quad) error | ≈ 10 centering points | The outline error feeds into centering and every region crop. |
| Front centering coverage | 42.9 % (target 70 %) | Blocked mainly by slab outline placement. |

The owner chose this order: **(1)** a corner network, **(2)** more data plus self-supervised adaptation,
**(3)** the grader last. Collection in step 2 starts on day one, because the eBay quota makes it limited by
calendar days, not by effort. Steps 1 and 2 run in parallel.

## 2. Goals, non-goals, anti-goals

**Goals**
- Step 1: a trained corner network that cuts card-outline error on real photos, slabs above all, and lifts
  front centering coverage.
- Step 2: many more distinct graded cards (other Scarlet & Violet–era sets) for training, with grade 8
  first, plus a DINOv3 backbone adapted to card photos by self-supervised training.
- Both: every model choice recorded with its reason and its measured result, ready for slides.

**Non-goals**
- The grader network (step 3, separate design).
- Pricing and decision models.
- Changing the service or `score` defaults. A new model ships only after it passes its adoption rule.
- Grades outside 8–10, and graders other than PSA as labels.

**Anti-goals (failures even if the code works)**
- Any sv01 test-fold photo influencing a model that is later scored on that fold. Self-supervised
  training counts too.
- A corner network that bypasses the existing registration gates.
- Breaking the existing 347 tests, or editing existing test files. New behaviour gets new test files.
- Opening, printing or copying `.env`. Reverting `docs/superpowers/STEERING.md`.

## 3. Constraints

- eBay: 4,800 calls/day (`ebay_daily_call_cap`), shared across all sets through the one call ledger.
- Tests stay offline: synthetic cards, mocked HTTP, no model downloads. Networks in tests are tiny stand-ins
  or mocks.
- Device-agnostic training code (CUDA → MPS → CPU). The owner says compute is not a constraint.
- DINOv3 licence: redistribution includes the licence (already noted in the README).
- Python ≥ 3.11 and torch, as in `pyproject.toml`. New dependencies go in an optional `train` extra.

## 4. Step 1 — the corner network

### 4.1 Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **Keypoint heatmap network, then the existing sub-pixel edge fit** | Precise and keeps the geometry code that already works; needs synthetic training data | **Chosen** |
| Direct regression of 8 corner coordinates | Simple, but known to be imprecise and unstable under large position changes | Rejected; useful as a slide comparison |
| Fine-tune SAM to output card masks | Strong, but masks → quad loses sub-pixel corners, and SAM already covers only 4.7 % of registrations | Rejected |

### 4.2 Architecture

- **Global stage.** The photo is letterboxed to 512 px on its long side. A ConvNeXt-Tiny encoder (DINOv3
  weights, the same family as the grader) feeds a small FPN/U-Net decoder that outputs **4 corner heatmaps**
  at stride 4. Corners are read with a soft-argmax. Corners are ordered in **image order** (`geometry.order_quad`):
  the existing `orient()` already fixes 90°/180° rotation, so the network never has to guess which corner is
  "top-left" on a rotated card.
- **Auxiliary heads** on the pooled encoder features: holder class (none / sleeve / toploader / slab), card
  count (1 vs ≥ 2, to keep `multi_card`), and per-corner "inside the frame" (to keep `cut_off`).
- **Refinement.** The coarse quad goes to the existing `_refine_sides` gradient-normal + RANSAC fit at full
  resolution. An optional local stage (four 128 px crops around the coarse corners → offset heatmap) is
  built **only if** the benchmark shows the global stage + edge fit misses the target. *(Builder decides,
  from the measurement.)*
- **Target inside holders:** always the **card's** corners, never the slab's or the toploader's.

Why, for slides: heatmaps keep spatial structure, so a corner looks the same wherever it sits in the photo.
Pretrained weights because the real labelled data is small. The classic edge fit after the network keeps the
sub-pixel precision that centering needs, where 0.5 mm ≈ 10 points.

### 4.3 Training data

1. **Synthetic, unlimited, exact labels.** Extend `cardlab/synth.py` (it already renders `place`,
   `place_camera`, `place_in_slab`, sleeves, toploaders, glare and `two_cards`, with ground-truth quads). Use
   **real card art** (every pristine reference, including other sets as step 2 adds them, plus
   `back_reference.png` for backs) instead of noise art. Randomise: perspective, holder and grader slab style,
   glare, blur, JPEG quality, noise, white balance, exposure and backgrounds. For backgrounds, use procedural
   textures plus the non-card parts of real eBay photos (taken from photos with high-quality registrations).
   Size: start at ~50k images. *(Builder may change this.)*
2. **Pseudo-labelled real photos.** Real photos whose current registration is very good (`register_quality ≥ 0.9`,
   high `identity_score`, method `rules` or `direct`) are used as extra real training data at lower loss weight.
   Grade labels are never used, so sv01 photos can be used here without leaking grades.
3. **Hand-labelled real benchmark (test only, never trained on).** About **300 real photos**, stratified by
   holder: ~100 slabs (including failures from the 200-photo slab benchmark), ~70 toploaders, ~70 sleeves,
   ~60 bare. Include photos that registration currently rejects. Labelled with a small local click page
   (4 clicks per photo → JSON), about an hour of the team's time. *(My call: no real ground truth exists today.)*

### 4.4 Integration and adoption

- New `register_method == "net"`, and a setting `corner_net: off | fallback | first` (default `off`). Results
  are cached by sha256 like SAM, so re-runs cost no model calls.
- The network's quad goes through `_finalize_registration` and **every existing gate, unchanged**.
- **Adoption rule (all must hold):**
  - on the benchmark, the network's **median corner error in mm** beats the current pipeline's on the photos
    both register, and it rescues some of the current failures;
  - per-holder identity parity within 0.05 (the rule SAM passed);
  - `fallback` vs `first` is chosen by benchmark corner error.
- After adoption, re-run `process`, `recenter` and `centering-check`, and report front coverage against the
  42.9 % baseline and the 70 % target.

### 4.5 What step 1 reports

Corner error (median and p90, mm) by holder for rules vs network. Registration share overall, focus photos
and slabs. Front and back centering coverage. Three network-vs-rules picture pairs for slides.

## 5. Step 2 — more data and self-supervised adaptation

### 5.1 Collection across sets

- Generalise `collect.py` from sv01 to a **set list in config**. Each entry has: set id, printed total
  (replacing `SET_TOTAL = 198`), title codes and names, and a raw file `raw_ebay/<set>.jsonl`. Scope is still
  rare-and-above (`scope_min_rarity_rank`).
- **Which sets:** English Scarlet & Violet–era sets (silver border, the same as sv01, so whitening looks the
  same). Order them by PSA 8 listing volume. *(Builder measures volume with a few searches and picks at least
  six; this is my call, and the owner can override.)*
- **Grade 8 first.** Within the daily cap, graded searches run first, and PSA 8 searches lead.
- **Card list and pristine references** for each set: from `silver/cards.jsonl` if it has the set, otherwise
  from tcgdex directly (where the existing assets come from). `pristine.from_image` runs unchanged.
- **Set matching:** `match_confidence` changes from "names a set other than sv01" to "names a set other than
  the one searched". The **842** already-fetched PSA listings excluded as other-set titles are re-matched
  against the new set list. Those that match get labels without any new eBay calls.
- **Disk:** the 5 GiB guard becomes a setting checked against free space. The default is raised to fit
  the larger corpus. *(Builder sets the default after checking free disk; this is my call.)*

### 5.2 Folds: test stays sv01

- sv01 keeps its 5 folds by physical card, with **the same seed and the same assignments**, so results
  compare directly with stage 2.
- Cards from other sets get `fold = "train_only"`: they join the training side of every fold and are never
  tested.
- The leak check is extended: no physical group (pHash) spans sv01 and another set, and no other-set row
  ever carries an sv01 fold number.

### 5.3 Self-supervised adaptation of DINOv3

- Continue self-supervised training of DINOv3 ConvNeXt-Tiny on region crops (the same 9 regions per side)
  from **non-sv01 photos only**, labelled or not. sv01 photos are never used, so no test-fold image is ever
  seen, even without labels.
- Objective: DINO-style self-distillation (EMA teacher) from the DINOv3 weights. If that is impractical for
  the Hugging Face ConvNeXt port, the builder may use a simpler objective (e.g. BYOL or SimCLR) and must
  record why.
- **Augmentations must keep the defects:** geometric jitter and mild colour changes only. No strong blur,
  solarise, heavy colour jitter, or random erasing near borders and corners, because those erase whitening
  and nicks, which are the signal. This is a good slide.
- Starts once enough non-sv01 crops exist. *(Builder sets the threshold.)*
- Saved under a new model name, so the `(sha256, region, model)` embedding cache keeps it separate.
- **Adoption rule:** the existing `probe.py` probe (PCA 32 → logistic regression), trained on adapted
  features with the same sv01 folds, beats the same probe on frozen DINOv3. It must improve on **both**
  held-out balanced accuracy and log loss.

### 5.4 What step 2 reports

Labelled physical cards per grade, sv01 vs other sets, against the 500-per-grade target. eBay calls per day.
The number of the 842 re-matched listings that gained labels. Frozen vs adapted probe metrics on sv01 folds.

## 6. Evaluation rules for step 3 (fixed here)

- Test is only on sv01 held-out folds, one row per physical-card group, as `grader.train_grader` does today.
- **Team bar:** exact accuracy above always-9, **computed on the same evaluation rows** as the model
  (54.3 % on stage 2's 1,409 groups; recompute after re-processing).
- **Guardrail:** balanced accuracy must not fall below the shipped `measure+dinov3` (0.3745), so the bar
  cannot be met by predicting 9 more often.
- Every report includes the seen-vs-unseen gap (memorisation check) and the confusion table.

## 7. Left to the builder

Decoder details, loss weights, heatmap sigma, synthetic dataset size, the self-supervised hyperparameters
and start threshold, the disk default, the exact set list (≥ 6, ranked by PSA 8 volume), whether the local
refinement stage is needed, and the click-labelling page's look. Task order inside each step, as long as
collection starts first.

## 8. Calls made without the owner (check these)

1. New branch `cardlab-neural`.
2. Corner network = heatmaps + existing edge fit, with auxiliary heads to keep `multi_card` and `cut_off`.
3. A ~300-photo hand-labelled real benchmark that the team labels (~1 hour).
4. Other sets = SV-era English, silver border, ranked by PSA 8 volume, training only.
5. Self-supervised training uses non-sv01 photos only.
6. Disk guard becomes a setting.
