# cardlab Stage 2 — Design Spec (rev 3)

**Date:** 2026-11-17
**Status:** rev 2 approved by the owner on 2026-11-17. Rev 3 (§8, same day, after Tasks 1–4 ran) approved by the owner; §8 overrides B1a and the registration targets where they differ.
**Supersedes:** `docs/superpowers/specs/2026-11-16-cardlab-stage-2-design.md` and its plan
`docs/superpowers/plans/2026-11-16-cardlab-stage-2.md`. Slice 1's real-data results changed what stage 2
has to do first; both files are kept for history and should not be executed.
**Builds on:** `docs/superpowers/specs/2026-11-14-condition-corpus-factory-design.md` (rev 3.1) and
`docs/superpowers/plans/2026-11-16-cardlab-slice-1-results.md`.

---

## 1. Intent

The owner wants the scorer to tell PSA 8, 9 and 10 apart for any sv01 listing. That is the range the
labels cover, and the range that matters for pricing.

Slice 1 showed that the scorer cannot do this yet, and that the reason is not the model:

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

So stage 2 does three things, in order: get the graded photos onto disk, make card-finding work on them
(with a pretrained network where rules fail), and only then grade 8 / 9 / 10 with a pretrained network.

## 2. Decided by the project owner (2026-11-17)

- **Target:** distinguish PSA 8, 9 and 10. Grades below 8 are out of scope.
- **Order:** a network for finding the card first, a network for grading second.
- **Approach:** download every graded listing; fix card-finding with better rules first and a pretrained
  segmentation model for what the rules still miss; grade with a pretrained image model.
- **Grading network:** DINOv3 ConvNeXt-Tiny, a CNN, used **frozen** (its weights are not changed; only a
  small model on top learns from our labels). SigLIP 2, already used by `cardprep`, is run as a comparison.
  The DINOv3 licence (custom; commercial use allowed; redistribution must carry the licence) is accepted.
- **Fine-tuning** waits for stage 3, at roughly 3,000 labelled cards.
- Scope stays sv01, the 93 rare-and-above cards; only PSA grades are trained on (unchanged from rev 1).

## 3. Goals, non-goals, anti-goals

**Goals**

- At least 1,000 PSA-labelled sv01 listings (8, 9 or 10) with a usable photo.
- Slab registration of at least 80 % (from 41 %), since slabs hold the graded labels.
- Registration of at least 80 % on fetched single-card photos (spec M2); never below 60 % (spec §19).
- Centering measurable on at least 70 % of registered photos of plain-border cards.
- A scorer that predicts 8, 9 or 10, judged on cards it never saw by exact-grade accuracy, balanced accuracy
  (so 8s count as much as 10s) and a confusion table.

**Non-goals**

- Fine-tuning any network (stage 3).
- Grades below 8, other graders, cards outside the 93.
- Human labelling, PSA cert verification, `anomaly_render`, `anomaly_patch`.

**Anti-goals** (failures even if everything runs)

- A card-finder that "succeeds" on the wrong shape: a slab, a mat, a box. Every relaxed rule and the
  segmentation model must pass the correctness check in §5.2.
- A grading network that reads the artwork. It only ever sees card regions with the background greyed
  out, and it is judged on cards it never saw.
- A reported gain that comes from leakage (§5.5).
- Keeping the network because it exists (§5.6).

## 4. Approaches considered

1. **Pretrained card-finder for what rules miss, then a pretrained grading network (picked by the owner).**
   Attacks the step that failed in slice 1, including the card inside a slab, where the graded labels are.
   Costs a heavier model and about a second or two per photo on the owner's Mac, so it runs only on photos
   the rules reject.
2. **Looser rules only, then the grading network.** Cheapest. Probably cannot find the card inside a slab,
   so most graded photos would stay unusable. Kept as phase B1, the first half of approach 1.
3. **Train our own card-finder** on the 3,717 photos that registered plus synthetic scenes. It would learn
   mostly from easy photos and add a training project before any grading.

Dropped: one network on whole photos (memorises artwork; spec K5), and fine-tuning a grader now (22 labels).

For the grading backbone: SigLIP 2 (a vision transformer trained on image–caption matching, resizes every
crop to 384 px), DINOv3 ConvNeXt-Tiny (a CNN with strong local-detail features, takes any crop size), and a
plain ImageNet CNN. DINOv3 ConvNeXt-Tiny was picked because wear is small local texture and the crops are odd
sizes (about 180 px corners, long thin edges); SigLIP 2 stays as the comparison because it is already in the
repository.

## 5. Design

Five phases, A to E. Each ends with numbers written to a results file
(`docs/superpowers/plans/2026-11-17-cardlab-stage-2-results.md`), and later phases depend on earlier ones.

### 5.1 Phase A — get the graded photos

| Change | What |
|---|---|
| Graded-first fetch | Every collected listing with a PSA title grade of 8, 9 or 10 is downloaded, outside `--limit-per-card`, unless its title names a different card number (`match_confidence == "mismatch"`). The cap still applies to the rest. |
| Galleries | One `getItem` call per PSA-labelled listing (about 1,460 calls), for its other photos, especially backs. |
| Graded search | A second search per card, `"{name} {local_id} PSA"`, up to 5 pages, to surface slabs the general search buries. |
| Deeper and repeated sweeps | Up to 5 pages for the general search; `--refresh` re-runs add new listings without duplicates. |

All eBay calls go through the existing call ledger (4,800 a day) and are resumable. The 5 GiB disk guard
stays. Expected size: about 1.5–3 GB of new photos.

Rev 1's `conditionDescriptors` and graded-filter questions are settled: descriptors carry only
`Card Condition`, so grades come from titles; whether eBay's graded-condition filter works in search is
checked with one call, and the graded search falls back to the title query alone if it does not.

### 5.2 Phase B — find the card

**B1. Better rules.** These changes go to `register.py`:

- **True shape before the shape check.** Estimate the card's real width-to-height ratio from the four
  corners, correcting for tilt, using the standard rectangle-from-perspective method
  (Zhang and He's whiteboard-scanning method, with the camera's focal length estimated from the same quad).
  When the focal length cannot be estimated (tilt along one axis only), the outline counts as card-shaped
  if any focal length between 0.6× and 2.0× the image's long side makes it so. A fixed fallback was tested
  and was up to 14 % wrong (plan clarification 1). The 8 % aspect check is applied to that estimate, not to
  the raw outline.
- **Corner-angle check on the raw outline** widens from 90° ± 8° to 90° ± 25°, because tilt alone moves
  corners well past 8°. Squareness is enforced by the true-shape check instead.
- **Cards that fill the photo.** The 0.95 area cap rises to 0.995, provided all four corners lie at
  least 2 px inside the image. A card cut off by the photo's edge is still rejected (`cut_off`), because
  its corners cannot be graded.

**B1a. Slabs.** *(Rev 3: the outer-outline-then-inner-search design below is replaced by a direct search for the card; see §8.1. The causes stay true.)* Slabs hold nearly all of the graded labels and register only 41 % of the time. Reading
`cardlab/register.py` (2026-11-17) shows three causes:

1. **The slab outline is rejected before anyone looks inside it.** `find_card_quad` applies the card-shape
   check to the largest outline in the photo. A slab is about 81 × 135 mm (shape ratio about 0.60, 16 % off
   a card's 0.716), so when the whole slab is visible it fails as `aspect`, and `find_inner_quad` never
   runs. Sleeves (1.3 % off) and toploaders (5 % off) pass, which is why they register at 98–99 %. The
   slabs that did register are mostly photos where the card itself, not the slab, was the largest outline.
   Spec §7.2a intended the opposite: find the holder, then register the card inside it.
2. **The inner search takes the first strong edge inward from each side.** In a slab that is usually the
   slab's moulded inner frame, or the label at the top, not the card.
3. **The inner checks assume one slab size and a flat photo.** They require an inner outline within 4 % of
   card shape on the raw image and 58–68 mm wide, measured against an assumed 81 × 135 mm slab. PSA, CGC and
   BGS slabs differ in size, and slabs are often photographed tilted under lights, with glare on the
   plastic.

Changes:

- **Let holder-shaped outlines through.** An outline whose true shape (as in B1) is within 8 % of a slab's
  (0.60) or a toploader's (0.75) goes on to the inner search instead of being rejected as `aspect`.
- **Look for the card, not the first edge.** Inside a holder, each side's candidate edges within the
  allowed inset range are collected; the four that form the most card-like outline win. "Card-like" means
  true shape within 8 % of a card's, straight lines with a low fit residual, and insets plausible for the
  holder. For slabs the top inset must be the largest, because the label sits above the card.
- **Per-grader slab sizes.** The grader comes from the title. PSA, CGC and BGS each get nominal outer
  dimensions and inset ranges, measured from a handful of real photos per grader and recorded in
  `config.py`; an unknown grader uses the widest range.
- **Glare.** Gradient samples inside blown-out glare (`L > 250`) are ignored when fitting the card's
  edges, so a reflection on the plastic is not mistaken for an edge.
- **Then SAM 2.1** (B2) for slabs these rules still miss. A slab is where it helps most: the card inside is
  a separate object to it.

Target: at least 80 % registration on slab photos, reported separately for PSA, CGC and BGS, and passing
the correctness check below.

**B2. Pretrained segmentation model.** SAM 2.1, the "segment anything" model from Meta (Apache 2.0), runs
only on photos that B1 still rejects, which includes slabs whose inner card the rules could not find. At
about 1–2 s per photo on the Mac, the roughly 4,000–5,000 rejected photos take a few hours, so it suits an
overnight run. `cardlab score` uses the same fallback, so scoring a live listing whose photos the rules
reject takes a few seconds longer. It runs in automatic mode and outlines every object; each outline is
turned into a quadrilateral and kept only if:

- its true-shape ratio is within 8 % of a card's;
- it covers 5 % to 99.5 % of the photo, with all four corners inside the image;
- it fills at least 90 % of its own quadrilateral (a card is a solid shape).

Of the survivors, the largest wins, except that when one card-shaped outline sits inside another (a card
inside a holder), the innermost wins and `holder` is set from the inset, as in spec §7.2a. The existing
line-fit refinement then runs on the winner's edges, and `register_quality` is computed as before.
`register_method` records `rules` or `sam`.

Model size is the builder's call between the tiny and small checkpoints, chosen by the correctness check
below on a 200-photo sample. Results are cached by photo `sha256`, so re-runs are free.

**Correctness check, for B1 and B2 alike.** A relaxed rule or the segmentation model is adopted only if the
photos it newly registers look like the right card as often as the photos that already registered. Using
the existing `identity_score` (comparison with the card's reference image), on front photos with a known
card:

- the newly registered photos' median `identity_score` is within 0.05 of the already-registered photos'
  median; and
- no more than 5 % of the newly registered photos score below 0.3.

A change that fails this is not adopted, and the results file says why. Either way, a registration audit
page (`data/cardlab/dataset/registration_audit.html`) shows 20 random photos per method and per failure
reason, with the found outline drawn on, for the owner to look over. It is not a blocker.

**Stop rule.** If registration of fetched single-card photos is still under 60 % after B1 and B2, stop and
report before phase D (spec §19).

### 5.3 Phase C — make centering measurable

Centering matters most for telling a 10 from a 9, and it is measurable on only 1.2 % of photos even though
the measurement is precise on synthetic cards. Phase C first finds out why: an audit of 50 registered
photos of plain-border cards that came out `frame_occluded`, with the search band and the found frame
line drawn on. It then fixes the cause. The likely candidates, none confirmed:

- the reference image's frame position not lining up with real cards (the asset's 0.7273 shape is
  stretched to 0.7159);
- the ±60 % search band being too narrow for real printing variation;
- glare or sleeve edges inside the band.

Target: centering measurable on at least 70 % of registered photos of plain-border cards, with the
synthetic precision check still passing. If that is not reached, report the share and continue; centering
is a scorer feature, not a gate.

### 5.4 Phase D — region features from the pretrained network

- **Backbone:** DINOv3 ConvNeXt-Tiny, pretrained on LVD-1689M, frozen, in evaluation mode. Comparison:
  `google/siglip2-base-patch16-384` (the model `cardprep` uses), also frozen. The DINOv3 weights on Hugging
  Face may require accepting the licence on the model page and a Hugging Face login; if so, the
  implementing agent stops and asks the owner to do that, and never handles the token itself.
- **Input:** each gradable region crop from slice 1's `cut_regions`, at its native size and never enlarged
  for DINOv3 (ConvNeXt takes any size of 32 px or more). Pixels outside the card are painted neutral grey.
  Corners and edges are flipped or rotated into one orientation (card at the bottom right for corners,
  card below for edges), so all four corners feed one model. Edges are cut into squares the height of the
  strip, embedded separately, and averaged. ImageNet normalisation.
- **Output:** one 768-number vector per region (global average pool of the last stage), unit length,
  cached by `(sha256, region, model)`.
- **Both sides:** front and back regions are embedded. The back of every English card is the same
  design, so back regions are a clean wear signal.

### 5.5 Phase E — grade 8, 9 or 10

**Per-region probe.** One small model per region kind (corner, edge, surface), shared across sides:
standardise, 32 principal components, then multinomial logistic regression over {8, 9, 10}. Its outputs
per region are `nn_p8`, `nn_p9`, `nn_p10` and `nn_grade` (the expected grade).

**Scorer.** Slice 1's scorer becomes a three-class ordinal model over {8, 9, 10}. Its inputs are slice 1's
measurement features plus the per-region probe outputs. It reports:

- the predicted grade;
- `p8`, `p9`, `p10`;
- the expected grade as `score`;
- the existing `interval`, `can_tell` and `reason` fields.

The model type (gradient-boosted trees with class weights, or ordinal logistic) is chosen on held-out
cards, as in slice 1. Training rows are PSA 8, 9 and 10 point labels only.

**Leak-free evaluation** (unchanged from rev 1 §5.4). When the scorer is evaluated on fold *f*, every probe
output it sees comes from probes that never saw fold *f*. Fold *f*'s regions are scored by probes fitted
on the other four folds; the other folds' regions are scored out-of-fold among themselves. The saved
scorer uses probes fitted on everything.

**Enough data per grade.** A labelled listing is usable when its photos together give at least two
gradable corners and two gradable edges, which is the scorer's own coverage rule. Phase E trains the
three-class scorer only if there are at least 100 usable labelled listings of each grade. If 8s fall short, it trains 9 versus 10 only, reports how many 8s are
missing, and the saved scorer says so in `trained_range`.

### 5.6 Keep or drop, and how it is judged

Three scorers are trained and compared on the five `by_card` folds (cards the scorer never saw):
measurements only, measurements + DINOv3 probes, and measurements + SigLIP 2 probes.

- **Reported for each:** exact-grade accuracy, balanced accuracy (the mean of per-grade recall), a 3 × 3
  confusion table, within-one accuracy, accuracy for 10 versus not-10, and the "always the most common
  grade" baseline.
- **Kept:** the network variant with the higher balanced accuracy, and only if it beats measurements-only
  by at least 3 percentage points. Otherwise measurements-only is saved and the results say the network
  did not earn its place.
- **Seen versus unseen:** the gap is reported for each as a diagnostic; a large gap means artwork is
  leaking in.

### 5.7 Output changes

`cardlab score` keeps its fields and adds:

- `p8`, `p9`, `p10`;
- per region, `nn_grade` when the saved scorer uses the network;
- `register_method` for the photos used.

`trained_range` is `[8, 10]`, or `[9, 10]` when 8s were short.

### 5.8 Stage 3 gate

Fine-tuning is worth trying at about 3,000 PSA-labelled physical cards across at least 60 of the 93 cards,
with at least 500 of each grade. The stage 3 design would fine-tune the same ConvNeXt end to end over all of
a listing's region crops, pooled with attention, with an ordered 8 < 9 < 10 output. Phase E's results end
with the counts and a recommendation.

## 6. Constraints

- Everything runs on the owner's Mac (Apple Silicon, PyTorch's GPU backend `mps` where available, CPU
  otherwise). No cloud GPU.
- Disk: about 20 GiB free; the 5 GiB guard stays. Model weights: SAM 2.1 tiny or small (tens to a couple of
  hundred MB), DINOv3 ConvNeXt-Tiny (about 110 MB).
- `torch`, `transformers` and the SAM 2 package may be imported only inside the functions that need them, so
  importing any other `cardlab` module never loads them.
- All slice 1 global constraints still hold: no writes outside `<data_root>/cardlab/`, network only in the
  collector and fetch (plus first-time model downloads), flag never drop, no upscaling of stored tiles, never
  read or print `.env`.
- Slice 1's tests are not edited; new behaviour gets new tests. Tests never download a model; they use fakes.

## 7. Whose call was what

**The owner's:** the 8–10 target; card-finding before grading; approach 1; DINOv3 ConvNeXt-Tiny frozen,
compared with SigLIP 2; fine-tuning later; the DINOv3 licence.

**The spec writer's (not yet confirmed):**

- **Graded-first fetch:** excludes listings whose title names a different card number.
- **Slabs:** the B1a design (holder-shaped outlines go to the inner search; the best card-like outline,
  not the first edge; per-grader slab sizes; glare masking) and the 80 % slab target.
- **Card-finding:** the B1 rule values (true-shape method and its focal-length fallback, ±25° raw angles,
  0.995 area cap) and the correctness-check thresholds (median within 0.05; at most 5 % below 0.3).
- **SAM 2.1:** run only on rule failures and slabs; its mask filters.
- **Centering:** the 70 % target.
- **Grading:** both sides embedded; 32 components; logistic probes; the 100-per-grade minimum; balanced
  accuracy with a 3-point margin as the keep rule; the stage 3 numbers.

**Left to the builder:** the SAM checkpoint size (chosen by the correctness check); batch sizes and device
handling; cache layout; how the audit pages look; the scorer's model type, by held-out results; command and
argument names; module layout.

## 8. Revision 3 (2026-11-17, owner-approved)

Written after phase A ran (Tasks 1–3) and rules v2 for the card's own outline landed (Task 4). Phase A
grew the corpus to 17,348 single photos and 3,123 downloaded PSA 8/9/10 listings, but registration fell
to 29.0 % (slabs 10.3 %, PSA slabs 4.6 %), leaving 379 graded listings with a usable photo. The owner
reviewed contact sheets of 50 random failed PSA slab photos and a prototype fix, and approved these
changes.

### 8.1 Slabs: find the card directly

**Evidence (50 random failed PSA slab photos, 2026-11-17).** The failures start before any slab code runs,
in the foreground mask (flood fill from the photo's border):

| What happens | Share |
|---|---|
| The slab fills the photo (tight seller crops): the mask is the whole frame, and the measured "outline" is the photo's own edge (shape 0.59–0.60 = the photo's proportions) | about 40 % |
| The mask leaks into a textured background (wood, cloth, stands) | about 20 % |
| A clean slab outline, rejected for its shape or searched inward to the slab's frame instead of the card | about 40 % |

An outer-outline-first design (rev 2's B1a) can only reach the last group, and Task 4's `cut_off` gate
rejects tight crops outright. But in nearly every photo the card has a crisp edge against the slab's well,
and the card is the largest card-shaped quadrilateral in the photo (the slab body and label are the wrong
shape). A prototype that searches the whole photo for it, with glare masking, edge-support checks and a
"step in from the well to the card" rule, found the card in 35 of the 50 at 0.07 s a photo.

**Change.** When the title is graded, the holder hint is a slab, or the outer outline is slab- or
toploader-shaped, registration searches the whole photo for the card directly (`find_card_direct`, plan
Task 5b) and only falls back to slice 1's inner search when that finds nothing. Lots of slabs are refused
as `multi_card`. `register_method` records `direct` for these. Per-grader slab sizes are no longer needed.
SAM 2.1 (B2) still runs on what remains.

**Real-photo benchmark.** Synthetic slabs always sit on clean backgrounds, which is why synthetic tests
pass while real photos fail. A fixed sample of 200 real failed PSA slab photos (seed 0, from the rules-v1
baseline, other-set listings excluded) is re-registered and drawn on a contact sheet
(`dataset/slab_bench.html`). Target: at least 50 % found by the rules alone; reported, not a stop.

The synthetic slab is also corrected: rev 2's drew the card's border in the slab body's colour, so the
card's edge was invisible. The card now sits in a dark well 1.5 mm wide, as real slabs show it.

### 8.2 Listings from other sets

752 of 3,082 downloaded PSA 8/9/10 listings (24 %) have titles naming another set: Japanese (SV1V, SV1S,
SV1a), Sword & Shield, Destined Rivals, Paldean Fates and others. 89 of the 379 "usable" listings are among
them. They get through because their titles carry no `NNN/198` number to contradict, and `identity_score`
does not separate them (median 0.61 against 0.71; all above 0.5), since the same Pokémon's art differs only
slightly across sets and languages.

**Change.** A title naming another set makes the listing `match_confidence = "mismatch"` (plan Task 5a has
the exact pattern, checked on 25 random flagged titles, all correct). Mismatched listings stay in the corpus
(flag, never drop), are not fetched as graded-first, and carry no training label. The correctness check's
`identity_score` thresholds are kept for what they catch (non-cards, wrong shapes), but they are not a
wrong-card filter.

### 8.3 Registration targets on the photos that matter

Phase A added many gallery photos (extra angles, backs, seller logos and notice cards). The registration
targets and the stop rule (§3, §5.2) are now measured on **focus photos**: each listing's main photo
(`position == 0`) for listings not flagged `mismatch`. The overall share is still reported.

### 8.4 Slab photos in training, raw photos in use

Nearly every label comes from a card photographed through slab plastic, while the listings to be scored
are mostly bare, sleeved or toploaded. The grader is therefore also judged separately on held-out photos
in slabs and not in slabs (`by_holder`, report only). A large gap is a finding for the results file and
the stage 3 recommendation; it does not change the keep rule.

### 8.5 Whose call

**The owner's:** replace B1a with the direct search; filter other-set titles; focus photos for the targets;
the slab-vs-raw check. **The spec writer's:** the prototype's constants as starting values (tunable only by
the real-photo benchmark), the 50 % benchmark target, the focus-photo definition, and the title pattern.

