> **SUPERSEDED (2026-11-17).** Do not execute. Replaced by `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` and `docs/superpowers/plans/2026-11-17-cardlab-stage-2.md`.

# cardlab Stage 2 — Design Spec

**Date:** 2026-11-16
**Status:** Draft, written at the project owner's request while slice 1 is being built. It starts only when slice 1 is complete, and two of its choices wait on slice 1's results (§6).
**Builds on:** `docs/superpowers/specs/2026-11-14-condition-corpus-factory-design.md` (rev 3.1) and the slice 1 plan. Nothing here changes slice 1.

---

## 1. Intent

Slice 1 ends with a working but rough scorer: handcrafted measurements, a small model, and labels from six cards' worth of listings plus one eBay sweep of 93 cards. Stage 2 makes it better in the two ways the owner asked for:

1. **A more complete training set**: more listings, and more graded copies, of each of the 93 sv01 cards in scope.
2. **A neural network**, used where it can raise accuracy and kept only if it does.

## 2. Decided by the project owner (2026-11-16)

- Stay inside sv01. No cards from other sets, even for training.
- A scorer that mostly covers grades 8 and up is acceptable. Stretching the scale downward is not a goal of this stage.
- Collection stays at the 93 rare-and-above cards. The priority is more data on each of them. Commons and uncommons are left out, because few of them will have many listings.
- More data comes from the eBay API.
- Stage 2 is planned now and built after slice 1; the slice 1 plan is not edited.

## 3. Goals, non-goals, anti-goals

**Goals**

- Get more listings for each of the 93 cards, now and over the following weeks.
- Find more graded listings per card, and more photos of each graded listing.
- Add a neural-network wear signal per card region, and measure honestly whether it helps.
- Report accuracy the way an 8-to-10 scorer should be judged: exact-grade accuracy and a confusion table, next to the baseline.

**Non-goals**

- Fine-tuning a network (a later stage, gated in §7).
- Human labelling, the `anomaly_render` and `anomaly_patch` scorers, PSA cert verification.
- Any card outside sv01, and sv01's commons and uncommons.

**Anti-goals** (failures even if everything runs)

- A network that reads the artwork. It only ever sees card regions, and it is judged on cards it never saw.
- A reported gain that comes from leakage. Every network feature used in evaluation is produced by a model that never saw the listing being evaluated.
- Keeping the network because it exists. If it does not beat the measurement-only scorer by a clear margin, the saved scorer does not use it.

## 4. Approaches considered for the network

1. **Frozen pretrained encoder plus a small per-region probe.** Embed each region crop with the image model `cardprep` already uses, then train one tiny model per region kind (corner, edge, surface) that predicts the listing's grade from that crop. The scorer gets one number per region. Few labels are enough, no GPU training, and the per-region number is something a person can read.
2. **Frozen encoder, embeddings fed straight to the scorer.** Simpler, but it hands a model with a few hundred labelled cards several thousand input numbers. It would overfit.
3. **Fine-tune a network on region crops.** The highest ceiling. It needs far more labelled cards than slice 1 will have; §7 sets the bar for trying it.
4. **One network on the whole photo.** Ruled out by K5 of the main spec: it memorises artwork.

**Picked: 1** (the spec writer's call; the owner asked for a network, not for a particular one). Approach 3 becomes stage 3 if the data gets there.

## 5. Design

### 5.1 Collection

| Change | What | Cost |
|---|---|---|
| Depth | up to 5 result pages per card, stopping when eBay has no more | varies; popular cards only |
| Graded sweep | a second search per card restricted to graded listings | 93 calls per page |
| Galleries | one `getItem` per PSA-labelled listing, for its other photos and its condition descriptors | 1 call per labelled listing |
| Re-sweep | run the same searches again later; new listings are added and known ones are not duplicated | the same as a first sweep |

The scope stays at the 93 cards slice 1 collects. All of it runs through the existing call ledger (4,800 a day) and is resumable.

The six cards collected so far each had a few hundred active listings, so deeper paging will add little by itself. More data per card comes mainly from the graded sweep, the galleries, and re-sweeping over the following weeks as new listings appear.

Only PSA grades are trained on, as in slice 1.

### 5.2 Region embeddings

- **What is embedded:** the front-side region crops of every photo that belongs to a PSA-labelled card, plus the crops of any listing being scored.
- **Preparation:** pixels outside the card are painted neutral grey, so the network never sees the table or the sleeve edge. Corners and edges are flipped or rotated into one orientation (card at the bottom right for corners, card below for edges), so four corners teach one probe.
- **Edges** are long thin strips. Each is cut into squares, each square is embedded, and the vectors are averaged.
- **Model:** `google/siglip2-base-patch16-384`, the one `cardprep` uses. The model resizes its input, so a small crop is enlarged on the way in; that is the model's preprocessing, not a stored upscaled tile.

### 5.3 Probes

One probe per region kind: principal components (32) followed by ridge regression, predicting the card's PSA grade from one region vector. Its output per region is `nn_grade`.

### 5.4 Honest evaluation

A probe's output is a feature the scorer trains on, so a careless setup lets a card's own label leak into its own features. The rule:

- When the scorer is evaluated on fold *f*, every `nn_grade` it sees was produced by probes that never saw fold *f*: fold *f*'s crops are scored by probes fitted on the other four folds, and the other folds' crops are scored out-of-fold among themselves.
- The saved scorer uses probes fitted on everything, which is what scoring a new listing needs.

### 5.5 Keep or drop

Two scorers are trained and compared on held-out cards: measurements only, and measurements plus `nn_grade`. The network version is saved only if its held-out error is more than 5 % lower. Held-out error is measured on cards the scorer never saw, so that one number already tests whether the network learned wear and not artwork. The gap between seen-card and unseen-card error is reported for both versions as a diagnostic.

Otherwise the measurement-only scorer is saved, and the results say the network did not earn its place.

### 5.6 Output

`cardlab score` is unchanged in shape. When the saved scorer uses the network, each region in the output also carries its `nn_grade`, and `label_basis` and `trained_range` keep their meaning.

## 6. What waits on slice 1's results

| Slice 1 finding | Effect here |
|---|---|
| The smoke test shows whether eBay returns condition descriptors | If not, the graded sweep relies on titles and the gallery calls bring photos only |
| Whether eBay's graded-condition filter works in search | If not, the graded sweep searches by title text ("PSA") |
| Registration and holder accuracy on slabs | Graded listings are slabs. If slab registration failed slice 1's audit, fix that before collecting more slabs |

## 7. Gate for stage 3 (fine-tuning)

Stage 2's results end with a recommendation. Fine-tuning is worth trying when there are at least 3,000 PSA-labelled physical cards across at least 60 of the 93 cards. Below that, the recommendation is more collection first. (A rule of thumb, the spec writer's call.)

## 8. The spec writer's calls, and what is left to the builder

**Calls not yet confirmed by the owner:** approach 1; the 5 % keep-or-drop margin; 32 components and the ridge strength; fronts only for the network; galleries only for PSA-labelled listings; the stage 3 gate.

**Left to the builder:** batch size and device for the encoder; the on-disk layout of cached vectors beyond what the plan names; the exact wording of results.
