# cardlab Stage 2 — results

Plan: `docs/superpowers/plans/2026-11-17-cardlab-stage-2.md` (rev 2).
Spec: `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` (rev 2).
Branch: `cardlab-stage-2`, created from `cardlab-slice-1` at `4857e89`.

Every live step appends its numbers under the task's heading below. A stop condition writes its
question at the top under "Question for the owner" and the build waits.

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

## Task 4: True card shape and rules v2 for the card's own outline

## Task 5: Slabs — holder-shaped outlines and a card-seeking inner search

## Task 6: Segmentation fallback (SAM 2.1)

## Task 7: Pipeline wiring, the correctness check, the audit page, and adoption

## Task 8: Make centering measurable on real photos

## Task 9: Region embeddings (DINOv3 ConvNeXt-Tiny and SigLIP 2, frozen)

## Task 10: Per-region probes for 8 / 9 / 10

## Task 11: The 8 / 9 / 10 grader, its variants, and the keep rule

## Task 12: `score` with the grader, the segmentation fallback and probabilities

## Task 13: Final run, results and the stage 3 recommendation
