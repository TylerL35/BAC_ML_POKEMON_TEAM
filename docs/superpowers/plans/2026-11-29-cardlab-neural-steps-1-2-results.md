# cardlab neural steps 1–2 — results

Branch: `cardlab-neural` (created from `cardlab-stage-2` HEAD, which contains the plan's
`7949ad3` demo commit plus two later documentation/log commits).

Every live number goes under its task heading. Code tasks are complete when their new
test file and the existing suite are green; live steps record what the data allows.

## Task 1 — benchmark sampling, click page, corner error

Code: `cardlab/cornerbench.py`, tests `tests/cardlab/test_cornerbench_neural.py`.

Live: **waiting on `measured.parquet`** (the current data root has no processed corpus in
this checkout). Once `cardlab process` has run, `cardlab corner-label` writes
`corner/bench_sample.parquet` and `corner/label.html`; the team labels the page and
`cardlab corner-import labels.json` writes `corner/bench.parquet`. Strata counts and the
page path will be recorded here.

## Task 2 — synthetic scenes, shards, pseudo-labels, backgrounds

Pending.

## Task 3 — `CornerNet`

Pending.

## Task 4 — training loop and `corner-train`

Pending.

## Task 5 — inference, gates and the registration hook

Pending.

## Task 6 — live train / benchmark / adopt

Waiting for benchmark labels (Task 1 live step) and a data root with real photos.

## Task 7 — set registry and per-set title matching

Pending.

## Task 8 — card lists and pristine URLs from tcgdex

Pending.

## Task 9 — multi-set collection with grade 8 first

Pending.

## Task 10 — live set choice and daily collection

Waiting on eBay keys and the owner's run. No live calls were made in this session.

## Task 11 — re-matching, `train_only`, frozen sv01 folds, cross-set leak check

Pending.

## Task 12 — `embed --model-path`

Pending.

## Task 13 — self-supervised adaptation and its gate

Pending; live training needs ≥ 30,000 non-sv01 crops.

## Task 14 — final verification and hand-off

Pending.
