# cardlab step 3 (GraderNet) — live results

Branch: `cardlab-neural`. Plan: `2026-11-30-cardlab-grader-net.md`.
Spec: `docs/superpowers/specs/2026-11-30-cardlab-grader-net-design.md`.

Every live number goes under its task heading. Code tasks are complete when their new test file and the
existing suite are green; live steps record what the data allows.

## For the owner

| Item | Result |
|---|---|
| Live training (`train-grader-net`) | **not run yet** — waits for the data rebuild (main plan Task 11 Step 6) |
| Adoption verdict | none yet; nothing is adopted |
| Ablation table A–F | not measured live |
| What Task 7 needs | a rebuilt `manifest.parquet` with `train_only`, the corner/SSL adoption decision, and ~10 GiB of free disk for the token cache |

---

## Task 1 — bags from the manifest

Code: `cardlab/gn_data.py`, tests `tests/cardlab/test_gn_data.py`. Merged at `1e21d07` (440 passed after
merge). Review found two Important items; the pool-measurement leak guard was pinned by a new test
(`74762e8`); the "labelled bag with a null fold" item was ruled into Task 4 and is now closed there.

## Task 2 — token images (reference pairing, ring, augmentation, cache)

Code: `cardlab/gn_tiles.py`, `cardlab gn-cache`, tests `tests/cardlab/test_gn_tiles.py`. Merged
(`bd91c46` + `e4c4cfb`, 499 passed after merge). Review found the 0.5 mm ring was **absent on
`edge_l`/`edge_r`** (0 px) and too small on `surface_art` (5 px instead of 7) because the ring's pixel
size used the tile's short side while the mm figure used the canonical height; fixed so all nine regions
get the mm-true ring (7 px at the fixture's 14 px/mm). The `gn-cache` path was also corrected to the
plan's `cardlab_dir/gn_cache`.

## Task 3 — the network

Code: `cardlab/gn_model.py`, tests `tests/cardlab/test_gn_model.py`. Merged (`2f343c2` + `e3007db`, 473
passed after merge). Review found that `ref_available == 0` zeroed the reference features instead of the
difference channel, so a missing reference read as the *largest* apparent difference rather than none;
fixed to a zero difference channel with a test pinning the token-MLP input `[f_p, 0]`.

## Task 4 — training: folds, inner validation, seeds, decision bias, refit

Code: `cardlab/gn_train.py`, `cardlab train-grader-net`, tests `tests/cardlab/test_gn_train.py`. Merged
(`24dfc51` + `1fd75fd`, 551 passed after merge). The reviewer ran the full suite itself (540 passed) and
verified every RED claim empirically. Three findings fixed before merge:

1. **The refit bundle's β was wrong on any real corpus** — `oof["fold"]` is overloaded (`test` rows carry
   the outer fold, `train_seen` rows the bag's own fold), so `drop_duplicates("fold")` picked a
   `train_seen` row for folds 2–4 (true per-fold β8 `[0.1…0.5]` gave `0.12` instead of `0.3`). Now read
   from `history.json["betas"]`, falling back to oof rows filtered to `split == "test"`.
2. **`predict` skipped uncached bags while `_oof_rows` indexed by list position** — probabilities could be
   silently attributed to the wrong group, or IndexError, whenever a photo was missing or uncuttable on
   disk (exactly Review Focus 1). Now `predict_scored` returns the scored group ids, `run_cv` matches by
   group id, raises on a length mismatch, and records skipped bags per fold/split in
   `history.json["skipped"]`.
3. **`config.json["backbone"]` recorded `"custom"`** on the real path (a `lambda` factory), losing the
   model identity; the CLI now passes the real name and the bundle records it.

## Task 5 — evaluation, holder splits, other-set raw CV, ablations, adoption

Code: `cardlab/gn_eval.py`, `cardlab grader-net-report`, `run_cv`'s `oof_raw.parquet` amendment, and
`GraderBundle.heldout`, tests `tests/cardlab/test_gn_eval.py` (+ `tests/cardlab/test_gn_heldout.py`).
Commit `eb0f784`.

### The five "flaky" tests are not flaky, and they are not Task 5's bug

STEERING 17:40 ET asked for names, reproduction and a verdict before Task 5 merges.

**Names** (the five failures from the implementer's run 2):
`tests/cardlab/test_fetch.py::test_fetch_keeps_every_url_and_explains_failures`,
`tests/cardlab/test_fetch.py::test_fetch_is_resumable`,
`tests/cardlab/test_fetch_checkpoint.py::test_a_killed_run_keeps_the_chunks_it_already_logged`,
`tests/cardlab/test_fetch_checkpoint.py::test_chunks_do_not_change_a_complete_run`,
`tests/cardlab/test_score_listing.py::test_score_listing_fetches_the_gallery`.

**Reproduction on `cardlab-neural` HEAD without Task 5** (main checkout, `cd21a07`):

| When | Result |
|---|---|
| while the live `cardlab fetch` was running and free disk was under the 5 GiB floor | `5 failed, 10 passed` (the five above) — reproduced twice, including each file run alone |
| after the live fetch finished and free disk recovered to **5.48 GiB** | the same five node ids, **20 consecutive runs: 0 failures** |
| each of the five ids in isolation | passes |

**Root cause:** `fetch._DiskGuard` refuses to download once free space on the data volume drops below
`settings.free_space_min_gib` (default 5 GiB), and it returns the status `"error"` for every URL it
skips. That floor is a property of the **host machine**, not of `tmp_path`: the tests build
`Settings(_env_file=None, data_root=tmp_path)` but inherit the 5 GiB floor, so whenever the machine's real
free space dipped under 5 GiB — which it did while the live fetch was downloading 41,000 photos — every
"fetch succeeded" assertion failed. The tests measured the host's disk, not the code.

**Verdict:** **not Task 5's bug** (Task 5 touches `gn_eval.py`, `grader.py`, `cli.py`; the failures are in
`fetch.py`-dependent tests and reproduce on HEAD without it). It is case 2 of the STEERING protocol — a
test that depends on a resource outside `tmp_path` — plus a genuine live signal: **the data volume is at
5.48 GiB free, i.e. at the fetch floor.** Free space is the owner's call, so this is reported to him.

Small fix to be dispatched (own reviewer, new test file): make the fetch tests independent of the host by
lowering the floor for the test session, and pin the guard's behaviour with a mocked free-space reading.
Until then: **do not run full suites in parallel with a live fetch.**

## Task 6 — attention pictures

Not started; waits for a trained run.

## Task 7 — live runs

Not started. Blocked on: the data rebuild (main plan Task 11 Step 6), the corner-network adoption
decision, and free disk.
