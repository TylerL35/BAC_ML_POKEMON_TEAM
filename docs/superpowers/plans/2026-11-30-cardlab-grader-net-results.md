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

## Pod environment (GPU runbook §1–2, 2026-11-30 22:00–22:25 ET)

Stage-1 pod (owner-deployed 20:47 ET, pod `awful_teal_thrush`, CA-MTL-1, $4.73/hr): **8× NVIDIA A40**
(46–49 GB each), **96 vCPU**, **503 GB RAM**, network volume `breakable_aqua_perch` 280 GB at
`/workspace`. Repo at `/workspace/repo` (branch `cardlab-neural`, cloned over the pod's own deploy key),
`CARDLAB_DATA_ROOT=/workspace/data` (also in `~/.bashrc` and `/workspace/env.sh`).

- Python **3.12.3** · torch **2.15.0+cu132** (CUDA **13.2**, `device_count() == 8`, `cuda.is_available()`
  True, `is_bf16_supported()` True → the §8.2 `--amp` bf16 path applies on Ampere) · transformers
  **5.24.1** · pandas 3.1.2 · fastapi (service extra). Mac venv for comparison: torch 2.15.0,
  transformers 5.23.0, pandas 3.1.1 — no meaningful drift.
- **The runbook's `pip install -e '.[dev]'` is not enough on a fresh pod**: `tests/cardlab/test_service_app.py`,
  `test_service_demo.py`, `test_service_packaging.py` fail at collection with
  `ModuleNotFoundError: No module named 'fastapi'`. Install `-e '.[dev,service]'` (done).
- First pod suite (all 8 GPUs idle, rsync uploading in the background):
  **596 passed, 1 skipped, 2 failed in 730.67 s** (full log `/workspace/logs/setup2.log` on the pod).
  Both failures are **pod-only and not on the training path**; neither reproduces on the Mac
  (606 passed at the same commit):
  1. `tests/cardlab/test_gn_model.py::test_loss_drops_when_overfitting_three_bags` — **passes in
     isolation**, twice (`27 passed in 33.51 s` and `34.09 s`, `-p no:randomly` in the second), and in the
     whole `test_gn_model.py` file; it failed only inside the randomized full-suite run on a loaded pod.
     Treated as the STEERING 17:40 class of finding (order/load dependence), pending a verdict.
  2. `tests/cardlab/test_service_app.py::test_worker_child_startup_failure_marks_failed` —
     **deterministic** on the pod, reason `timeout` instead of `worker_crashed`. Root cause measured, not
     guessed: the `spawn` child's import chain (`cardlab.service.app` + torch + cv2 + transformers) costs
     **20.2 s** on the pod, while the test passes `job_timeout_s=10` and polls for only 10 s — so the
     parent terminates the child as a timeout before it can raise. The product default is
     `job_timeout_s=600`, so nothing real is affected; the test's 10 s budget assumes a faster host.
- Owner's rsync still uploading at 22:25 ET (~22 GB of the Mac's 39 GB at `/workspace/data`); the rebuild
  (runbook §3) waits for it plus one `--no-owner --no-group` top-up pass.
- Corner-label fix (STEERING 21:00 + 21:22) merged before the pod work: `30b0c4c` → merge `44c138c`,
  Mac suite **606 passed**. Review found no blocking issue (all Low: `seeds=` not cross-checked in
  `merge_shards`, strict `isinstance(local_path, str)`). No `bench_sample.parquet` / `label.html`
  regeneration anywhere — the owner's copy is untouched.

### Both pod-only failures fixed (owner-approved test edits) — pod suite now 0 failed

The owner approved the two test-only edits after `OWNER-QUESTION.md` (`.superpowers/sdd/OWNER-QUESTION.md`):
`33cc612` → merge `2a718b2`, reviewer **APPROVE** (verified the diff is byte-identical to the approved patch,
no assertion weakened, `cardlab/` untouched, and that the overfit test no longer depends on the ambient RNG
state: with the RNG pre-seeded to the known-bad seed the old file fails at ratio 4.264 and the patched one
gives 3.2e-23).

- `test_gn_model.py`: `torch.manual_seed(0)` before building the net (the init was unseeded; measured
  ratios 0.0–4.26 depending on the init, and 11.95 on the pod).
- `test_service_app.py`: `startup_budget_s = 180` feeding `job_timeout_s` and a `2 *` poll deadline (the
  `spawn` child's import chain measured **20.2 s** on the pod against a 10 s budget). All four assertions
  unchanged; a `worker_crashed` reason still requires two real child crashes (`attempts == 2`).
- Mac suite after the merge: **606 passed**.
- **Pod suite at `2a718b2`: 605 passed, 1 skipped, 0 failed in 751 s** (log `/workspace/logs/suite4.log`).
  606 collected on both hosts; the one skip is `tests/cardlab/test_sources.py`'s "B's data is not on this
  machine" guard, which is true on the pod by design. (The earlier expectation of "598 passed" predates the
  7 corner-label tests merged in `44c138c`.)

## Runbook §2–3 on the pod: data copy verified, then a rebuild blocker found

**Data copy (verified 2026-12-01 00:41 ET).** The owner's rsync plus his own parallel top-up passes left
1,436 files missing; one top-up pass from the Mac (`rsync -a --no-owner --no-group`, own pane, log
`logs/rsync-topup-2026-12-01.log`, 0 errors) closed it. Per-directory file counts now match **exactly** on
both hosts: bronze 322, cardlab 87,022, ops 3, silver 5, store 1, tables 8 = **87,362 files**.
`cardlab/dataset/splits_frozen.json` sha256 `aa93a1385fb923ff892cff6d7befbff3b6ce4a0a8c5a4d510e6b0ccf707dd3ac`
on **both** hosts — Phase 0 confirmed. The owner's repaired `bench_sample.parquet` (50,159 B) and his
`label.html` reached the pod untouched.

**Rebuild attempt 1 (runbook §3, `--corner-net off`, pod `tmux` session `rebuild`, log
`/workspace/logs/rebuild.log`)** finished in 9.5 min at `REBUILD_EXIT=0`, `ingest` 39.6 s, `process`
3 m 20 s, `recenter` 4 m 43 s — but its numbers are **invalid**:

```
fetched single photos: 85705
registered (register_quality >= 0.6): 0.0%
measurable centering: 0.0%
gradable: 0.0%
register_reason counts: unreadable: 85705
recenter: front measured 0.0% (0/0), ctr_reason not_registered: 291239
```

**Root cause (measured, not guessed):** every `local_path` in `fetch_log.parquet` — and therefore in
`corpus.parquet` — records the **Mac's absolute path**
(`/Users/tyler_rlwajnb/Desktop/Projects/ML_DataScraper/data/cardlab/photos/<sha>.jpg`, 87,445 rows, one
prefix). On the pod those paths do not exist, so `pipeline._read_image` (`Path.exists()` → False) returned
`None` for every photo and `process` flagged all 85,705 of them `unreadable`. The photos themselves are
fine: on the pod `cv2.imread` reads them (`(1600, 1600, 3)`) and PIL opens them; the files are mode 0644.
`CARDLAB_DATA_ROOT` was correct — it is the *recorded* path that is stale, and neither the runbook nor the
pipeline had a way to re-point it. The runbook assumed the copy would be usable as-is; it is not.

**Fix (in flight):** `sdd/relocate-paths` — a pure `ingest.relocate_local_paths(fetch_log, photos_dir)`
helper that re-points a missing recorded path at `photos_dir / <basename>` when that file exists, leaves
existing/nonexistent/null paths verbatim, is idempotent and non-mutating, and is called once in
`ingest.run` (prints `relocated local paths: N`). Then the pod rebuild is re-run: `ingest` → `process
--corner-net off` → `recenter` → `dataset`. No GPU job can start before that, because `gn-cache` needs
`tiles.parquet`, `corner-synth` needs `registered.parquet`, and `ssl-train` needs the rebuild — the pod's
8 A40s are therefore idle (≈$4.7/h) while this lands.

## Runbook §3 rebuild, final numbers (pod 1, `tmux` `rebuild3`, log `/workspace/logs/rebuild3.log`)

`process --corner-net off --no-segment`, 96 cores, **74 min**; `recenter` **59.6 min**; `dataset` 1 m 17 s.

| stage | result |
|---|---|
| ingest | 291,239 corpus rows; `ingest_ok` 88,749 (`not_fetched` 186,455) |
| relocated paths | **87,445** (`ingest.relocate_local_paths`, `26f8b4e`) — the Mac-absolute `local_path` blocker |
| fetched single photos | 85,705 |
| registered (`register_quality ≥ 0.6`) | **65.9 %** |
| measurable centering | **21.1 %** |
| gradable | **57.6 %** |
| holders | slab 69,591 · unknown 6,269 · sleeve 3,749 · toploader 3,533 · none 2,563 |
| non-adopted reasons | cut_off 9,040 · multi_card 2,595 · aspect 2,551 · holder_no_inner_quad 1,411 · not_convex 1,306 · angle 434 · area 164 · no_foreground 18 · error 8 |
| recenter (front) | **29.1 %** measured (17,032 / 58,524) |
| recenter (back) | **75.5 %** measured (1,246 / 1,651) |
| ctr_reason | not_registered 223,061 · low_alignment 28,523 · low_resolution 8,003 · implausible_edge 6,817 · implausible_shift 6,557 |
| dataset | manifest **562,311 rows / 62,479 photos**, labels **77,220 rows**, 27,714 groups |
| **by_card folds** | **19 / 19 / 19 / 18 / 18** — the frozen split (`splits_frozen.json` `aa93a138…`) |

Two environment facts the runbook did not anticipate, both recorded here rather than worked around silently:

1. **`sam2` is not installed on the pod**, so `process`'s segmentation fallback failed one photo at a time
   (`ModuleNotFoundError`) at ~130 photos/min — roughly 6 h of a pass that could never succeed. `process` was
   stopped and re-run with `--no-segment`: photos the fallback would have rescued are failed rows instead
   (their rules reason is kept). Re-running with segmentation needs `sam2` + its weights on the pod.
2. **OpenCV 5.1.0** here (the Mac has 4.x): 8 photos hit `remap`'s `(dst.cols < SHRT_MAX …)` assertion and were
   recorded as `register_reason == "error"` — counted, never dropped, no impact on the 57.6 % gradable share.

### Dataset gates that fired, and the two owner-approved opt-in exclusions

`cardlab dataset` aborted twice on its own integrity guards on the real corpus; neither had ever run on real
data before (the previous full run was the all-`unreadable` rebuild, so nothing was grouped).

- `find_cross_set_leaks`: 22 physical *groups* held both sv01 (test) and `train_only` photos. Owner approved
  (`.superpowers/sdd/OWNER-QUESTION.md`, option **B**) a `--drop-cross-set-duplicates` flag plus
  `CARDLAB_PHASH_MAX_HAMMING=2`. At hamming 2 the run reports
  **`dropped 42,804 train-only manifest rows sharing a group with a test photo`** (per manfést row; the
  manifest is multi-tile, ~2.1 rows per photo).
- `find_leaks`: 80 phash clusters straddled two frozen folds (964 sv01 photos, 32 labelled). Loosening or
  tightening the hamming constant makes it worse (0/1 → 80 keys, 6 → mega-groups), and the frozen by_card
  split cannot change, so `--drop-fold-leak-rows` drops the fold-carrying rows of a straddling cluster:
  **`dropped 8,487 rows whose near-duplicates sit in another fold`**. A shared `sha256` still raises.
- Both flags default to **off** (`cardlab dataset` without them still raises exactly as the plan requires);
  the wave run uses `CARDLAB_PHASH_MAX_HAMMING=2` **and** both flags, and the reviewer's F2 note is honoured:
  the counts above are the printed proof the flags were actually in force (at hamming 6 they would print
  nothing and drop nothing).
- Merges: `merge: let dataset drop the train-only side of a shared physical group` (`269bcf4`) and
  `merge: let dataset exclude rows whose near-duplicates straddle frozen folds` (`3f21ae9`), both reviewed
  (APPROVE WITH FINDINGS / MERGE, no blockers); Mac suite **623 passed**.

## §8.3 wave — static job table (job → pod/GPU), per STEERING 01:25

No racy queue file: 16 lanes are written as fixed files on the shared volume (`/workspace/wave/p1l0-7.txt`,
`/workspace/wave/p2l0-7.txt`, each line `<variant> <fold> <seed>`), each lane runs its list sequentially on one
GPU via `run_lane.sh` (`CUDA_VISIBLE_DEVICES=<n>`, `--shard`, `--amp`, its own run dir and log). Every lane's
**first** job is an A job, so all 15 A jobs start before any other variant.

| lane | pod/GPU | job 1 | job 2 | job 3 |
|---|---|---|---|---|
| p1l0 | pod1 gpu0 | A f0 s0 | B f0 s0 | E f0 s0 |
| p1l1 | pod1 gpu1 | A f1 s0 | B f1 s0 | E f1 s0 |
| p1l2 | pod1 gpu2 | A f2 s0 | B f2 s0 | E f2 s0 |
| p1l3 | pod1 gpu3 | A f3 s0 | B f3 s0 | E f3 s0 |
| p1l4 | pod1 gpu4 | A f4 s0 | B f4 s0 | E f4 s0 |
| p1l5 | pod1 gpu5 | A f0 s1 | C f0 s0 | F f0 s0 |
| p1l6 | pod1 gpu6 | A f1 s1 | C f1 s0 | F f1 s0 |
| p1l7 | pod1 gpu7 | A f2 s1 | C f2 s0 | F f2 s0 |
| p2l0 | pod2 gpu0 | A f3 s1 | C f3 s0 | F f3 s0 |
| p2l1 | pod2 gpu1 | A f4 s1 | C f4 s0 | F f4 s0 |
| p2l2 | pod2 gpu2 | A f0 s2 | D f0 s0 | — |
| p2l3 | pod2 gpu3 | A f1 s2 | D f1 s0 | — |
| p2l4 | pod2 gpu4 | A f2 s2 | D f2 s0 | — |
| p2l5 | pod2 gpu5 | A f3 s2 | D f3 s0 | — |
| p2l6 | pod2 gpu6 | A f4 s2 | D f4 s0 | — |
| p2l7 | pod2 gpu7 | — (left free for the refit / `--other-set-raw` extras) | | |

40 jobs: A 15, B 5, C 5, D 5, E 5, F 5. After the wave: `grader-net-merge` per variant, then
`grader-net-report`. Extras (refit, `--other-set-raw`, A with an SSL model, the frozen corner run) only if
they can finish before 20:00 ET, otherwise recorded as "not run (deadline)".

### Ruling record — the two opt-in exclusions and the numbers the 05:50 / 08:56 / 10:58 notes asked for

Owner rulings (STEERING 10:58): `--drop-fold-leak-rows` **approved**; the manifest built with it stands.

| what 05:50 asked for | value on the rebuilt rows (hamming 2) |
|---|---|
| physical groups | **107,730** computed, **28,043** present in the manifest |
| largest group | **26,676 photos** |
| **multi-card** groups | **119**, holding **65,412 photos** |
| sv01 evaluation rows inside multi-card groups | **8,658 rows / 962 photos**, of **116,613 rows / 12,957 sv01 photos** (7.4 % of rows) |
| train-only photos dropped (cross-set flag) | **42,804 manifest rows** printed by the run |
| fold-leak rows dropped | **8,487 manifest rows** printed by the run |
| **always-9 baseline on the new rows** | `{"n": 1982, "exact": 0.5288, "per_grade": {8: 300, 9: 1048, 10: 634}}` |

**Group-level metrics are not comparable to stage 2's 1,409 groups** — tonight's grouping runs at
`CARDLAB_PHASH_MAX_HAMMING=2` instead of the default 6, precisely because at 6 the groups chained into
325-card monsters. Any group-based number from before this rebuild is on a different partition and must not be
quoted against these.

Top 5 multi-card groups that survive at hamming 2 (still not one physical card — a known issue, **not** to be
redesigned tonight): `19017` (26,676 photos) · `20916` (10,791) · `66153` (2,817) · `69128` (1,953) ·
`32576` (1,665).

Fold-leak drop detail for the record (08:56 asked for it before the ruling): the leaked photos are **964, all
sv01 — 185 back-side, 779 front-side**; **113,823** manifest rows carry a fold and there are 77,220 label rows,
so the **32 label rows** on the dropped photos are **0.028 %** of the labels; **0 of the 45 touched cards** lose
all their photos.

### SAM 2.1 absence on the pod (STEERING 03:13) — recorded, not worked around

The pod rebuild ran **without the SAM 2.1 segmentation fallback** (`sam2` is not installed). Rather than let the
fallback fail one photo at a time (~6 h of `ModuleNotFoundError`), `process` was re-run with `--no-segment`, so a
photo the Mac's pipeline could have rescued through SAM is recorded under its **rules** reason (`cut_off`,
`aspect`, …) instead of being registered. `register_reason == "error"` is therefore only **8 photos** — the
OpenCV 5.1 `remap` `SHRT_MAX` assertion edge cases, not the SAM path. Registered share (quality ≥ 0.6) by holder,
on the rebuilt rows:

| holder | photos | registered | registered % |
|---|---|---|---|
| slab | 69,591 | 49,954 | **71.8 %** |
| none | 2,563 | 2,509 | **97.9 %** |
| sleeve | 3,749 | 2,164 | **57.7 %** |
| toploader | 3,533 | 1,887 | **53.4 %** |
| unknown | 6,269 | 0 | **0.0 %** |
| all | 85,705 | 56,514 | **65.9 %** |

**Every comparison tonight uses these rebuilt rows** — always-9, the retrained shipped grader (gnshipped) and
GraderNet. The old 54.3 % registered share and the old always-9 numbers are **not** tonight's baselines; the
`0.3745` balanced guardrail value itself stays the rule. CornerNet's report must label its baseline "rules without
SAM" and must not claim it rescues failures SAM would have rescued. Follow-up after the deadline (not tonight):
install `sam2` + `facebook/sam2.1-hiera-small` on the pod and re-run `process` for the next round.

### Third exclusion (unruled, reported): foldless labelled bags in the manifest

`train-grader-net` refused to start: `gn_train: labelled bags with no fold would escape every sv01 fold`
(`_reject_foldless_bags`, plan Task 1's guard). Cause: **22 groups are not `train_only` yet have no fold at
all** — the multi-card mega-groups at `CARDLAB_PHASH_MAX_HAMMING=2` (group `19017` alone is 128 photos over 13
cards), whose `_group_folds` cannot pick a fold. Those photos **cannot be scored or trained** as they stand:
they are in no split.

Fix applied to the derived `manifest.parquet` on the pod (backup kept at
`dataset/manifest.before_foldless_bag_drop.parquet`, original 562,311 rows): dropped exactly those 22 groups —
**2,790 manifest rows / 310 photos / 85 labelled photos** — leaving **559,521 rows / 62,169 photos** and **0**
stray groups. Verified by re-scanning for `not train_only` groups whose rows are all fold-null.

This is a **data** fix, not a ruled exclusion like the two flags, and it needs the owner's eye tomorrow: the
right long-term answer is a `--drop-foldless-labelled-bags` guard inside `dataset.run` (it should never emit a
bag that cannot be split), which is a small follow-up task after the deadline. Nothing else changed, no
trainable row was removed, and the exclusion is recorded here with counts.

An earlier attempt at this fix matched on `fold.isna().all() and labelled` and would have dropped **376,848
rows**; it was caught by an assertion, the manifest was restored from the backup taken moments earlier
(`562,311` rows verified), and the precise version above was then applied.

## DEADLINE PROJECTION (13:50 ET) — the trainer is **I/O-bound**, not GPU-bound

Measured on pod 1, `grader-net-A-2026-12-01-shard-f0-s0`, fp32 smoke (`--max-epochs 2`, log
`/workspace/logs/smoke_fp32.log`):

| measurement | value |
|---|---|
| CPU prep before the first GPU allocation (manifest → bags → cache index → DINOv3 load) | **≈19 min** |
| GPU 0 utilisation while "training" | **0 %** in 6/6 samples (one 100 % blip in 10) |
| GPU memory held | 21.4 GB (the model is resident; the GPU is waiting) |
| trainer process | ~1.3 cores, 30 GB RSS |
| **read throughput from the network volume** | **2,311 MB/min = 38 MB/s** |
| token cache on the volume | **47 GB / 32,585 npz** |
| full cache pass at that rate | **≈20 min** |
| fp32 smoke, 2 epochs | still running at 60 min → **≥20–30 min per epoch** |

So each epoch is ~47 GB of npz reads over a 38 MB/s network volume. bf16 (`a93199e`) mainly shortens GPU steps,
which are **not** the bottleneck — a bf16 smoke was started 13:49 on pod 1 GPU 1 (`/workspace/logs/smoke_bf16.log`,
separate root `/workspace/bf16` so the run dirs cannot collide) to measure it, but no large gain is expected.

Projection model: `job = 20 min prep + epochs × 21 min`; 16 lanes (8 per pod, `--amp`, `--shard`); a variant needs
all 5 folds before `grader-net-merge`; report ≈ 40 min after the last job. Assumes patience-5 early stopping is
**not** reachable at these caps (it would need ≥6 epochs), so the cap is the honest driver.

| row | jobs | epochs | job time | rounds | wave wall | finish (ET, from 14:15) |
|---|---|---|---|---|---|---|
| full design, default cap | 40 | 40 | 14.3 h | 2.5 | 36 h | **impossible tonight** |
| full design, `--max-epochs 20` | 40 | 20 | 7.2 h | 2.5 | 18 h | impossible |
| full design, `--max-epochs 8` | 40 | 8 | 3.0 h | 2.5 | 7.5 h | ~21:45 ✗ |
| full design, `--max-epochs 6` | 40 | 6 | 2.3 h | 2.5 | 5.8 h | ~20:00 (no margin) |
| full design, `--max-epochs 4` | 40 | 4 | 1.6 h | 2.5 | 4.0 h | **~18:15 ✓ 20:00** |
| **drop D+E, `--max-epochs 4`** | 30 | 4 | 1.6 h | 2 | 3.2 h | **~17:30 ✓** with margin |
| drop D+E + A×2 seeds, `--max-epochs 4` | 25 | 4 | 1.6 h | 2 | 3.2 h | ~17:30 ✓ |
| drop D+E + A×2, `--max-epochs 6` | 25 | 6 | 2.3 h | 2 | 4.6 h | ~18:45 ✓ |

**The big lever, if the owner wants more epochs:** move the token cache to the pod's **local disk**. The labelled
bags need ≈34 GB of the 47 GB (container has 46 GB free), so it fits and the copy itself costs ~15 min per pod at
the same 38 MB/s. After that, epochs become GPU-bound instead of 20 min of I/O, which is what makes the full design
possible at all. Not started — it is the owner's call (option **H** below).

**GPU-hours/$** for the rows above at ≈$9.50/h for both pods: 4.0 h → **$38**; 3.2 h → **$30**; 5.8 h → $55;
full design tonight is not reachable at any cap ≥8.

## Option H measured — the cache is now local, and it did **not** help: the bottleneck is CPU, not disk

Copied (not moved) the token cache to each pod's container disk: **32,316 npz / 47 GB** on pod 2 (all of it) and
**31,204 bag npz / 45 GB** on pod 1 (its `/` is 50 GB; 0.9 GB free afterwards, the unlabelled pool stayed on the
volume). Each pod gets its own root whose `gn_cache` points at the local copy and whose `models` live on the network
volume: `/workspace/p1root`, `/workspace/p2root` (`CARDLAB_DATA_ROOT`). The volume copy is untouched and remains the
source of truth. The unlabelled raw pool (8 bags per step) is only **1,112 npz ≈ 1.6 GB** — small enough that pod 2
holds it too; pod 1 pays one network read per pool bag, which is the `raw_view` metric only.

Four bf16 lanes started on pod 1 GPUs 0–3 from the local root (`measure_p1_g{0..3}.log`, `--max-epochs 2`):

| measurement, local cache | value |
|---|---|
| prep to first GPU allocation | **≈19 min — unchanged** (it is manifest/bag building on one core, not I/O) |
| read rate per lane | **1,912 MB/min** vs 2,311 MB/min from the volume → **no meaningful gain** |
| GPU utilisation during training | **0 %** in 8/8 samples on GPUs 0 and 1 |
| CPU per lane | **≈1.55 cores** (4 lanes = 7.7 of 96 cores) |
| 2-epoch job | **not finished after 37 min of training** (bf16, local cache) → **≥18 min/epoch** |

**Verdict on H: a null result.** The per-job cost is single-threaded token assembly inside the trainer; local disk
does not move it, so epochs — not I/O — drive the clock. The honest levers left are the epoch cap and the number of
jobs. No code change is attempted tonight: parallelising the token assembly is a real task for after the deadline.

### Fresh table (basis: 19 min prep + 22–30 min/epoch measured, 16 lanes, ~$9.50/h, report ≈45 min after the last job)

| row | jobs | epochs | job | rounds | finish (ET) | $ |
|---|---|---|---|---|---|---|
| **full design, 2 epochs** | 40 | 2 | 1.3 h | 2.5 | **~18:20 ✓** | ~31 |
| full design, 4 epochs | 40 | 4 | 2.1 h | 2.5 | ~20:15 ✗ | ~50 |
| **drop D+E, 4 epochs** | 30 | 4 | 2.1 h | 2 | **~19:15 ✓** | ~40 |
| drop D+E, 2 epochs | 30 | 2 | 1.3 h | 2 | ~17:40 ✓ | ~25 |
| A only (15 folds×seeds), 4 epochs | 15 | 4 | 2.1 h | 1 | ~17:10 ✓ | ~20 |
| full design, 8+ epochs | 40 | 8+ | 3.5 h+ | 2.5 | after 23:59 ✗ | — |

The A lanes already running on pod 1 (folds 0–3, seed 0) and the four about to start on pod 2 are the first jobs of
whichever row is picked, so the choice costs no restart except for the epoch cap.

**Honest caveat the owner must weigh:** at 2 epochs nothing is meaningfully early-stopped and the models are
undertrained; every `--amp`/variant comparison stays internally consistent (all rows see the same cap), but the
numbers are not comparable to the plan's 40-epoch design. The 4-epoch rows are the smallest cap that still shows a
training curve.

## THE WAVE — owner's pick at 14:52 ET: A×3 seeds, B, C, F; **D and E cut for time**; `--max-epochs 4`, bf16

Launched **19:52 UTC / 14:52 ET** on both pods, 16 lanes (8 per pod), one job per GPU, each in its own `tmux`
window, `--amp --shard`, every job into its own run dir, logs `/workspace/logs/wave-<host>-g<gpu>-<variant>-f<fold>-s<seed>.log`.

**Recorded for the record: D and E were cut for time, and 4 epochs is far below the plan's 40-epoch design.** Nothing
here is comparable to the design's numbers; `--amp`/variant comparisons are internally consistent because every job
sees the same cap.

Pod 1 uses the **network-volume cache** (`CARDLAB_DATA_ROOT=/workspace/data`) — its local copy was deleted after H
proved local disk buys nothing, freeing its disk back to 46 GB free. Pod 2 keeps its local copy
(`/workspace/p2root`, 47 GB, 3.6 GB free). Same cap and same bf16 path everywhere, so the pod difference cannot bias
a comparison: both report identical `history.json` shapes and the merge step only reads the shard npz.

Job table (16 lanes; every lane's **first** job is an A job so all 15 A jobs start before any other variant):

| lane | pod/gpu | job 1 | job 2 |
|---|---|---|---|
| p1l0-p1l4 | 1 / gpu0-4 | A f0..f4 **s0** | B f0..f4 s0 |
| p1l5-p1l7 | 1 / gpu5-7 | A f0..f2 **s1** | C f0..f2 s0 |
| p2l0-p2l1 | 2 / gpu0-1 | A f3, A f4 **s1** | C f3, C f4 s0 |
| p2l2-p2l6 | 2 / gpu2-6 | A f0..f4 **s2** | F f0..f4 s0 |
| p2l7 | 2 / gpu7 | **refit of A** (`--variant A --seeds 0`, unsharded = 5-fold CV + refit, cap 4) | — |

31 jobs. **The refit's ETA is the honest casualty:** unsharded A re-runs the whole 5-fold CV before refitting, so at
~2.1 h per fold-pass it cannot finish before 20:00. It starts at once anyway (lane p2l7 is idle otherwise) and, per
STEERING 04:55 item 4, **if it misses the deadline, service Task 5 uses A fold 0 seed 0** instead — the spec allows
that. Its result is still useful for a later A retrain.

Wave ETA: round 1 (all 15 A jobs + refit) ends ≈17:05; round 2 (B/C/F, 15 jobs) ends ≈19:15; then
`grader-net-merge` per variant and `grader-net-report --pictures 24` ≈45 min → **report ≈20:00**. The 14:52 pick was
the last row that lands on time; any job that overruns pushes the report past 20:00 and will be reported as such.

### Packed 2 jobs per GPU (STEERING 15:02) — the whole wave now runs in ONE round

Measured before packing: **503 GB RAM, 455–462 GB available**, 8 jobs per pod using **19.2 GB total (2.4 GB/job)**,
each job holding ~21 GB of GPU memory with bf16. So two jobs per A40 (≈42 GB of 46–49 GB) fits, with RAM to spare.

All 31 jobs now run concurrently: the 15 A lanes + the refit were already running; the 15 remaining variant jobs were
launched as **second jobs on the same GPUs** (pod 1 gpu0–7: B f0–f4, C f0–f2; pod 2 gpu0–6: C f3–f4, F f0–f4;
pod 2 gpu7 keeps only the refit). **The lane files were truncated to their first job** before this, so the running
lanes cannot re-run a packed job — every (variant, fold, seed) has exactly one run dir and one log.

Re-projection: all jobs start ≈15:20, 4 epochs at the measured ~22 min ≈ 1.5 h → **last job ≈17:20**, then
`grader-net-merge` (A, B, C, F) + `grader-net-report --pictures 24` ≈45 min → **report ≈18:05**, well inside 20:00.
Recorded cost at ~$9.50/h: ≈$27.

### always-9 baseline on the FINAL 559,521-row manifest (owner requirement)

`always9_baseline(manifest)` over test-set physical groups with a point label on the final rows (after the three
exclusions): **n = 1,975, exact 0.5291**, per grade 8: 300 · 9: 1,045 · 10: 630. (The earlier n = 1,982 / 0.5288 was
measured before the owner-approved foldless-group drop, which removed 85 labelled photos.) The
`0.3745` balanced guardrail value remains the rule; the **macros** for adoption are recomputed at report time on
these rows, and every comparison (always-9, `gnshipped`'s retrained shipped grader, GraderNet A–F) uses this same
manifest.
