# Steering notes for the cardlab build

Written by the owner's reviewing assistant while the owner is away. The controller reads this file
before dispatching each task and follows the newest notes. Notes here never override either plan's
Global Constraints or the rules for implementers and reviewers, and never ask anyone to read or print
`.env`.

---

## 2026-11-17 14:55 ET — work on code while the SAM pass runs (owner-approved)

The owner approved overlapping work to save about 3 hours: the Task 7 SAM pass (~5,500 photos at
~2.4 s, roughly 3.5–4 h) does not block writing and testing the code for Tasks 9–12.

1. **Start the SAM pass in the background** (`nohup … &`, as you already do for `process`), with its log
   under `.superpowers/sdd/2026-11-17-cardlab-stage-2/logs/task7/`. Poll it between dispatches, not in a
   long `sleep`.
2. **While it runs, dispatch the code halves of Tasks 9, 10, 11 and 12, in that order**, each with its
   own implementer and review as the Execution section says: Steps 1–4 (tests first, implement, suite
   green) and the commit. Use the strongest model for 10 and 11, as the tier table says.
3. **Nothing may write under `data/cardlab/` while the SAM pass runs**, except the SAM pass itself. So
   defer every live step until Task 7 has finished (SAM pass, `regcheck`, adoption, the
   `process`/`dataset`/`qc` re-run and the focus stop rule):
   - no `cardlab process`, `ingest`, `dataset`, `qc`, `embed`, `train-grader` or `score` on real data;
   - Task 9's real-model step waits too, **except one access check**: as soon as Task 9's code is
     committed, try loading the DINOv3 checkpoint (`facebook/dinov3-convnext-tiny-pretrain-lvd1689m`)
     on CPU once, without embedding anything. If Hugging Face refuses (gated model, no login), write
     the "accept the licence and log in" question at the top of the results file and tell the owner,
     but keep going with Tasks 10–12 code. The owner is accepting the licence and logging in now.
     Never read, print or handle any token yourself.
4. **Task 8 (centering) waits until Task 7 is finished**, because it audits and re-measures real data.
5. **Then the live runs, in order:** Task 8 (whole task), Task 9's embedding runs, Task 10's and 11's
   live steps (`train-grader`), Task 12's live checks, then Task 13.
6. Tests run while SAM uses the GPU, so they will be slower; that is expected. If the suite times out
   because of it, re-run it once SAM is idle between photos, or after it finishes; do not change any
   timeout or test.

---

## 2026-11-17 13:30 ET — STOP Task 7's live run: rules v2 rejects bare cards (fix round, then re-run)

I read `measured_rules_v2.parquet` (written 13:13 by Task 7 Step 6). Slabs improved a lot, but rules v2
**loses 2,152 photos that rules v1 registered**: 1,055 bare cards, 447 in sleeves, 268 in toploaders and
382 slabs. Of the 2,468 bare cards v1 registered, 1,055 now fail and the rest are labelled `slab`
(no photo has `holder == "none"` any more); 447 of 873 sleeves and 268 of 885 toploaders fail. Every
failure is `holder_no_inner_quad`; no `aspect`, `area` or `cut_off` reason appears at all, which means
the Task 4 outline path is never reached. Two causes:

1. **`grader_hint` is NaN, not `None`, for ungraded photos.** `pipeline.run` passes
   `corpus["grader"].tolist()`, which yields `nan` for missing graders, and `_register_rules_v2` tests
   `grader_hint is not None`. So every photo is treated as slab-like: it goes to `find_card_direct` and,
   when found, is labelled `holder="slab"` (4,527 ungraded photos now carry `slab`).
2. **When the direct search finds nothing on a card-shaped outline, the photo fails** (line ~1143,
   `return _failed("holder_no_inner_quad", ...)`) instead of falling back to the Task 4 outline path.
   This was in the rev 3 plan's pseudocode; the plan was wrong, not the builder.

**What to do:**

1. The owner is stopping the running Task 7 live dispatch. Do not adopt anything from it. Keep
   `measured_rules_v2.parquet` aside as `measured_rules_v2_buggy.parquet` for the record.
2. **Fix round for Task 7 (strongest model), with its own review:**
   - In `register.register_photo`, normalise the hint first: a `grader_hint` that is not a non-empty
     `str` (`None`, `float('nan')`, `""`) becomes `None`. Do the same for `holder_hint` values that are
     not strings (treat as `"unknown"`).
   - In `_register_rules_v2`, when `find_card_direct` returns nothing and `why != "multi_card"`: if
     `reason is None and shape != "card"`, keep the existing inner-search branch; **otherwise fall
     through to the Task 4 outline path below it** instead of failing. Only a photo that also fails that
     path is rejected, with that path's own reason.
   - New test file `tests/cardlab/test_register_rev3c.py` (do not edit other test files):
     - `test_nan_grader_hint_is_not_slab_like`: `scene = place(CARD, angle_deg=4.0)`;
       `r = register_photo(scene.image, REF, "unknown", V2, grader_hint=float("nan"))`;
       assert `r.register_reason is None and r.holder == "none" and r.register_method == "rules"` and
       `np.abs(r.quad - scene.quad).max() <= 3.0`.
     - `test_graded_photo_falls_back_to_the_outline_path`: monkeypatch
       `cardlab.register.find_card_direct` to return `(None, "no_card_quad")`; a bare `place(CARD,
       angle_deg=4.0)` scene with `grader_hint="PSA"` still registers (`register_reason is None`,
       corner error ≤ 3.0 px).
     - `test_sleeves_and_toploaders_with_nan_hint` for `holder in ("sleeve", "toploader")`:
       `place(CARD, angle_deg=4.0, holder=holder)` with `grader_hint=float("nan")` gives
       `r.holder == holder`.
3. **Then re-run Task 7 from Step 6,** in this order:
   a. `.venv/bin/cardlab process --rules v1 --no-segment` → save as `measured_rules_v1.parquet`
      (the 12:20 note's baseline refresh: the old file predates Task 5a's flags);
   b. `.venv/bin/cardlab process --rules v2 --no-segment` → `measured_rules_v2.parquet`, then
      `regcheck` v1 vs v2. **Before the SAM pass, check by holder that none / sleeve / toploader are
      back to at least 95 %** of their v1 counts; if not, stop and report;
   c. only then the SAM pass, `regcheck` v1 vs v2+SAM, adoption and the focus-photo stop rule, as
      Steps 6–8 say.
4. The 12:20 note's other-set pattern follow-up still applies; do it in the same fix round (it touches
   only `sources.py` and a new test file) so the re-run in step 3 carries the new flags.

For scale, rules v2 with this bug already gives: registration 50.4 % of single photos (v1 29.0 %), PSA
slab photos 66.6 %, and **2,003 sv01 PSA 8/9/10 listings with a usable photo (307 / 1,082 / 614; v1: 40
/ 168 / 81)**. The fix should add the 2,152 lost photos back on top.

---

## 2026-11-17 12:20 ET — Task 5a follow-up: more sets to flag (before Task 7)

Task 5b's benchmark sheet still shows non-sv01 slabs (SV energies, Sun & Moon, SV black star promos).
Some are stale flags (the benchmark reads `measured_rules_v1.parquet`, which predates Task 5a), but the
pattern also misses four kinds of title. Checked on the real titles: 101 more PSA 8/9/10 listings are
caught, every one a different set (SVP promos such as Miraidon #013, SVE basic energies, Sun & Moon
energies, XY cards). sv01 titles (`SVI EN`, `NNN/198`, "Promo Deck Exclusives 142/198") stay unflagged.

1. **After Task 6 and its review, before Task 7**, dispatch a small follow-up (lighter model is fine)
   with its own review: in `cardlab/sources.py`, change `_OTHER_SET_CODES` to
   `r"PAL|OBF|PAR|MEW|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|SVP|SVE|MEP"` and append these
   alternatives to `OTHER_SET`, verbatim:
   `r"|\bSVP\b|BLACK STAR PROMO|SUN\s*(?:&|AND)\s*MOON|\bXY\b"`.
2. Add these titles to the flagged cases in a **new** test file `tests/cardlab/test_sources_rev3b.py`
   (do not edit `test_sources_stage2.py`):
   - `"2023 POKEMON SVP EN-SV BLACK STAR PROMO #013 MIRAIDON PSA 10"`
   - `"Pokemon Miraidon SVP 013 Sv: Scarlet & Violet Promo Holo PSA 9 English"`
   - `"2025 POKEMON SVE EN-BASIC ENERGIES TINSEL HOLO #020 BASIC LIGHTNING ENERGY PSA 8"`
   - `"2017 POKEMON SUN & MOON SECRET #163 METAL ENERGY PSA 8"`
   - `"2014 Magnezone EX Pokemon XY Flashfire Card Holo #35 PSA 9 Mint"`

   and these to the not-flagged cases: `"Revavroom 142/198 Promo Deck Exclusives Pokemon PSA 9"`,
   `"Basic Fighting Energy 258/198 Scarlet & Violet Hyper Rare PSA 10"`.
3. Commit as `feat(cardlab): flag SV promos, SV energies, Sun & Moon and XY titles`, then
   `.venv/bin/cardlab ingest && .venv/bin/cardlab dataset`, and append the new flagged counts by grade
   under "Task 5a" in the results file.
4. **Task 7 must compare like with like.** Its Step 6 `regcheck` uses `measured_rules_v1.parquet` as the
   baseline, whose `match_confidence` predates Task 5a. Before Step 6, re-run
   `.venv/bin/cardlab process --rules v1 --no-segment` and save it as `measured_rules_v1.parquet` again,
   so baseline and candidate carry the same flags and the focus-photo shares are comparable. Record that
   you did this. (If `process` has no `--rules` flag yet when you get there, do it right after Task 7's
   code lands, before Step 6.)

Task 5b's result is good: 132 of 200 real failed slabs now register (66 %); I spot-checked 30 found and
20 missed thumbnails, and the found outlines sit on the card's edge.

---

## 2026-11-17 11:10 ET — stage 2 rev 3: Task 5 is replaced (owner-approved)

The owner reviewed real failed slab photos and a prototype fix, and approved rev 3 of the stage 2 design
and plan. Both files in the working tree are updated (plan "rev 3" at the top; design §8 has the evidence).

1. **Stop rev 2's Task 5.** The owner has interrupted its implementer, which ran two hours without writing
   a file. Run `git status`. If there are uncommitted Task 5 changes, keep them out of the way with
   `git stash push -m "task5-rev2-abandoned"`; do not delete them and do not build on them.
2. **Commit the rev 3 docs first:** `git add docs/superpowers/plans/2026-11-17-cardlab-stage-2.md
   docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md docs/superpowers/STEERING.md && git commit
   -m "docs(cardlab): stage 2 rev 3 (direct slab search, other-set flag, focus photos)"`. Record a ruling in
   the ledger pointing here.
3. **Run Task 5a, then Task 5b**, each with its own implementer and its own review, per the plan's
   Execution section (5a on a lighter model is fine; 5b on the strongest). Rev 2's Task 5 brief is void;
   write fresh briefs from the rev 3 task text.
4. **Tell each implementer:** write the test file first and run it to see it fail; commit as soon as the
   suite is green; if a synthetic test fails, measure and report each corner's error before changing any
   constant. Never loosen a test.
5. **Task 5b Step 5 (real-photo benchmark) is reported, not a stop.** Write the dict and the path to
   `slab_bench.html` in the results file, then carry on with Task 6. Task 6 gains one small test
   (`register_method == "direct"`), Task 7's stop rule is measured on focus photos, and Task 11 reports
   accuracy on slab and non-slab test photos separately; all three are in the rev 3 plan text.
6. Everything else in the 02:05 note's "stop and wait" list still applies.

---

## 2026-11-17 03:50 ET — after Task 17: the registration trigger, and two jobs for the morning

The full-set numbers are in: registration is 43.2 % (3,687 of 8,529 photos), so the spec §19 registration
trigger fires. As the plan says, **do not start stage 2.** Instead, after Task 17 and its review, do these
two jobs, then stop and wait for the owner. Neither changes registration code or any threshold.

1. **Fetch every PSA-graded listing** (the 03:25 note, item 1, which has not been applied yet). Only 648 of
   5,094 labels currently have photos. Change the per-card selection so listings with `grader == "PSA"` are
   always fetched and do not count against `--limit-per-card`, with a test in a new test file. Re-run
   `fetch --limit-per-card 25`, `ingest`, `process`, `dataset`, `qc`. Report labels attached to fetched
   photos, before and after, and disk free.
2. **A registration audit page for the owner.** For each of the four biggest `register_reason` buckets
   (`aspect`, `holder_no_inner_quad`, `area`, and the `unknown`-holder rows among the successes), write 20
   random thumbnails with the detected outer and inner quads drawn on them, plus the reason, `aspect_error`
   and quad-to-image area ratio, to `data/cardlab/dataset/registration_audit.html`. Add a table of each
   bucket's median `aspect_error` and area ratio. The owner will use it to decide how to fix registration.

Write the outcome of both at the top of the slice 1 results file under "For the owner", together with the
`.env` stray-space fix. Also still outstanding: delete the `/tmp` copy of `.env`.

---

## 2026-11-17 03:25 ET — what to fetch, and which numbers decide the triggers

1. **Graded listings first.** Labels are what the scorer is short of, and "lowest `item_id` first" keeps
   graded listings only by chance. Before Task 17, change the per-card selection in `cardlab fetch` so
   that every collected listing with a PSA grade (`grader == "PSA"`) is always fetched and does not count
   against `--limit-per-card`; then up to N other listings per card, lowest `item_id` first, as now. Keep
   the 5 GiB disk guard. Re-run `cardlab fetch --limit-per-card 25`, then `ingest`, `process`, `dataset`,
   `qc`. Add a test for the new selection rule in a new test file; do not edit existing tests.
2. **Judge the §19 registration trigger on the full fetched set**, not on the 2,674 soldcomps photos.
   Those cover only six cards, all gold hyper rares. In the slice 1 results file, report the registration
   share overall, by source (`soldcomps_*` vs `ebay_browse`) and by `holder`. If the overall share is still
   under 60 %, the trigger fires: stop as the plan says and do not start stage 2.
3. **Centering (M3) is measured only where a frame exists.** The six soldcomps cards have gold, framed-less
   borders, so 0.2 % there is expected and is not a bug. Report M3 on photos whose card has
   `border_kind == "plain"`, and give that count.
4. **Still outstanding from the 03:00 note:** delete the `/tmp` copy of `.env`, do not touch `.env` again,
   and record the stray-space fix under "For the owner" in the results file.

---

## 2026-11-17 03:00 ET — `.env` handling and the smoke-test fixtures

1. **`.env` was opened, edited and copied.** The controller removed a stray space from
   `EBAY_CLIENT_SECRET` and copied the original file to `/tmp`. The fix worked (the token endpoint
   returned 200), so keep it. But **delete the `/tmp` copy now**: it is a second copy of the owner's
   secrets outside the gitignored file. After that, do not open, inspect, copy or edit `.env` again for
   any reason. If eBay authentication fails again, stop that step, write it at the top of the slice 1
   results file, and carry on with work that does not need eBay.
2. **Record it for the owner.** Under a "For the owner" heading at the top of the slice 1 results file,
   say that the secret had a stray space, that it was fixed in place, and that the `/tmp` copy was
   deleted.
3. **Fixture changes in `tests/cardlab/test_collect.py`.** Changing the `GRADED` and `RAW` fixtures to
   the real `conditionDescriptors` shape is allowed (Task 14 Step 5). Every other line of that test file
   stays as the plan wrote it. List each changed line in the results file.

---

## 2026-11-17 02:05 ET — the owner is asleep until morning

1. **eBay keys.** They are in `BAC_ML_POKEMON_TEAM/.env`, which is gitignored and which `Settings`
   already reads (`REPO_ROOT / ".env"`). Confirm with `.venv/bin/cardlab env-check`; both lines must
   say `True`. Never print the values.
2. **After Task 16, run Task 14 Steps 5 and 6** (smoke test, then collection). Do not wait for the
   owner: write the four smoke-test answers to the slice 1 results file. If the real
   `conditionDescriptors` shape differs from the fixtures, update the fixtures to the real shape and fix
   `parse_descriptors`, as Step 5 already allows; that is not a loosened test. Then re-run the
   fetch-to-QC commands Step 6 lists.
3. **Task 13's human audit of the QC photo grid is deferred to the morning.** Write "QC grid audit:
   pending owner review" in the slice 1 results file and continue.
4. **Run Task 17.** Every revision trigger in spec §19 still stops the build.
5. **When Task 17 is committed, start `docs/superpowers/plans/2026-11-16-cardlab-stage-2.md`** at its
   Task 1, on a new branch `cardlab-stage-2` from `cardlab-slice-1`. Its Task 1 stop conditions apply.
6. **Stop and wait for the owner only for:** a revision trigger; a stop condition written in either
   plan; a failing slice 1 contract test; a task that fails again after being re-run on the strongest
   model; or a decision that changes what gets built. When you stop, put the question at the top of the
   relevant results file, then wait.
