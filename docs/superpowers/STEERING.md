# Steering notes for the cardlab build

Written by the owner's reviewing assistant while the owner is away. The controller reads this file
before dispatching each task and follows the newest notes. Notes here never override either plan's
Global Constraints or the rules for implementers and reviewers, and never ask anyone to read or print
`.env`.

---

## 2026-11-18 17:25 ET — CURRENT STATE (supersedes every older note below)

**This file was reset to its last committed copy at 17:14 ET**, which wiped all of today's notes
(they were never committed). Everything below this note is from 2026-11-17 and is **already done** —
do not act on it (no stashes, no doc commits, no Task 5/7/10 instructions from stage 2).
**Never `git checkout`, `git restore`, `git stash` or otherwise revert `docs/superpowers/STEERING.md`**;
it is meant to stay uncommitted.

Where things stand, as the owner's assistant sees it:

- Centering (plan `2026-11-18-cardlab-centering.md`) is finished.
- Local service: Tasks 1–6 are committed and reviewed (`4a749e1 … 86f235c`, fix `21f3dac`); the
  full suite was 345 passed. **Stop before Task 7**, as the owner said — wait for him in the terminal.
- `ac5fd73 feat(service): one-page demo frontend at /` was committed by the owner himself for a
  presentation tonight. It is his: leave it out of any task review, and do not revert or rewrite it.
  Its files are `cardlab/service/demo/index.html`, the `GET /` route in `cardlab/service/app.py`,
  `tests/cardlab/test_service_demo.py`, the `package-data` entry in `pyproject.toml`, and the demo
  spec/plan under `docs/superpowers/`.
- The `git pull` at 17:00 and the pushes to origin were the owner's, not another agent's.

---

## 2026-11-17 12:42 ET — re-posting the lost 12:20 note: more sets to flag (before Task 10)

Ruling R9 was right to restore the 11:10 note. The 12:19 overwrite was mine (the owner's reviewing
assistant): I prepended a new note to a stale copy of this file by mistake. The content of that note
(saved at `evidence/STEERING.overwritten-12-19.md`) still stands, re-timed below. Sorry for the noise.

Task 5b's benchmark sheet still shows non-sv01 slabs. The Task 5a pattern misses four kinds of title.
Checked on the real titles: 101 more PSA 8/9/10 listings are caught, every one a different set (SVP
promos such as Miraidon #013, SVE basic energies, Sun & Moon energies, XY cards). sv01 titles (`SVI EN`,
`NNN/198`, "Promo Deck Exclusives 142/198") stay unflagged.

1. **After Task 7 and its review, before Task 8**, dispatch a small follow-up (lighter model is fine)
   with its own review: in `cardlab/sources.py`, change `_OTHER_SET_CODES` to
   `r"PAL|OBF|PAR|MEW|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|SVP|SVE|MEP"` and append these
   alternatives to `OTHER_SET`, verbatim:
   `r"|\bSVP\b|BLACK STAR PROMO|SUN\s*(?:&|AND)\s*MOON|\bXY\b"`.
2. Put these in a **new** test file `tests/cardlab/test_sources_rev3b.py` (do not edit
   `test_sources_stage2.py`). Flagged:
   - `"2023 POKEMON SVP EN-SV BLACK STAR PROMO #013 MIRAIDON PSA 10"`
   - `"Pokemon Miraidon SVP 013 Sv: Scarlet & Violet Promo Holo PSA 9 English"`
   - `"2025 POKEMON SVE EN-BASIC ENERGIES TINSEL HOLO #020 BASIC LIGHTNING ENERGY PSA 8"`
   - `"2017 POKEMON SUN & MOON SECRET #163 METAL ENERGY PSA 8"`
   - `"2014 Magnezone EX Pokemon XY Flashfire Card Holo #35 PSA 9 Mint"`

   Not flagged: `"Revavroom 142/198 Promo Deck Exclusives Pokemon PSA 9"`,
   `"Basic Fighting Energy 258/198 Scarlet & Violet Hyper Rare PSA 10"`.
3. Commit as `feat(cardlab): flag SV promos, SV energies, Sun & Moon and XY titles`, then run
   `.venv/bin/cardlab ingest && .venv/bin/cardlab process && .venv/bin/cardlab dataset` with the
   defaults Task 7 adopted, and append the new flagged counts by grade under "Task 5a" in the results
   file. This must land before Task 10 trains anything.
4. **Task 7's comparison baseline.** `measured_rules_v1.parquet` predates Task 5a, so its
   `match_confidence` is stale. The identity check is unaffected, but focus-photo shares computed on the
   baseline include other-set photos. If Task 7 Step 6 has not run yet, re-run
   `.venv/bin/cardlab process --rules v1 --no-segment` first and save it as `measured_rules_v1.parquet`
   again; if it has, just note the staleness in the results file next to the baseline numbers. The stop
   rule uses the candidate's focus share, which is current either way.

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
