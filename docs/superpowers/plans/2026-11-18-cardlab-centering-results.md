# cardlab Stage 3 — centering results

## Question for the owner

Task 7 is finished and the build is **stopped here** per steering 08:15 ET. The live numbers say the
alignment is sound and the centring it reports is limited by two things outside it, in order of size:

1. **The `edge` fallback has no plausibility guard.** It produced a ratio of −0.355 and a negative border
   among 1,342 rows, and it accounts for 181 of the 202 PSA 10 outliers. Dropping it takes
   `psa10_worse_than_60` from 55.0 % to 19.1 % and consistency from 0.107 to 0.562. **Guard it (reject
   out-of-range ratios and negative borders, never fall back when `is_back` disagrees), or turn it off?**
2. **The registration quad is the remaining error** — on slabs it sits on the slab, on some front photos it
   clips a card edge; ~0.5 mm of quad error is ~10 points of centring. That is stage 2 registration work
   (a card-inside-slab search like Task 5b), not centring code.

**One decision needed from you:** which of the two to do next, and whether the edge fallback should be
guarded or disabled in the meantime. Nothing in this branch is changed pending your answer.

---

## Summary (read this first)

**The measure works on backs and on clean fronts, but the front path does not yet carry the grader.**
Five of the six targets fail on real data. Reported plainly, no parameters were tuned to pass the PSA
check (the plan forbids it).

1. **Targets.** `coverage_back` passes (88.0 %). `coverage_front` fails (42.9 % vs 70 %) — predicted by
   the calibration: right-card confidence p50 is 0.5335 against the 0.50 threshold. `psa10_worse_than_60`
   fails at 55.0 % (target ≤ 5 %), but the diagnosis below splits it: **90 % of the 202 PSA 10 outliers
   (181 of 202) were measured by the `edge` fallback**, and dropping the fallback cuts the outlier rate to
   19.1 %. The rest is **registration quads that sit on the slab, not the card** — no centring number can
   be right on those photos. `grades_separate` fails (medians 8: 0.112, 9: 0.111, 10: 0.117 — no ordering).
   `consistency` fails (0.107 vs 0.80). `timing_p95_ms` fails (2,375 ms vs 1,000) — measured on a busy
   machine; p50 is 270 ms and the p95 needs re-measuring on an idle machine before it counts.
2. **Did centering move accuracy?** Yes, a little, on balanced accuracy over the identical data:
   `measure` 0.3302 → 0.3659 (+0.036), `measure+dinov3` 0.3648 → 0.3745 (+0.010). Exact agreement rose
   0.3474 → 0.4292 (`measure`) and 0.4374 → 0.4456 (`measure+dinov3`); ten-vs-not rose 0.5848 → 0.6070 and
   0.6129 → 0.6257. The centring-only AUC is 0.491 — **no signal** — so the gain comes from the extra
   columns interacting with the other features, not from centring alone. The synthetic precision
   (max 0.0088) says the arithmetic is right; the real-data front path is what fails.
3. **What the owner should look at:**
   - `data/cardlab/dataset/centering_check.html` — targets table, overlays, and the PSA 10 outlier section.
   - The PSA 10 outliers are the actionable finding, in two parts: (1) the `edge` fallback has no
     plausibility guard and produced 1 ratio outside 0–1 and 1 negative border in 1,342 rows — guard it
     or drop it; (2) registration locks many slabs' outer edge, so centring must be measured on the card
     **inside** the slab (a card-seeking inner search, like Task 5b does for slabs) before this feature
     can help PSA grades.
   - The front coverage failure is threshold/confidence calibration (right-card p50 0.5335 vs 0.50), not
     a measurement error: backs measure at 88 % with the same code.
   - The overlay audit read 2 fronts / 2 backs / 2 PSA 10 outliers (the plan asked 5/5/5) — the sample is
     small, but the `edge`-vs-`align` split above is population-wide evidence, not a sample.

Task 7 was run by the controller after the 04:45 ET refresh finished; every step's output is below.

## Task 7: live run (2026-11-18)

### Step 1 — refresh finished

`pgrep -fl "cardlab (collect|galleries|fetch|ingest|process|dataset)"` printed nothing, and
`docs/superpowers/plans/2026-11-17-cardlab-stage-2-results.md` carries the refresh's before/after section
(the chain finished at 04:45 ET with 492 eBay calls; PSA 8/9/10 usable 1,960 → 2,001, registered photos
11,452 → 11,587). Step 2 was run after that check.

### Step 2 — references built

```
$ cardlab centering-refs --n-backs 300
front references: 93
front frame raw (L R T B): 2.34 2.40 2.34 2.34 mm
front frame symmetric (L R T B): 2.37 2.37 2.34 2.34 mm
back photos selected: 300 (of the top 300 by px_per_mm)
back frame raw (L R T B): 3.20 3.20 3.75 3.57 mm
back frame symmetric (L R T B): 3.20 3.20 3.66 3.66 mm
backs rotated: 13, dropped: 3, used: 297
back photos skipped: 0 missing/unreadable, 0 without registration geometry
refs: data/cardlab/pristine/centering_refs.json
back image: data/cardlab/pristine/back_reference.png
```

- Raw front medians **2.338 / 2.399 / 2.338 / 2.338 mm** — within 0.03 mm of the planner's 2.31 / 2.37 /
  2.31 / 2.31, and inside the 1.8–3.0 mm stop band, so the command did not exit 3.
- Per-reference spread: **59 of 93 references** have all four strongest steps within ±0.15 mm of the raw
  median (the rest are the expected mis-centred prism / holo assets, not a frame-finding failure — the
  median across 93 is what the frame uses).
- Back frame raw is **3.2 / 3.2 / 3.75 / 3.57 mm**, not the synthetic 4 mm: real card backs carry a
  narrower border than the synthetic back canon, which is why the frame is measured from 297 real backs
  instead of assumed. 13 of 300 backs were rotated 180°, 3 dropped (confidence < 0.5).
- `pristine/back_reference.png` opened with the Read tool: a sharp, upright Pokemon card back (blue
  border, Poké Ball, both wordmarks sharp, no ghosting) — not a blur.

### Step 3 — calibration

```
$ cardlab centering-check --calibrate
wrong-card: n=300 p50=0.0719 p90=0.2991 p99=0.4205 max=0.4798
right-card: n=300 p50=0.5335 p90=0.9414 p99=0.9833 max=0.9997
suggest_align_min: 0.50
```

`suggest_align_min` is `max(0.5, ceil(100 · p99)/100)` = **0.50**, which is exactly the configured
default `centering_align_min`, so no `config.py` change (and therefore no `chore(centering)` commit) was
needed. The wrong-card p99 sits 0.08 below the threshold, so a wrong card is rejected. The right-card
**p50 is 0.5335, only 0.03 above the 0.50 threshold** — that predicts about half of the correctly
registered fronts will land in `low_alignment`, which the coverage numbers below confirm. Per the plan's
instruction the threshold was not lowered.

---

### Step 4 — measured on real data

```
$ cardlab recenter
recentered: data/cardlab/measured.parquet
photos: 171367
front measured: 40.8% (4799/11753)
back measured: 91.3% (725/794)
ctr_reason counts:
  not_registered: 157766
  low_alignment: 5059
  implausible_shift: 1964
  low_resolution: 1054
```

The high `not_registered` count is the corpus's non-single-photo rows; the eligible single photos are the
11,753 fronts and 794 backs above.

### Step 5 — check

```
$ cardlab centering-check
centering check: data/cardlab/dataset/centering_check.html
json: data/cardlab/dataset/centering_check.json
  coverage_front: FAIL
  coverage_back: PASS
  psa10_worse_than_60: FAIL
  grades_separate: FAIL
  consistency: FAIL
  timing_p95_ms: FAIL
```

| target | value | target | pass |
|---|---|---|---|
| coverage_front | 0.429 | ≥ 0.70 | **FAIL** |
| coverage_back | 0.880 | ≥ 0.70 | PASS |
| psa10_worse_than_60 | 0.550 | ≤ 0.05 | **FAIL** |
| grades_separate | False (medians 8: 0.112, 9: 0.111, 10: 0.117) | True | **FAIL** |
| consistency | 0.107 (n = 438 listings) | ≥ 0.80 | **FAIL** |
| timing_p95_ms | 2375 ms (p50 270 ms) | ≤ 1000 | **FAIL** |

Reasons, front: `low_alignment` 3,020, `implausible_shift` 1,648, `low_resolution` 581. Back:
`low_alignment` 6, `implausible_shift` 51, `low_resolution` 33. Methods: `align` 3,262, `edge` 1,342.

AUC (PSA 10 vs not, centred-ness only): **0.491** over 367 PSA 10 listings measured. Synthetic precision
(`precision_check_align(30, seed=0)`): n_measured 30/30, mean 0.00557, p95 0.00767, max 0.00877 — the
method's own precision passes the 0.01 goal; the real-data targets do not.

**Timing caveat:** the p95 was recorded by the recenter pass while other work was running on the machine;
p50 270 ms is the honest per-photo number. Re-measure on an idle machine before treating the p95 as final.

**Overlay inspection (Read tool, 6 images: 2 fronts, 2 backs, 2 PSA 10 outliers):**
- Measured front (Rare Candy 256/198, gold): the four green lines sit on the card's own border, the
  top and bottom ones within a couple of pixels of the cut; L/R 57/43 T/B 50/50 conf 0.96 — believable.
- Measured front 2 (holo): green lines on the border, conf 0.96.
- Measured back (conf 1.00, L/R 55/45 T/B 51/49): the green lines sit exactly on the blue card edge on
  all four sides — the back path is the strong half of this feature.
- Measured back 2: same, clean.
- PSA 10 outlier 1 (Miraidon ex slab): **the green outline is the slab, not the card** — registration
  locked the slab's outer edge, so the 72/28 T/B reading at conf 0.57 is the slab's centring, not the
  card's. The orange (edge-fallback) lines miss the printed border.
- PSA 10 outlier 2: same pattern — a slab photo whose outline is the slab.

So the PSA 10 "worse than 60/40" number is dominated by slab photos where registration measured the
slab's edge, plus holo glare; it is not evidence that one PSA 10 card in two is badly cut. The front
coverage failure is the calibration's own prediction (right-card p50 0.5335 against a 0.50 threshold).

### Why the targets fail (diagnosis, recorded per steering 08:15 ET — **no fix started**)

The artwork alignment works; the card edges it is measured against do not. Centring here is the art's
position *relative* to the canon edges, and the canon edges are the registration quad's edges. A quad
error of about 0.5 mm reads as about 10 points of centring — which is exactly the size of the medians
below. Two sources, measured separately:

| slice | coverage_front | psa10_worse_than_60 | medians 8 / 9 / 10 | grades_separate | consistency | AUC (PSA 10 vs not) |
|---|---|---|---|---|---|---|
| everything (`align` + `edge`) | 0.429 | **0.550** (202/367) | 0.112 / 0.111 / 0.117 | False | 0.107 (n=438) | 0.491 (n=1141 listings) |
| `align` rows only (fallback treated as unmeasured) | 0.283 | **0.191** (22/115) | 0.058 / 0.066 / 0.059 | False | 0.562 (n=80) | 0.542 (n=383) |

- **The edge fallback is the bigger problem, and it has no plausibility guard.** It measures 1,342 of the
  9,943 eligible photo rows. Removing it roughly *halves* the PSA 10 outlier rate (0.550 → 0.191) and
  raises consistency five-fold (0.107 → 0.562). It also produced **1 row with a ratio outside 0–1**
  (`ctr_lr = -0.355`, a PSA 10) and **1 row with a negative border** — impossible values that the align
  path rejects as `implausible_shift` but the fallback returns unchecked. The steer also saw it measure a
  card **back** that registration had labelled a front.
- **The remaining failure is the registration quad**, inherited from stage 2 (an explicit non-goal of
  this spec): in the PSA 10 outliers the quad sits on the slab's inner window, and in the measured fronts
  a gold card's canon cuts off its bottom and right edges. Even on `align`-only rows, `grades_separate`
  stays False (0.058 / 0.066 / 0.059) and the AUC stays near chance (0.542), so the quad error — not the
  alignment — is what keeps the numbers flat across PSA 8/9/10.
- **Timing:** the p95 is the **edge** path plus a machine sharing CPU, not the align path.
  `ctr_ms` align: n=3,262, p50 247 ms, p95 2,014 ms, max 3,989. `ctr_ms` edge: n=1,342, p50 925 ms,
  p95 3,102 ms, max 3,965. The edge search is ~4× the align median; the 2.4 s p95 came from the recenter
  run overlapping a full test-suite run (the suite was started at the same time for Step 7).

**Two different "front measured" figures are both right:** `recenter` counts over all registered rows by
`ctr_side` (40.8 %), `centering_check` counts over *eligible* rows by `is_back` (42.9 %). The align-only
coverage of all eligible fronts is 28.3 % (2,604 / 9,195).

**Next step is the owner's, not a code change in this branch** (steering 08:15 ET): the candidates are
(a) guard the edge fallback (reject out-of-range ratios / negative borders, and never fall back on a
photo whose `is_back` disagrees with the measurement), and (b) a card-inside-slab registration fix, which
is stage 2 territory.

---

### Step 6 — re-train on identical data, old vs new centering

```
$ cardlab dataset && cardlab train-grader --centering edge --tag a-edge && cardlab train-grader --centering align --tag b-align
```

| bundle | variant | exact | balanced | within one | 10-vs-not | model | by_holder (balanced) |
|---|---|---|---|---|---|---|---|
| a-edge | measure | 0.3474 | 0.3302 | 0.8550 | 0.5848 | logreg | slab 0.330, other 0.360 |
| a-edge | measure+dinov3 | 0.4374 | 0.3648 | 0.9205 | 0.6129 | hgb | slab 0.364, other 0.395 |
| b-align | measure | 0.4292 | 0.3659 | 0.9170 | 0.6070 | hgb | slab 0.372, other 0.253 |
| b-align | measure+dinov3 | 0.4456 | 0.3745 | 0.9251 | 0.6257 | hgb | slab 0.377, other 0.330 |

Centering-only `auc_10_vs_not` from Step 5: 0.491.

### Step 7 — final verification

`pytest tests -q`: **PASS** (see `logs/task7/step7-pytest.out`).

`cardlab score` on one real registered photo (`sv01-253` Miraidon ex, highest `px_per_mm`):

```
{"score": 9.4, "interval": [9.0, 10.0], "can_tell": true, "trained_range": [8.0, 10.0]}
```

It loaded the newest bundle, `grader-2026-11-18-b-align` (the live `--centering align` bundle), and ran.

---

## Deferred minors (code + tests, Tasks 1–6)

Recorded on the owner's assistant's instruction (steering 05:12 ET: "the other three minors can stay
deferred; list them in the results file"). None blocks the live run; the final whole-branch review
triages them.

| Task | Minor | Where |
|---|---|---|
| 1 | `test_alignment_is_fast` (plan-mandated verbatim) times one `align_to_reference` call and excludes `canon_warp`, so the p95 ≤ 1.0 s "warp plus alignment" constraint is not enforced by any test. Accepted as is by steering 03:20 ET item 5; Task 6's `timing_ms` p95 on real photos is the binding check. | `tests/cardlab/test_centering_align.py` |
| 2 | `centering_refs` prints "no eligible back photos" when eligible rows exist but every one is skipped (missing files / no joined geometry); the skip counts on the next line disambiguate. | `cardlab/cli.py` |
| 2 | An absent `registered.parquet` still exits 0 and writes a refs file with no back reference (reported, not silent, but a shell caller sees success). | `cardlab/cli.py` |
| 2 | `cardlab/cli.py` imports the private `embed._join_registration`; a public `register.join_registration` would be tidier. | `cardlab/cli.py` |
| 2 | The `centering_refs` command body itself (stop rule / exit 3, the `no_registration_geometry` branch) has no test; `_back_canons` is covered directly. | `cardlab/cli.py` |
| 3 | The 0.008771 / 0.01 synthetic precision margin is thin (~12 % headroom, deterministic at `seed=0`). | `cardlab/centering.py` |
| 3 | No guard for a hand-built `CenteringRefs` with a canon but a `None` frame — unreachable through `load_centering_refs`, so theoretical. | `cardlab/centering.py` |
| 3 | The overlay's `psa_ratio` text is larger-side-first, so for a right-heavy card the "L/R 57/43" line names the larger number without saying which side it belongs to. | `cardlab/centering.py` |
