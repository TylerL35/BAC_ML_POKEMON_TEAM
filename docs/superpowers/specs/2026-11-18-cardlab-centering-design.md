# cardlab — Centering by artwork alignment (design)

**Date:** 2026-11-18
**Status:** Approved by the owner 2026-11-18 (00:50 ET); §5.1 "The reference frame" and two §8
bullets added at planning time from a check of the 93 real references.
**Builds on:** stage 2 (`docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md`, rev 3) and its
results file (`docs/superpowers/plans/2026-11-17-cardlab-stage-2-results.md`, Tasks 8 and 13).
**Part of:** stage 3, piece 1 of 3. Piece 2 (the output package: result JSON + pictures + versioned
schema for the frontend team) and piece 3 (a hosted way in, on a server) come after and get their own
designs.

---

## 1. Intent

Stage 2 fixed card-finding but not grading: the saved grader is at chance on 8 / 9 / 10 (balanced
accuracy 0.34 on held-out cards). Centering is one of the main things PSA separates grades on, and it is
measurable on only **21.6 %** of registered plain-border photos, with backs not measured at all.

The owner wants centering for two reasons:

1. **As a grader input**, so the 8 / 9 / 10 grader has the signal it is missing.
2. **As a number shown to people.** A separate frontend team will show front and back centering (as
   ratios like 57/43, with an overlay picture) alongside the grade. So a shown number must be right or
   explicitly absent; a confident wrong number is worse than "couldn't measure".

## 2. Decided by the owner (2026-11-18)

- Centering comes first; the output package and the server come after.
- **Approach 2:** measure centering by aligning the card's artwork to its reference image, not by
  hunting for the thin printed border line. The current line search stays only as a fallback.
- Results will be shown by someone else's frontend, served from a server; every intermediate value and
  picture must be saved (the package itself is piece 2).

## 3. Goals, non-goals, anti-goals

**Goals**

- Front centering measurable on **at least 70 %** of registered front photos of the 93 cards
  (stage 2: 21.6 % of plain-border fronts).
- Back centering measured too (stage 2: never), on at least 70 % of registered back photos.
- Accurate enough to show: the checks in §6 pass.
- Every measurement carries a confidence and a method; every non-measurement carries a reason.
- The grader is re-trained with the new centering and the change in balanced accuracy is reported.

**Non-goals**

- The frontend, the result package and its schema (piece 2), the server (piece 3).
- More data collection (running separately), other sets, fine-tuning.
- Changing card-finding (registration).

**Anti-goals** (failures even if everything runs)

- A centering number on the wrong card, or on a misaligned card, presented as measured.
- Coverage bought by guessing: a low-confidence alignment reported as a measurement.
- A number that disagrees with PSA in a way our labels can show (§6.2), shipped anyway.

## 4. How centering works today (for the builder)

`measure.measure_photo` warps the registered card to its native size plus a 4 % margin, then, per side,
searches a band around where the reference image says the printed frame is (`pristine.frame_frac`),
takes the strongest colour step on up to 400 scanlines, rejects scanlines brighter than L 250 as glare,
and fits a curve with RANSAC. A side with under 40 % inliers makes the photo `frame_occluded`. Backs
return `is_back` and are skipped.

Two weaknesses found on real data:

- The step between SV's silver border and the artwork is low contrast, and the silver border itself is
  often brighter than L 250, so the "glare" rule can discard the border it is looking for.
- One thin line per side is fragile: one glare streak or a slab ridge spoils the side.

## 5. Design

### 5.1 Measure by aligning the artwork (front)

The reference image (`data/cardlab/pristine/sv01/<nnn>.webp`, one per card) and the photo's flattened
card are both put on the same canonical grid (`CANON_W × CANON_H`, card edges at the image edges).

1. **Align.** Find the shift (dx, dy), plus a small scale s (to absorb print-size and warp error), that
   best matches the photo's artwork to the reference's, using only the region well inside the border so
   the border and card edges do not drive the match. Use a coarse-to-fine image alignment (for example
   OpenCV's ECC with a translation-plus-scale model, initialised from phase correlation). The builder
   picks the exact method by the synthetic and real checks in §6.
2. **Read the borders.** Where the printed frame sits on the reference is known (see "The reference
   frame" below). The alignment carries the reference's frame onto the photo, so the photo's borders
   are read straight off it: a shift of dx moves the left border by +dx and the right by −dx, and the
   same for dy; the small scale is included. Convert to mm with the card's 63 × 88 mm size.
3. **Report** `centering_lr = L' / (L' + R')` and `centering_tb = T' / (T' + B')`, plus the PSA-style
   ratio (larger side first, e.g. "57/43") and the borders in mm.
4. **Confidence.** The alignment's match score (correlation after alignment) is the confidence. Below a
   threshold, the photo is not measured (`low_alignment`). The threshold is set from the real-data checks,
   not guessed.

**The reference frame (found while planning, 2026-11-18).** Walking each reference image for its own
frame, as stage 2 does, is not reliable: on the real 93 references it fails outright on 10 and lands on
the wrong feature on about 40 more (typically the copyright text at 1 mm on the bottom, or an inner art
frame at 3–4 mm). But searching every reference for its strongest border step between 1.5 and 3.5 mm
puts the left edge at 2.31 mm and the right at 2.37 mm on essentially all 93 cards, and the top and
bottom at a median of 2.31 mm. The references are official digital renders on one card template, so
they share one frame. So the frame comes from one set-wide nominal frame: per side, the median of
that strongest-step position over all 93 references, made symmetric (left = right, top = bottom)
because the renders are centred by construction. Both the raw medians and the symmetric values are
reported, and the PSA-label check (§6.2) tests the choice. This also explains part of stage 2's low
coverage: its search bands were centred on the wrong positions for many cards.

This uses tens of thousands of pixels of artwork instead of one thin line, so glare on one border, a slab
ridge or a soft edge does not break it.

### 5.2 Backs

Every card back is the same design, so one back reference serves all cards.

- **Building it:** no clean back asset exists in the repo. The builder makes one from real data: take
  the sharpest registered back photos (a few hundred), align them to each other, take the median, and
  set its border widths by the same strongest-step search used for the front frame (§5.1), over a
  range wide enough for the back's border. The median of many real backs
  is close to centred; the builder reports its measured L/R and T/B so any bias is visible. If a clean
  official back image can be sourced instead, that is acceptable and simpler.
- **Measuring:** exactly as §5.1, against the back reference.

### 5.3 Fallback and reasons

- If alignment fails or is low-confidence on a card with a plain frame, the existing line search runs,
  with the glare rule repaired: compare against the border's own colour instead of a fixed L 250, so a
  bright silver border is not thrown away. `centering_method` records `align` or `edge`.
- Every photo ends with exactly one of: a measurement, or a reason. Reasons, at least: `low_resolution`,
  `no_reference`, `low_alignment`, `not_registered`.
- Both front and back results are kept per photo; a listing's front and back centering are taken from its
  best-confidence front and back photos.

### 5.4 What gets saved (input to piece 2)

Per photo, in the measured table: front-or-back, `centering_lr`, `centering_tb`, borders in mm,
`centering_method`, `centering_confidence`, `centering_reason`, and the alignment (dx, dy, s) so an
overlay can be drawn later. A function draws the overlay (card outline, the four measured border lines,
the ratios) for one photo; piece 2 decides where the pictures go. The audit page in §6.4 uses it.

## 6. How it is checked

### 6.1 Synthetic precision

Synthetic cards with known borders (`synth.render_card(borders_mm=…)`, keeping L + R and T + B fixed so
the art shifts without resizing), placed and photographed with tilt and glare. The measured ratio must
be within **1 point** (0.01) of the truth, front and back.

### 6.2 The PSA-label check (the main real-data test)

PSA's published centering limits are roughly 55/45 (front) for a 10, 60/40 for a 9 and 65/35 for an 8.
So on our labelled slab photos:

- **PSA 10 fronts measuring worse than 60/40** on either axis should be rare. That is 5 points of slack
  over PSA's limit for measurement error and PSA leniency. Target: **at most 5 %** of measured PSA 10
  fronts. More than that means our measurement is wrong, not PSA.
- **Grades should separate:** the median off-centre amount should rise from PSA 10 to 9 to 8. If it does
  not, centering is not carrying the signal and the report says so.

### 6.3 Consistency

Listings with more than one front photo of the same card: their measured ratios should agree within
**2 points** in at least 80 % of cases.

### 6.4 Audit page

`dataset/centering_check.html` (the stage 2 edge-search audit keeps the name `centering_audit.html`): overlays for 50 random measured fronts, 50 measured backs, 30 of each
failure reason, and the 6.2 outliers (PSA 10s measuring worse than 60/40). The owner can look over the
outliers before the numbers are shown to anyone.

### 6.5 Effect on the grader

Re-run `process`, `dataset` and `train-grader` with the new centering (front and back as grader inputs)
and report balanced accuracy before and after, plus a centering-only 10-vs-not check. The keep rule and
the grader design do not change.

## 7. Constraints

- All stage 2 global constraints hold: writes only under `data/cardlab/`; no slice 1 test edits; new
  behaviour gets new test files; never touch `.env`; `torch`/`transformers` only inside the functions that
  need them (this design should need neither).
- Runs on the owner's Mac today. Alignment must be fast enough for scoring a listing live: a target of
  well under 1 s per photo on CPU, because it will later run on a server (piece 3).
- The old line search stays importable and tested; existing centering tests keep passing.

## 8. Whose call was what

**The owner's:** centering first; approach 2 (artwork alignment) with the line search as fallback; results
shown via someone else's frontend from a server; save every intermediate value and picture.

**The spec writer's (please check):**

- The coverage target (70 % of registered fronts and backs) and the precision target (1 point).
- The PSA-label check: at most 5 % of PSA 10 fronts worse than 60/40; grades separating by median.
- The consistency check (2 points, 80 %).
- Building the back reference from the median of real backs, unless a clean official back is sourced.
- Repairing the glare rule in the fallback by comparing to the border's own colour.
- Reporting PSA-style ratios ("57/43") alongside the raw fractions.

**Settled by the spec writer after reading it as the builder (please check):**

- **Which photos count.** Coverage, the PSA-label check and consistency use registered photos of listings
  not flagged `match_confidence == "mismatch"`, because an other-set card would be aligned to the wrong
  reference.
- **The reference frame is one set-wide nominal frame** (§5.1), not each reference's own frame walk,
  because the walk is wrong on about half of the real references. The builder reports, per reference,
  where its strongest border step falls; if the per-side medians land outside 1.8–3.0 mm, stop and
  report.
- **The fallback line search uses the nominal frame too**, so its search bands sit on the real border.
- **Holo and reverse-holo sparkle** differs between the photo and the reference. Alignment is judged on
  the real checks in §6, not assumed robust.

**Left to the builder:** the exact alignment method and its parameters; the confidence threshold (set from
§6 data); how many backs build the reference; code layout; how the overlay looks.
