# cardlab Centering by Artwork Alignment — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure front and back centering on most registered photos by aligning each card's artwork to a reference, save every intermediate value per photo, prove it against synthetic truth and PSA labels, and re-train the grader with it.

**Architecture:** A new `cardlab/centering.py` warps the registered card to the 1024 × 1430 canon, aligns the inner artwork to the card's reference (fronts) or one back reference (backs) with phase correlation then ECC (affine), and reads the four borders off the alignment using one set-wide nominal frame. Results go into new `ctr_*` columns next to the stage 2 `centering_*` columns (which stay exactly as they are, because slice 1 tests pin them). A `recenter` command fills `ctr_*` from stored registrations without re-registering; a `centering-check` command writes the validation report; the grader gets a `--centering edge|align` switch so the before/after comparison runs on the same data.

**Tech Stack:** Python 3.12, OpenCV (`cv2.phaseCorrelate`, `cv2.findTransformECC`), numpy, pandas, scikit-learn (`roc_auc_score`), typer, pytest. No torch.

**Spec:** `docs/superpowers/specs/2026-11-18-cardlab-centering-design.md` (approved 2026-11-18). Read it first, especially §5.1 "The reference frame".

**Plan correction (02:35 ET, from Task 1):** the synthetic reference built by `from_image(to_asset(render_card()))` has its frame at about 2.89 mm, not 3 mm (the asset resize and the 1 px trim move it). The tests now pass that real frame. `centering.py` must not measure or correct each reference's frame itself: the frame is always the one passed in (in production, the set-wide nominal frame from Task 2), because per-reference frame finding is what fails on real references.

## Global Constraints

- All stage 2 global constraints hold: write only under `data/cardlab/` (always through `settings.guard_write`); never `git add -A` (add the files you changed by name); do not edit slice 1 test files (`tests/cardlab/test_measure.py`, `test_scorer.py`, `test_pristine.py`, `tests/cardlab/synth.py`, and the other slice 1 tests); new behaviour gets new test files; never loosen or skip a test; never read, print, copy or edit `.env`.
- `measure.measure_photo` and the stage 2 `centering_*` columns keep their current behaviour bit for bit. New centering lives only in the `ctr_*` columns.
- `scorer.FEATURE_COLUMNS` is unchanged (slice 1 pins its length at 116). New grader inputs go in `grader.CENTERING_EXTRA`.
- No `torch` or `transformers` import anywhere in this plan's code.
- Speed: centering one photo (canon warp plus alignment) has p95 ≤ 1.0 s on the owner's Mac CPU, because it will run live on a server later.
- **No live step may run while the data refresh is running.** Another agent is refreshing eBay data (collect → fetch → ingest → process → dataset) after the 03:00 ET quota reset. Tasks 1–6 are code and tests only and may run now. Task 7 starts only after the refresh has finished (Task 7 Step 1 says how to tell).
- Real data lives under the configured `data_root` (`Settings().cardlab_dir`, today `ML_DataScraper/data/cardlab/`), not inside the repo.
- If a target in Task 7 is missed, report it. Do not tune parameters against the PSA-label check (§6.2 of the spec); it is the held-out test.

## Review Focus

1. **Sparkle or plastic reflections over the artwork** (holo cards, sleeves, slabs). Expected: either a measurement within 0.01 of the truth, or `low_alignment`. Never a number off by more than 0.02. Test in Task 3.
2. **Photos of unknown side (`is_back` is None).** A back photo with unknown side must never get a front number from the fallback line search. Expected: `low_alignment` (the fallback runs only when `is_back is False`). Test in Task 3.
3. **Part of the artwork covered** (a finger or a price sticker over about 15 % of the art window). Expected: still within 0.01. Test in Task 1.
4. **Large real miscuts** (an art shift of 2.6 mm on a 3 mm border, about 93/7). Expected: measured within 0.01, not rejected as implausible. Test in Task 1.
5. **A registered quad that is slightly too large on all sides** (a slab well read about 0.1 mm outside the card on every side). Expected: ratio error ≤ 0.01. Test in Task 3.

---

## File Structure

| File | New/changed | Responsibility |
|---|---|---|
| `cardlab/synth.py` | changed | add `render_miscut` (art shifted against the cut, true borders recorded) |
| `cardlab/centering.py` | new | canon warp, alignment, borders, `measure_centering`, overlay, synthetic precision check |
| `cardlab/centering_refs.py` | new | strongest-step search, set-wide nominal frame, back reference, save/load |
| `cardlab/centering_listing.py` | new | pick a listing's front/back centering from photo rows (pandas only) |
| `cardlab/centering_check.py` | new | summary numbers, wrong-card calibration, HTML + JSON report |
| `cardlab/recenter.py` | new | fill `ctr_*` in `measured.parquet` from stored registrations |
| `cardlab/measure.py` | changed (additive) | `centering_edge_detail`: the line search with nominal frame and repaired glare rule |
| `cardlab/config.py` | changed | centering settings and paths |
| `cardlab/pipeline.py` | changed | compute `ctr_*` per photo in `process` |
| `cardlab/scorer.py` | changed | `listing_features(tiles, centering="edge")` |
| `cardlab/grader.py` | changed | `CENTERING_EXTRA`, centering mode in features, training, bundle |
| `cardlab/score_listing.py` | changed | pass `ctr_*` through; use the bundle's centering mode |
| `cardlab/cli.py` | changed | `centering-refs`, `recenter`, `centering-check`, `train-grader --centering --tag` |
| `tests/cardlab/centering_fakes.py` | new | shared synthetic references and a tiny on-disk measured table |
| `tests/cardlab/test_centering_*.py` | new | one file per task |

---

### Task 1: Alignment core

**Files:**
- Modify: `cardlab/synth.py` (add `render_miscut`)
- Create: `cardlab/centering.py`
- Test: `tests/cardlab/test_centering_align.py`

**Interfaces:**
- Produces:
  - `synth.render_miscut(art_shift_mm: tuple[float, float], back: bool = False, art_seed: int = 0, height_px: int = 1232) -> np.ndarray`. This renders the centred card (front borders 3 mm, back 4 mm), pads it with its border colour, and crops it so the art moves right by `dx` and down by `dy`. The integer pixel offset is used, and the true borders `(b + dx', b − dx', b + dy', b − dy')` are recorded with `_register_borders`, so `place(card).borders_mm` reports them.
  - `centering.canon_warp(img: np.ndarray, quad: np.ndarray) -> np.ndarray`. Returns the card warped to `(CANON_H, CANON_W, 3)` with its edges at the image edges (`geometry.warp_matrix(quad, (CANON_W, CANON_H), margin_px=0)`).
  - `@dataclass Alignment: affine: np.ndarray` (2 × 3 float64, reference-canon px → photo-canon px, full resolution), `confidence: float` (ECC correlation, 0.0 if ECC fails), `scale: float` (`sqrt(|det(affine[:, :2])|)`).
  - `centering.align_to_reference(photo_canon: np.ndarray, ref_canon: np.ndarray, frame_mm: tuple[float, float, float, float]) -> Alignment`. Here `frame_mm` is the reference's nominal (L, R, T, B) borders in mm.
  - `centering.borders_from_alignment(alignment: Alignment, frame_mm: tuple[float, float, float, float]) -> tuple[float, float, float, float]`. Returns the photo's (L, R, T, B) borders in mm.
  - `centering.psa_ratio(frac: float) -> str`. Larger side first, whole percent, for example `"57/43"`.

- [ ] **Step 1: Write the failing tests** in `tests/cardlab/test_centering_align.py`

```python
import time
import numpy as np, pytest
from cardlab.centering import align_to_reference, borders_from_alignment, canon_warp, psa_ratio
from cardlab.pristine import from_image
from cardlab.synth import add_glare, place, render_card, render_miscut, to_asset

def _frame_mm(ref):  # the frame where it really sits on the canon (to_asset + 1 px trim move it to ~2.89 mm)
    f = ref.frame_frac; return (f[0] * 63, f[1] * 63, f[2] * 88, f[3] * 88)
_F, _B = from_image(to_asset(render_card())), from_image(to_asset(render_card(back=True)))
FRONT, F_FRAME = _F.canon_bgr, _frame_mm(_F)          # centred reference
BACK, B_FRAME = _B.canon_bgr, _frame_mm(_B)           # centred back

def _lr_tb(b): return b[0] / (b[0] + b[1]), b[2] / (b[2] + b[3])

def _run(card, ref=FRONT, frame=F_FRAME, image_fn=None, **place_kw):
    scene = place(card, **place_kw)
    img = image_fn(scene) if image_fn else scene.image
    a = align_to_reference(canon_warp(img, scene.quad), ref, frame)
    return a, borders_from_alignment(a, frame), scene.borders_mm

def test_render_miscut_records_true_borders():
    b = place(render_miscut((1.0, -0.5))).borders_mm
    assert np.allclose(b, (4.0, 2.0, 2.5, 3.5), atol=0.08)

@pytest.mark.parametrize("shift", [(0.0, 0.0), (1.2, -0.8), (-1.5, 1.5), (2.6, 0.0)])
def test_align_recovers_art_shift(shift):
    a, got, truth = _run(render_miscut(shift), angle_deg=7.0, tilt=0.02)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01
    assert a.confidence >= 0.9 and abs(a.scale - 1.0) <= 0.01

def test_glare_patch_does_not_move_the_result():
    def glare(scene):
        x0, y0 = scene.quad[0].astype(int)
        return add_glare(scene.image, (x0 - 10, y0 + 200, x0 + 60, y0 + 560))
    _, got, truth = _run(render_miscut((0.9, 0.4)), image_fn=glare, angle_deg=5.0)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_covered_art_still_measures():  # Review Focus 3: finger / sticker over ~15 % of the art
    def cover(scene):
        img = scene.image.copy(); x, y = scene.quad[0].astype(int)
        img[y + 500:y + 760, x + 150:x + 560] = (20, 20, 20); return img
    _, got, truth = _run(render_miscut((-0.7, 0.6)), image_fn=cover)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_back_shift():
    _, got, truth = _run(render_miscut((0.8, -0.6), back=True), ref=BACK, frame=B_FRAME, angle_deg=-7.0)
    assert max(abs(g - t) for g, t in zip(_lr_tb(got), _lr_tb(truth))) <= 0.01

def test_structurally_different_card_has_low_confidence():
    a, _, _ = _run(render_card(back=True), angle_deg=3.0)   # a back photo against a front reference
    assert a.confidence < 0.5

def test_psa_ratio():
    assert [psa_ratio(x) for x in (0.5, 0.57, 0.43, 0.554, 0.996)] == ["50/50", "57/43", "57/43", "55/45", "100/0"]

def test_alignment_is_fast():
    scene = place(render_miscut((0.5, 0.5)))
    t = time.perf_counter(); align_to_reference(canon_warp(scene.image, scene.quad), FRONT, F_FRAME)
    assert time.perf_counter() - t < 1.0
```

- [ ] **Step 2: Run them and check they fail**

Run: `pytest tests/cardlab/test_centering_align.py -v`
Expected: FAIL. The import error is `render_miscut` / `cardlab.centering`.

- [ ] **Step 3: Implement `render_miscut` in `cardlab/synth.py` and the Task 1 interfaces in `cardlab/centering.py`**

The alignment algorithm, which the planner prototyped on these synthetic cases at about 0.08 s per photo with max error 0.007:

```
work at half resolution: both canons → grey float32, resize to (CANON_W//2, CANON_H//2) INTER_AREA,
    GaussianBlur sigma 1.0
glare: photo LAB L > 245 at half res, dilated 7×7 → mask; set masked photo pixels to the median of
    the unmasked ones
art window on the reference (half res): inside the nominal frame plus 2 % of each dimension:
    x0 = (L/63 + 0.02)·w, x1 = (1 − R/63 − 0.02)·w, y0 = (T/88 + 0.02)·h, y1 = (1 − B/88 − 0.02)·h
coarse: cv2.phaseCorrelate(ref window, photo at the same window, Hanning window) → (sx, sy)
fine: cv2.findTransformECC(template=ref window, input=whole photo, warp=[[1,0,x0+sx],[0,1,y0+sy]],
    MOTION_AFFINE, criteria (EPS|COUNT, 100, 1e-5), inputMask=~glare (uint8 255), gaussFiltSize=5);
    cv2.error → Alignment(identity, 0.0, 1.0)
full-res affine: a reference point p maps to 2·A·(p/2 − (x0, y0))   (fold this into one 2×3 matrix)
borders_from_alignment: map the four frame-edge midpoints of the reference,
    (L·W/63, H/2), (W − R·W/63, H/2), (W/2, T·H/88), (W/2, H − B·H/88), through the affine;
    L' = x_left·63/W, R' = (W − x_right)·63/W, T' = y_top·88/H, B' = (H − y_bottom)·88/H
```

- [ ] **Step 4: Run them and check they pass**

Run: `pytest tests/cardlab/test_centering_align.py -v`, then the whole suite with `pytest tests -q`.
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add cardlab/synth.py cardlab/centering.py tests/cardlab/test_centering_align.py
git commit -m "feat(centering): artwork alignment core and miscut synth"
```

---

### Task 2: Centering references (nominal frame and back reference)

**Files:**
- Create: `cardlab/centering_refs.py`
- Modify: `cardlab/config.py` (two path properties)
- Modify: `cardlab/cli.py` (`centering-refs` command)
- Test: `tests/cardlab/test_centering_refs.py`

**Interfaces:**
- Consumes: `canon_warp`, `align_to_reference` (Task 1).
- Produces:
  - `Settings.centering_refs_path -> Path`: `pristine_dir / "centering_refs.json"`.
  - `Settings.back_reference_path -> Path`: `pristine_dir / "back_reference.png"`.
  - `strongest_step_mm(canon: np.ndarray, side: str, search_mm: tuple[float, float]) -> tuple[float, float]`. Returns `(position_mm, strength)`. The profile is the mean LAB over the middle 60 % of the side, by distance from the edge. The step is the largest ΔE between consecutive samples inside `search_mm`, and the position is its midpoint.
  - `nominal_frame(canons: list[np.ndarray], search_mm=(1.5, 3.5)) -> tuple[tuple4, tuple4, list[tuple4]]`. Returns `(raw_medians, symmetric, per_reference)`. `symmetric` is L = R = mean(raw L, raw R) and T = B = mean(raw T, raw B).
  - `build_back_reference(back_canons: list[np.ndarray], search_mm=(2.0, 7.0)) -> tuple[np.ndarray, tuple4, tuple4]`. Returns `(back_canon, back_frame_symmetric_mm, back_frame_raw_mm)`.
  - `@dataclass CenteringRefs: front_frame_mm: tuple4; front_frame_raw_mm: tuple4; back_canon: np.ndarray | None; back_frame_mm: tuple4 | None; back_frame_raw_mm: tuple4 | None; report: dict`.
  - `save_centering_refs(refs: CenteringRefs, settings: Settings) -> None` and `load_centering_refs(settings: Settings) -> CenteringRefs | None` (None when the json is absent).
  - CLI `cardlab centering-refs --n-backs 300`.

`build_back_reference` algorithm (the spec leaves this to the planner):

```
1. Orient: align every canon, as-is and rotated 180°, to canons[0] (the caller passes the
   highest-resolution back first) using the frame from strongest_step_mm on canons[0]; rotate the
   ones where 180° scored higher.
2. edge_median = pixel-wise median of the oriented canons (card edges already line up).
3. raw frame = per-side strongest_step_mm on edge_median over search_mm; symmetric as in nominal_frame.
4. Align each oriented canon to edge_median with the symmetric frame; drop it if confidence < 0.5;
   warp the rest onto the reference grid with the inverse affine (cv2.warpAffine, WARP_INVERSE_MAP).
5. back_canon = pixel-wise median of the warped canons (sharp art at the population's median
   position, which is where step 3's frame sits). Report how many were rotated and dropped.
```

- [ ] **Step 1: Write the failing tests** in `tests/cardlab/test_centering_refs.py`

```python
import cv2, numpy as np
from cardlab.centering import align_to_reference, borders_from_alignment, canon_warp
from cardlab.centering_refs import (CenteringRefs, build_back_reference, load_centering_refs,
                                    nominal_frame, save_centering_refs, strongest_step_mm)
from cardlab.config import Settings
from cardlab.pristine import CANON_H, CANON_W
from cardlab.synth import place, render_card, render_miscut

def _canon(card): return cv2.resize(card, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)

def test_strongest_step_finds_synthetic_border():
    c = _canon(render_card())
    for side in "lrtb":
        assert abs(strongest_step_mm(c, side, (1.5, 3.5))[0] - 3.0) <= 0.1

def test_nominal_frame_is_median_and_symmetric():
    canons = [_canon(render_card(art_seed=i)) for i in range(3)] + [_canon(render_card(borders_mm=(2.6, 3.4, 3, 3)))]
    raw, sym, per = nominal_frame(canons)
    assert len(per) == 4 and all(abs(v - 3.0) <= 0.1 for v in raw)
    assert sym[0] == sym[1] and sym[2] == sym[3]

def test_back_reference_from_shifted_and_flipped_backs():
    rng = np.random.default_rng(0); canons = []
    for i in range(25):
        scene = place(render_miscut(tuple(rng.uniform(-0.6, 0.6, 2)), back=True), angle_deg=float(rng.uniform(-8, 8)))
        c = canon_warp(scene.image, scene.quad)
        canons.append(cv2.rotate(c, cv2.ROTATE_180) if i % 2 else c)
    back, sym, raw = build_back_reference(canons)
    assert back.shape == (CANON_H, CANON_W, 3) and all(abs(v - 4.0) <= 0.15 for v in raw)
    scene = place(render_miscut((0.8, -0.6), back=True))
    b = borders_from_alignment(align_to_reference(canon_warp(scene.image, scene.quad), back, sym), sym)
    t = scene.borders_mm
    assert abs(b[0] / (b[0] + b[1]) - t[0] / (t[0] + t[1])) <= 0.015

def test_save_load_roundtrip(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    assert load_centering_refs(s) is None
    refs = CenteringRefs((3.0,) * 4, (3.0,) * 4, _canon(render_card(back=True)), (4.0,) * 4, (4.0,) * 4, {"n_backs": 25})
    save_centering_refs(refs, s); got = load_centering_refs(s)
    assert got.front_frame_mm == (3.0,) * 4 and got.back_canon.shape == (CANON_H, CANON_W, 3) and got.report["n_backs"] == 25
```

- [ ] **Step 2: Run them and check they fail**

Run: `pytest tests/cardlab/test_centering_refs.py -v`
Expected: FAIL with `ModuleNotFoundError: cardlab.centering_refs`.

- [ ] **Step 3: Implement `cardlab/centering_refs.py`, the two `Settings` properties, and the CLI command**

What `centering-refs` does:
- **Fronts:** load every reference under `pristine_dir/<set>/*.webp` with `pristine.load_pristine`, then call `nominal_frame` on their `canon_bgr`.
- **Backs:** choose from `measured.parquet` the rows that pass all of these:
  - `is_back == True`;
  - `ingest_ok`;
  - `duplicate_of` is null;
  - `register_quality ≥ settings.register_quality_min`;
  - `px_per_mm ≥ settings.px_per_mm_min`;
  - `match_confidence != "mismatch"`.

  Take the top `--n-backs` by `px_per_mm`. For each, rebuild the registration with `register.from_row(row)`, then call `canon_warp` and `build_back_reference`.
- **Report:** `report` holds the per-reference strongest-step table, the raw and symmetric frames, `n_backs` used and the number dropped.
- **Output:** save the result, then print the raw and symmetric front frame, the back frame and the counts.
- **Stop rule:** if any raw front median falls outside 1.8–3.0 mm, print it and exit with code 3 (spec §8).

- [ ] **Step 4: Run them and check they pass**

Run: `pytest tests/cardlab/test_centering_refs.py -v && pytest tests -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add cardlab/centering_refs.py cardlab/config.py cardlab/cli.py tests/cardlab/test_centering_refs.py
git commit -m "feat(centering): set-wide nominal frame and back reference"
```

---

### Task 3: `measure_centering`, reasons, fallback, overlay, precision check

**Files:**
- Modify: `cardlab/centering.py`
- Modify: `cardlab/measure.py` (additive only)
- Modify: `cardlab/config.py` (four settings)
- Create: `tests/cardlab/centering_fakes.py`
- Test: `tests/cardlab/test_centering_measure.py`

**Interfaces:**
- Consumes: Task 1, plus `CenteringRefs` (Task 2).
- Produces:
  - **Settings:**
    - `centering_align_min: float = 0.5` (provisional; Task 7 calibrates it);
    - `centering_max_shift_mm: float = 3.0`;
    - `centering_max_scale_dev: float = 0.04`;
    - `centering_fallback: bool = True`.
  - **`CTR_COLUMNS`:** `["ctr_side", "ctr_lr", "ctr_tb", "ctr_borders_mm", "ctr_method", "ctr_confidence", "ctr_reason", "ctr_affine", "ctr_rot180", "ctr_ms"]`.
  - **`@dataclass CenteringResult`:**
    - `side: str | None` (`"front"`, `"back"`, or None when not registered);
    - `lr`, `tb: float | None`;
    - `borders_mm: tuple4 | None`;
    - `method: str | None` (`"align"` or `"edge"`);
    - `confidence: float | None`;
    - `reason: str | None`;
    - `affine: np.ndarray | None`;
    - `rot180: bool`;
    - `ms: float`;
    - `columns() -> dict` keyed by `CTR_COLUMNS`. Borders become a list of 4 floats and the affine a list of 6 floats; both are None when absent.
  - **`measure_centering(img: np.ndarray, reg: Registration, card_ref: PristineRef | None, refs: CenteringRefs | None, settings: Settings) -> CenteringResult`.** The checks run in this order:
    1. `not_registered`: `reg.quad is None`.
    2. `low_resolution`: `px_per_mm(reg.quad) < settings.px_per_mm_min`.
    3. Side: back when `reg.is_back is True`, otherwise front.
    4. `no_reference`: `refs is None`; or front with `card_ref is None`; or back with `refs.back_canon is None`.
    5. Align. Fronts use `card_ref.canon_bgr` and `refs.front_frame_mm`. Backs use `refs.back_canon` and `refs.back_frame_mm`, trying the photo canon as-is and rotated 180°, keeping the better result and setting `rot180`.
    6. `low_alignment`: `confidence < centering_align_min`.
    7. `implausible_shift`: `|scale − 1| > centering_max_scale_dev`, or any `|border − nominal| > centering_max_shift_mm`, or any border ≤ 0.1 mm.
    8. Fallback. Only when the align reason is `low_alignment` or `implausible_shift`, and `settings.centering_fallback`, and `reg.is_back is False`, call `measure.centering_edge_detail` with the nominal front frame. If it measures, return `method="edge"` with `confidence` set to its minimum inlier fraction. If not, keep the align reason.
  - **`measure.centering_edge_detail(img: np.ndarray, reg: Registration, frame_mm: tuple4) -> tuple[tuple4 | None, str | None, float]`.** Returns `(borders_mm, reason, min_inlier_frac)`. It is the existing line search, with two changes:
    - the frame comes from `frame_mm`, not `pristine.frame_frac`;
    - the glare rule is repaired: per side, the glare threshold is `max(250, that side's border L + 20)`. The border L is the median LAB L of the samples at distances `[band_lo, 0.5 × nominal border]` across that side's scanlines.

    Refactor `_measure_centering` onto a shared helper so its own output is unchanged.
  - **`draw_centering_overlay(img: np.ndarray, reg: Registration, result: CenteringResult) -> np.ndarray`.** Returns the canon (rotated when `rot180`) with:
    - the card outline;
    - the four measured frame lines (green for align, orange for edge);
    - text such as `"L/R 57/43  T/B 52/48  conf 0.83"`, or the reason in red when not measured.
  - **`precision_check_align(n: int = 30, seed: int = 0) -> dict`** with keys `n`, `mean_abs_err`, `p95_abs_err`, `max_abs_err`:
    - random art shifts within ±1.5 mm, angle ±12°, tilt 0–0.04;
    - glare on every second scene, a back on every third;
    - the error is the larger of the lr and tb errors.
  - **`tests/cardlab/centering_fakes.py`:**
    - `FRONT_REF: PristineRef` (centred synthetic front, `from_image(to_asset(render_card()))`);
    - `REFS_SYN: CenteringRefs`: front frame = `FRONT_REF.frame_frac` in mm (about 2.89 mm, **not** 3 mm, because `to_asset` and the 1 px trim move it; this is the synthetic stand-in for the measured nominal frame); back canon = `cv2.resize(render_card(back=True), (CANON_W, CANON_H), INTER_AREA)` with back frame (4, 4, 4, 4); `precision_check_align` builds its references the same way;
    - `reg_from_scene(scene, is_back) -> Registration` (quad from the scene, native size from `geometry.native_size`).

- [ ] **Step 1: Write the failing tests** in `tests/cardlab/test_centering_measure.py`

```python
import cv2, numpy as np, pytest
import cardlab.centering as C
from cardlab.centering import CTR_COLUMNS, Alignment, draw_centering_overlay, measure_centering, precision_check_align
from cardlab.config import Settings
from cardlab.register import register_photo
from cardlab.synth import place, render_card, render_miscut
from tests.cardlab.centering_fakes import FRONT_REF, REFS_SYN, reg_from_scene

S = Settings(_env_file=None, registration_rules="v2")
NOFB = Settings(_env_file=None, registration_rules="v2", centering_fallback=False)
def _truth(b): return b[0] / (b[0] + b[1]), b[2] / (b[2] + b[3])

def test_front_end_to_end_through_registration():
    scene = place(render_miscut((1.0, 0.5)), angle_deg=6.0)
    reg = register_photo(scene.image, FRONT_REF, "unknown", S)
    r = measure_centering(scene.image, reg, FRONT_REF, REFS_SYN, S)
    lr, tb = _truth(scene.borders_mm)
    assert (r.side, r.method, r.reason) == ("front", "align", None)
    assert abs(r.lr - lr) <= 0.01 and abs(r.tb - tb) <= 0.01 and r.confidence >= S.centering_align_min

@pytest.mark.parametrize("flip", [False, True])
def test_back_upright_and_upside_down(flip):
    card = render_miscut((0.7, -0.5), back=True)
    t = place(card).borders_mm                                        # the card's own borders
    scene = place(cv2.rotate(card, cv2.ROTATE_180) if flip else card)
    r = measure_centering(scene.image, reg_from_scene(scene, True), None, REFS_SYN, S)
    assert r.side == "back" and r.rot180 is flip and abs(r.lr - t[0] / (t[0] + t[1])) <= 0.01

def test_reasons():
    scene = place(render_miscut((0.5, 0.5)))
    unreg = reg_from_scene(scene, False); unreg.quad = None
    assert measure_centering(scene.image, unreg, FRONT_REF, REFS_SYN, S).reason == "not_registered"
    small = place(render_miscut((0.5, 0.5), height_px=400))
    assert measure_centering(small.image, reg_from_scene(small, False), FRONT_REF, REFS_SYN, S).reason == "low_resolution"
    assert measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, None, S).reason == "no_reference"
    no_back = C.CenteringRefs(REFS_SYN.front_frame_mm, REFS_SYN.front_frame_raw_mm, None, None, None, {})
    assert measure_centering(scene.image, reg_from_scene(scene, True), None, no_back, S).reason == "no_reference"

def test_wrong_card_is_not_measured():
    scene = place(render_card(back=True))
    r = measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, NOFB)
    assert (r.reason, r.lr) == ("low_alignment", None)

def test_unknown_side_back_never_gets_a_front_number():  # Review Focus 2
    scene = place(render_card(back=True))
    r = measure_centering(scene.image, reg_from_scene(scene, None), FRONT_REF, REFS_SYN, S)  # fallback on
    assert (r.reason, r.lr, r.method) == ("low_alignment", None, None)

def test_implausible_shift(monkeypatch):
    big = Alignment(np.array([[1.0, 0, 60.0], [0, 1.0, 0]]), 0.99, 1.0)        # ~3.7 mm
    monkeypatch.setattr(C, "align_to_reference", lambda *a, **k: big)
    scene = place(render_miscut((0.0, 0.0)))
    assert measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, NOFB).reason == "implausible_shift"

def test_fallback_line_search_with_bright_border(monkeypatch):
    monkeypatch.setattr(C, "align_to_reference", lambda *a, **k: Alignment(np.eye(2, 3), 0.1, 1.0))
    scene = place(render_card(borders_mm=(2.5, 3.5, 3.0, 3.0), border_bgr=(252, 252, 252)))
    r = measure_centering(scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, S)
    assert r.method == "edge" and abs(r.lr - 2.5 / 6.0) <= 0.01 and 0.4 <= r.confidence <= 1.0

def test_sparkle_never_gives_a_wrong_number():  # Review Focus 1
    scene = place(render_miscut((0.6, -0.4))); img = scene.image.copy()
    rng = np.random.default_rng(1); ys, xs = np.nonzero(rng.random(img.shape[:2]) < 0.03); img[ys, xs] = 255
    r = measure_centering(img, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, NOFB)
    lr, _ = _truth(scene.borders_mm)
    assert r.reason == "low_alignment" or abs(r.lr - lr) <= 0.01

def test_quad_slightly_too_large_keeps_the_ratio():  # Review Focus 5
    scene = place(render_miscut((0.8, 0.0))); reg = reg_from_scene(scene, False)
    c = reg.quad.mean(axis=0); reg.quad = (c + (reg.quad - c) * 1.003).astype(np.float32)  # ~0.1 mm out
    r = measure_centering(scene.image, reg, FRONT_REF, REFS_SYN, S)
    assert abs(r.lr - _truth(scene.borders_mm)[0]) <= 0.01

def test_columns_and_overlay():
    scene = place(render_miscut((0.5, 0.5))); reg = reg_from_scene(scene, False)
    r = measure_centering(scene.image, reg, FRONT_REF, REFS_SYN, S); cols = r.columns()
    assert list(cols) == CTR_COLUMNS and len(cols["ctr_borders_mm"]) == 4 and len(cols["ctr_affine"]) == 6
    ov = draw_centering_overlay(scene.image, reg, r)
    assert ov.shape == (1430, 1024, 3) and ov.dtype == np.uint8
    none = measure_centering(scene.image, reg, FRONT_REF, None, S)
    assert none.columns()["ctr_borders_mm"] is None and draw_centering_overlay(scene.image, reg, none).shape == (1430, 1024, 3)

def test_synthetic_precision_meets_one_point():  # spec §6.1
    assert precision_check_align(n=30, seed=0)["max_abs_err"] <= 0.01
```

Add `tests/cardlab/test_config_centering.py`, asserting the four new defaults and the two path properties.

- [ ] **Step 2: Run them and check they fail**

Run: `pytest tests/cardlab/test_centering_measure.py tests/cardlab/test_config_centering.py -v`
Expected: FAIL (import errors).

- [ ] **Step 3: Implement the Task 3 interfaces** (`centering.py`, `centering_edge_detail` in `measure.py`, settings, `centering_fakes.py`)

- [ ] **Step 4: Run them and check they pass, and that the old centering tests are untouched**

Run: `pytest tests/cardlab/test_centering_measure.py tests/cardlab/test_config_centering.py tests/cardlab/test_measure.py tests/cardlab/test_measure_stage2.py -v && pytest tests -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add cardlab/centering.py cardlab/measure.py cardlab/config.py tests/cardlab/centering_fakes.py tests/cardlab/test_centering_measure.py tests/cardlab/test_config_centering.py
git commit -m "feat(centering): measure_centering with reasons, fallback, overlay"
```

---

### Task 4: Pipeline, `recenter`, score pass-through

**Files:**
- Modify: `cardlab/pipeline.py`
- Create: `cardlab/recenter.py`
- Modify: `cardlab/score_listing.py` (column pass-through only)
- Modify: `cardlab/cli.py` (`recenter`)
- Modify: `tests/cardlab/centering_fakes.py` (add `write_tiny_corpus`)
- Test: `tests/cardlab/test_centering_pipeline.py`

**Interfaces:**
- Consumes: `measure_centering`, `CTR_COLUMNS`, `CenteringResult` (Task 3); `load_centering_refs` (Task 2).
- Produces:
  - **Pipeline:**
    - `pipeline.process_photo(..., centering_refs: CenteringRefs | None = None)` (a new keyword, last);
    - `PhotoResult.ctr: CenteringResult | None = None`;
    - `photo_columns` adds every `CTR_COLUMNS` key, with `ctr_reason="not_registered"` when there is no measurement;
    - `run()` loads `load_centering_refs(settings)` once and passes it to the workers through `_init_worker`;
    - `measured.parquet` gains `CTR_COLUMNS`, and `_empty_stage_columns` includes them.
  - **`recenter.recenter_frame(measured: pd.DataFrame, settings: Settings, refs: CenteringRefs, card_refs: dict[str, PristineRef], workers: int | None = None) -> pd.DataFrame`.** Returns a copy with `CTR_COLUMNS` set:
    - a row with `ingest_ok` False or no stored quad gets `not_registered`;
    - an unreadable or missing `local_path` gets `image_missing`;
    - every other column is unchanged;
    - it uses a process pool like `pipeline.run` when `workers != 1`.
  - **`recenter.run(settings: Settings, workers: int | None = None) -> Path`.** Reads `measured.parquet` and loads card refs with `pipeline._load_pristine_refs(measured, settings)`. Raises `RuntimeError("no centering references: run `cardlab centering-refs` first")` when the refs are missing. Writes `measured.parquet` through `guard_write`.
  - **CLI** `cardlab recenter [--workers N]` prints the front and back measured shares and the reason counts.
  - **`score_listing`** carries `CTR_COLUMNS` in its tile frame, copied from the photo columns the same way as the `centering_*` ones.
  - **`centering_fakes.write_tiny_corpus(tmp_path) -> Settings`** writes:
    - a synthetic reference to `pristine/sv01/001.webp`;
    - `REFS_SYN` through `save_centering_refs`;
    - one miscut photo file;
    - a 3-row `measured.parquet`: row 1 is good; row 2 has `ingest_ok` False; row 3 is a front whose `local_path` does not exist.

    Rows carry `photo_id`, `card_id="sv01-001"`, `card_set_id="sv01"`, `card_local_id="001"`, `local_path`, `ingest_ok`, `quad_xy` (8 floats), `native_w`, `native_h`, `is_back=False`, `holder`, `register_quality=1.0`, and an unrelated column `keep_me`.

- [ ] **Step 1: Write the failing tests** in `tests/cardlab/test_centering_pipeline.py`

```python
import pandas as pd
from cardlab.centering import CTR_COLUMNS
from cardlab.config import Settings
from cardlab.pipeline import photo_columns, process_photo
from cardlab.recenter import recenter_frame, run
from cardlab.synth import place, render_miscut
from tests.cardlab.centering_fakes import FRONT_REF, REFS_SYN, write_tiny_corpus

S = Settings(_env_file=None, registration_rules="v2")

def test_process_photo_fills_ctr_columns():
    scene = place(render_miscut((1.0, -0.5)), angle_deg=4.0)
    cols = photo_columns(process_photo(scene.image, FRONT_REF, "unknown", S, centering_refs=REFS_SYN))
    t = scene.borders_mm
    assert set(CTR_COLUMNS) <= set(cols) and abs(cols["ctr_lr"] - t[0] / (t[0] + t[1])) <= 0.01

def test_process_photo_without_refs_says_why():
    scene = place(render_miscut((0.0, 0.0)))
    assert photo_columns(process_photo(scene.image, FRONT_REF, "unknown", S))["ctr_reason"] == "no_reference"

def test_recenter_frame_reasons_and_untouched_columns(tmp_path):
    s = write_tiny_corpus(tmp_path); measured = pd.read_parquet(s.measured_path)
    out = recenter_frame(measured, s, REFS_SYN, {"sv01-001": FRONT_REF}, workers=1)
    assert out["ctr_reason"].tolist()[:1] == [None]
    assert out["ctr_reason"].tolist()[1:] == ["not_registered", "image_missing"]
    pd.testing.assert_frame_equal(out[measured.columns], measured)

def test_recenter_run_writes_measured(tmp_path):
    s = write_tiny_corpus(tmp_path); run(s, workers=1)
    got = pd.read_parquet(s.measured_path)
    assert set(CTR_COLUMNS) <= set(got.columns) and got["keep_me"].tolist() == [1, 2, 3]
```

- [ ] **Step 2: Run them and check they fail**

Run: `pytest tests/cardlab/test_centering_pipeline.py -v`
Expected: FAIL (`process_photo() got an unexpected keyword argument 'centering_refs'`).

- [ ] **Step 3: Implement the Task 4 interfaces**

- [ ] **Step 4: Run them and check they pass**

Run: `pytest tests/cardlab/test_centering_pipeline.py -v && pytest tests -q`
Expected: all PASS, including every existing `test_pipeline*` and `test_score*` file.

- [ ] **Step 5: Commit**

```bash
git add cardlab/pipeline.py cardlab/recenter.py cardlab/score_listing.py cardlab/cli.py tests/cardlab/centering_fakes.py tests/cardlab/test_centering_pipeline.py
git commit -m "feat(centering): ctr columns in process, recenter command"
```

---

### Task 5: Listing centering, features, grader centering mode

**Files:**
- Create: `cardlab/centering_listing.py`
- Modify: `cardlab/scorer.py`, `cardlab/grader.py`, `cardlab/score_listing.py`, `cardlab/cli.py`
- Test: `tests/cardlab/test_centering_features.py`

**Interfaces:**
- Consumes: `CTR_COLUMNS` (Task 3; read from data frame columns, no import needed).
- Produces:
  - **`centering_listing.listing_centering(tiles: pd.DataFrame) -> dict[str, float]`.** Keys: `front_lr`, `front_tb`, `front_conf`, `back_lr`, `back_tb`, `back_conf`.
    - It works on one row per `photo_id`.
    - Per `ctr_side`, it picks the photo with finite `ctr_lr` and the highest `ctr_confidence`; ties go to the higher max `sharpness`.
    - A value is NaN when there is no such photo, or when the `ctr_*` columns are absent.
    - Imports: pandas and numpy only.
  - **`scorer.listing_features(tiles, centering: str = "edge")`.**
    - `"edge"` is exactly today's output.
    - `"align"` sets `centering_lr_dev = |front_lr − 0.5|` and `centering_tb_dev = |front_tb − 0.5|` from `listing_centering`, with every other feature identical to `"edge"`.
    - Any other value raises `ValueError`.
  - **`grader`:**
    - `CENTERING_EXTRA = ["back_centering_lr_dev", "back_centering_tb_dev"]` and `MEASURE_COLUMNS = FEATURE_COLUMNS + CENTERING_EXTRA`.
    - `grader_features(tiles, with_nn, centering: str = "edge")`: the extra columns are filled in `"align"` mode and NaN in `"edge"` mode.
    - `train_grader(manifest, settings, nn=..., probes=..., centering: str = "edge")` builds `X_measure` on `MEASURE_COLUMNS` and passes `centering` through, including at the direct `listing_features` call near line 329.
    - `GraderBundle` gains a final field `centering: str = "edge"`. It is saved in `refs.json` and loaded with `refs.get("centering", "edge")`.
  - **`score_listing`** calls `grader_features(tiles, with_nn, centering=bundle.centering)`.
  - **CLI** `cardlab train-grader --centering [edge|align]` (default `align`; anything else exits with code 2) and `--tag TEXT` (default empty). The output directory is `grader-{version}` or `grader-{version}-{tag}`.

- [ ] **Step 1: Write the failing tests** in `tests/cardlab/test_centering_features.py`

Build the tile frame and the training manifest the way `tests/cardlab/test_grader.py` does: copy its helper into this file, then add the `ctr_*` columns. Imports: `json, numpy as np, pytest`, `typer.testing.CliRunner`, `cardlab.cli.app`, `CTR_COLUMNS`, `listing_centering`, `listing_features`, and `grader.{CENTERING_EXTRA, GraderBundle, grader_features, train_grader}`.

```python
def test_listing_centering_picks_highest_confidence_per_side():
    # three photos: front A (conf .7, lr .55), front B (conf .9, lr .58), back C (conf .8, lr .45)
    got = listing_centering(tiles)
    assert (got["front_lr"], got["front_conf"], got["back_lr"]) == (0.58, 0.9, 0.45)

def test_listing_centering_without_ctr_columns_is_nan():
    assert all(np.isnan(v) for v in listing_centering(tiles.drop(columns=CTR_COLUMNS)).values())

def test_edge_mode_is_unchanged_and_align_only_moves_centering():
    edge, default, align = listing_features(tiles, "edge"), listing_features(tiles), listing_features(tiles, "align")
    assert edge.keys() == default.keys() and all(_same(edge[k], default[k]) for k in edge)
    assert align["centering_lr_dev"] == pytest.approx(0.08)
    assert all(_same(edge[k], align[k]) for k in edge if not k.startswith("centering_"))
    with pytest.raises(ValueError): listing_features(tiles, "bogus")

def test_grader_features_back_columns():
    assert grader_features(tiles, False, "align")["back_centering_lr_dev"] == pytest.approx(0.05)
    assert np.isnan(grader_features(tiles, False, "edge")["back_centering_lr_dev"])

def test_bundle_keeps_centering_and_old_bundles_load_as_edge(tmp_path):
    b = train_grader(manifest, settings, nn={}, probes={}, centering="align")
    assert b.centering == "align" and set(CENTERING_EXTRA) <= set(b.feature_columns)
    b.save(tmp_path / "g"); assert GraderBundle.load(tmp_path / "g").centering == "align"
    refs = json.loads((tmp_path / "g" / "refs.json").read_text()); refs.pop("centering")
    (tmp_path / "g" / "refs.json").write_text(json.dumps(refs))
    assert GraderBundle.load(tmp_path / "g").centering == "edge"

def test_cli_rejects_unknown_centering():
    assert CliRunner().invoke(app, ["train-grader", "--centering", "bogus"]).exit_code == 2
```

`_same(a, b)` is true when both values are NaN or they are equal.

- [ ] **Step 2: Run them and check they fail**

Run: `pytest tests/cardlab/test_centering_features.py -v`
Expected: FAIL (import errors).

- [ ] **Step 3: Implement the Task 5 interfaces**

- [ ] **Step 4: Run them and check they pass**

Run: `pytest tests/cardlab/test_centering_features.py tests/cardlab/test_scorer.py tests/cardlab/test_grader.py tests/cardlab/test_grader_leak.py tests/cardlab/test_train_grader_cli.py -v && pytest tests -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add cardlab/centering_listing.py cardlab/scorer.py cardlab/grader.py cardlab/score_listing.py cardlab/cli.py tests/cardlab/test_centering_features.py
git commit -m "feat(centering): listing centering features and grader --centering mode"
```

---

### Task 6: Centering check report and wrong-card calibration

**Files:**
- Create: `cardlab/centering_check.py`
- Modify: `cardlab/cli.py` (`centering-check`)
- Test: `tests/cardlab/test_centering_check.py`

**Interfaces:**
- Consumes: `listing_centering` (Task 5), `measure_centering` / `draw_centering_overlay` / `canon_warp` / `align_to_reference` (Tasks 1 and 3), `load_centering_refs` (Task 2), `register.from_row`.
- Produces:
  - **`summarize(measured: pd.DataFrame, settings: Settings) -> dict`.** A pure function, with these exact definitions:
    - **eligible:** `ingest_ok`, and `duplicate_of` null, and `register_quality ≥ settings.register_quality_min`, and `match_confidence != "mismatch"`, and `card_id` not null.
    - **front / back:** front is eligible with `is_back != True`; back is eligible with `is_back == True`.
    - **`coverage_front`, `coverage_back`:** the share of each side with finite `ctr_lr`.
    - **`reasons_front`, `reasons_back`:** counts of `ctr_reason` among the unmeasured. **`methods`:** counts of `ctr_method` among the measured.
    - **Listing value:** per `item_id`, `listing_centering` over the eligible rows, then `off = max(|front_lr − 0.5|, |front_tb − 0.5|)`.
    - **PSA grade:** `pd.to_numeric(grade_raw)` where `grader` upper-cased is `"PSA"` and the grade is in {8, 9, 10}. Confirm the column names in `sources.CANDIDATE_COLUMNS` first.
    - **`psa10_worse_than_60`:** the share of PSA 10 listings with `off > 0.10`. **`n_psa10`:** the number of PSA 10 listings measured.
    - **`median_off_by_grade`** for 8, 9 and 10, and **`grades_separate`:** `med10 < med9 < med8`.
    - **`consistency`:** over listings with ≥ 2 measured front photos, the share whose lr spread and tb spread (max − min) are both ≤ 0.02. **`n_consistency`** is the count of those listings.
    - **`auc_10_vs_not`:** `roc_auc_score(grade == 10, −off)` over PSA 8/9/10 listings, or None when only one class is present.
    - **`timing_ms`:** `{p50, p95}` of `ctr_ms`.
    - **`targets`:** for each of `coverage_front ≥ 0.70`, `coverage_back ≥ 0.70`, `psa10_worse_than_60 ≤ 0.05`, `grades_separate`, `consistency ≥ 0.80` and `timing_p95_ms ≤ 1000`, a dict `{value, target, pass}`.
  - **`wrong_card_confidences(measured: pd.DataFrame, card_refs: dict[str, PristineRef], refs: CenteringRefs, settings: Settings, n: int = 300, seed: int = 0) -> np.ndarray`.** Takes `n` random eligible registered fronts, aligns each against a random other card's reference with `refs.front_frame_mm`, and returns the confidences.
  - **`suggest_align_min(wrong: np.ndarray) -> float`:** `max(0.5, ceil(100 · percentile(wrong, 99)) / 100)`.
  - **`run(settings: Settings, n: int = 50, seed: int = 0) -> tuple[Path, dict]`.** Writes `dataset/centering_check.json` (the summary plus `precision_check_align(30)` and `refs.report`) and `dataset/centering_check.html`. The page shows:
    - the targets table;
    - overlays for `n` measured fronts, `n` measured backs, and up to 30 per failure reason;
    - every PSA 10 listing worse than 60/40 (capped at 100).

    The existing stage 2 `centering_audit.html` is left alone.
  - **CLI** `cardlab centering-check [--n 50] [--seed 0] [--calibrate]`. With `--calibrate` it only prints the wrong-card confidence percentiles (p50, p90, p99, max), the right-card percentiles from the same 300 photos aligned to their own card, and `suggest_align_min`. Nothing is written.

- [ ] **Step 1: Write the failing tests** in `tests/cardlab/test_centering_check.py`

Hand-build a measured frame. All rows are eligible unless the list says otherwise; listing A has two front photos.

| row | listing | grade | photo | `ctr_*` values |
|---|---|---|---|---|
| A1 | A | PSA 10 | front | lr .52, tb .50, conf .9 |
| A2 | A | PSA 10 | front | lr .53, tb .51, conf .8 |
| B | B | PSA 10 | front | lr .65, tb .50, conf .9 |
| C | C | PSA 9 | front | lr .56, tb .50 |
| D | D | PSA 8 | front | lr .62, tb .50 |
| E | E | — | back | measured |
| F | F | — | front | unmeasured, `ctr_reason="low_alignment"` |
| G | G | — | front | `match_confidence="mismatch"` (not eligible) |
| H | H | — | front | `duplicate_of` set (not eligible) |

```python
def test_summarize_numbers():
    s = summarize(frame, Settings(_env_file=None))
    assert s["coverage_front"] == pytest.approx(5 / 6) and s["coverage_back"] == 1.0
    assert s["reasons_front"] == {"low_alignment": 1}
    assert s["psa10_worse_than_60"] == 0.5 and s["n_psa10"] == 2
    assert s["median_off_by_grade"] == {8: pytest.approx(0.12), 9: pytest.approx(0.06), 10: pytest.approx(0.085)}
    assert s["grades_separate"] is False
    assert s["consistency"] == 1.0 and s["n_consistency"] == 1
    assert s["targets"]["coverage_front"]["pass"] is True and s["targets"]["psa10_worse_than_60"]["pass"] is False

def test_suggest_align_min():
    assert suggest_align_min(np.full(100, 0.1)) == 0.5 and suggest_align_min(np.full(100, 0.734)) == 0.74

def test_run_writes_report(tmp_path):
    s = write_tiny_corpus(tmp_path); recenter.run(s, workers=1)
    path, summary = run(s, n=2, seed=0)
    assert path.name == "centering_check.html" and "targets" in json.loads((path.parent / "centering_check.json").read_text())
```

Two checks on the expected medians:
- For grade 10, listing A's chosen photo is A1 (conf .9), so A's off is .02 and B's is .15. The median is .085, and the test asserts that.
- For grade 8, D's off is .12; for grade 9, C's off is .06. Because .085 is not below .06, `grades_separate` is False.

- [ ] **Step 2: Run them and check they fail**

Run: `pytest tests/cardlab/test_centering_check.py -v`
Expected: FAIL (import error).

- [ ] **Step 3: Implement the Task 6 interfaces**

- [ ] **Step 4: Run them and check they pass**

Run: `pytest tests/cardlab/test_centering_check.py -v && pytest tests -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add cardlab/centering_check.py cardlab/cli.py tests/cardlab/test_centering_check.py
git commit -m "feat(centering): centering-check report and wrong-card calibration"
```

---

### Task 7: Live run on real data and results

Report everything in `docs/superpowers/plans/2026-11-18-cardlab-centering-results.md`, which you create here. Keep each step's printed output there, trimmed.

- [ ] **Step 1: Wait for the data refresh to finish.** It has finished when both of these hold:
  - `pgrep -fl "cardlab (collect|galleries|fetch|ingest|process|dataset)"` prints nothing;
  - `docs/superpowers/plans/2026-11-17-cardlab-stage-2-results.md` has the refresh's before/after section.

  If either does not hold, poll every 20 minutes with short checks (no long `sleep`), and do not run anything that writes under `data/cardlab/`.

- [ ] **Step 2: Build the references.**

  Run: `cardlab centering-refs --n-backs 300`

  Record:
  - the raw and symmetric front frame;
  - the per-reference spread (how many references have all four strongest steps within ±0.15 mm of the raw median);
  - the back frame, and the backs used and dropped.

  Expected: the raw front medians are near 2.31 / 2.37 / 2.31 / 2.31 mm (the planner measured this on the 93 assets). **Stop and report** if the command exits with code 3.

  Then open `pristine/back_reference.png` with the Read tool and check it looks like a sharp card back, not a blur. If it is a blur, stop and report.

- [ ] **Step 3: Calibrate the alignment threshold.**

  Run: `cardlab centering-check --calibrate`

  Record the wrong-card and right-card percentiles and the suggestion. Set `centering_align_min` in `cardlab/config.py` to the suggested value, then:

  ```bash
  pytest tests -q
  git add cardlab/config.py
  git commit -m "chore(centering): calibrated align threshold"
  ```

  If the right-card p50 is below the suggested threshold, coverage will fail. Record that and continue; do not lower the threshold below the suggestion.

- [ ] **Step 4: Measure.**

  Run: `cardlab recenter`

  Record the front and back measured shares and the reason counts.

- [ ] **Step 5: Check.**

  Run: `cardlab centering-check`

  Copy the targets table into the results file, along with the reasons, methods, the AUC, the timing and the synthetic precision. Open the HTML page, and look at 5 measured fronts, 5 measured backs and 5 PSA 10 outliers with the Read tool on the overlay images. Write one line each on whether the green lines sit on the real border.

  If a target is missed, say so plainly. Do not change parameters to pass the PSA check.

- [ ] **Step 6: Re-train on identical data with the old and the new centering.**

  ```bash
  cardlab dataset
  cardlab train-grader --centering edge --tag a-edge
  cardlab train-grader --centering align --tag b-align
  ```

  The `b-align` bundle sorts last, so `score` loads it. In the results file, add a table with one row per bundle. The columns are, for `measure` and `measure+dinov3` where present: exact, balanced, within one, 10-vs-not, and `by_holder`. Also include the centering-only `auc_10_vs_not` from Step 5.

- [ ] **Step 7: Final verification.** Run `pytest tests -q` and confirm everything passes. Then `cardlab score` one real listing photo set the way stage 2 Task 12 did, and confirm it runs with the `b-align` bundle.

- [ ] **Step 8: Write the summary at the top of the results file and commit.** The summary covers:
  1. whether each target passed;
  2. whether centering moved balanced accuracy, and by how much;
  3. what the owner should look at: the path to `centering_check.html` and the outlier section.

  ```bash
  git add docs/superpowers/plans/2026-11-18-cardlab-centering-results.md docs/superpowers/plans/2026-11-18-cardlab-centering.md
  git commit -m "docs(centering): live results"
  ```

---

## Execution notes for the controller

- **Model tiers:** use the strongest model for Tasks 1, 3 and 6 (alignment, reasons and fallback, and the report's numbers). Tasks 2, 4 and 5 can use the standard tier. Task 7 is the controller's own job.
- **Overlap:** Tasks 1–6 touch no real data and can run while the refresh agent works. Task 7 waits (Step 1).
- **Stopping:** if a task's tests cannot pass without changing a slice 1 test or the stage 2 `centering_*` behaviour, stop and report rather than work around it.
