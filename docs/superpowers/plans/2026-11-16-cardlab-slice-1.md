# cardlab Slice 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task (the method the project owner chose on 2026-11-16). Steps use checkbox (`- [ ]`) syntax for tracking. Read the **Execution** section before dispatching anything.

**Goal:** `cardlab score <eBay listing>` returns a 1–10 condition score, or a reasoned "can't tell", for any sv01 listing.

**Architecture:** A new `cardlab` package next to `cardprep` in the team repository. Stage 0 gets bytes onto disk (the only network code); stages 1–6 turn photos into a labelled, split manifest; stage 7 trains a small scikit-learn scorer and scores one listing. Every pixel stage is a pure per-photo function, so the batch pipeline and `score` run the same code.

**Tech Stack:** Python ≥ 3.11, OpenCV (headless), NumPy, pandas + pyarrow, scikit-image (SSIM), scikit-learn, httpx, pydantic-settings, typer, pytest + respx.

**Spec:** `docs/superpowers/specs/2026-11-14-condition-corpus-factory-design.md` (rev 3.1). This plan covers **slice 1 only** (spec §3.5). Next steps N1–N8 each get their own plan.

## Where things are

```
ML_DataScraper/                       B's repository (do not modify)
  .env                                existing; eBay keys go here (never read or print its values)
  data/silver/{cards,listings,sales,images}.jsonl     read-only input
  data/cardlab/                       created by this plan; the only place cardlab writes
  BAC_ML_POKEMON_TEAM/                the team repository, branch `lucas`  ← all code changes happen here
    cardprep/                         existing (A); reuse cardprep.crop.foreground_mask, do not edit
    cardlab/                          new
    tests/cardlab/                    new
    pyproject.toml                    modified in Task 1
```

Run every command from `BAC_ML_POKEMON_TEAM/`. Work on a new branch `cardlab-slice-1` created from `lucas`.

## Execution

**Method:** subagent-driven. A fresh implementer per task, a fresh reviewer per task before the next one starts, and one whole-branch review at the end.

**Which model does what.** The owner plans to implement with lighter models. That suits most of this plan, because every task pins its interfaces and its tests. It does not suit the geometry and vision tasks, where the code has to be tuned until sub-pixel tests pass and a lighter model is likely to loop or to quietly loosen a test.

| Tasks | Work | Model |
|---|---|---|
| 1, 3, 4, 5, 11, 12, 13, 14, 16 | scaffold, adapters, fetch, ingest, pipeline glue, dataset, QC, eBay client, the `score` command | a lighter model is fine |
| 2 | the synthetic scenes | strongest available — every later test trusts its ground truth |
| 6, 7, 8, 9, 10 | pristine frame, card quad, holders and orientation, measurement, regions | strongest available |
| 15 | the scorer | mid-tier or better |
| 17 | real-data run and the write-up | lighter model to run it; strongest to judge the revision triggers and order the next steps |
| every review | per-task and whole-branch | strongest available, always |

**Rules for every implementer.** Put these in each implementer's prompt verbatim.

1. Never change a test's assertions, tolerances or expected values to make it pass, and never mark a test skip or xfail. If a test looks wrong, stop and report why.
2. After three failed attempts at the same test, stop and report what was tried. Do not keep iterating and do not work around the test.
3. Use the exact names, signatures and constants in the task's **Interfaces** block. Add no files, features or dependencies the task does not name.
4. Never open, print or log `.env` or any key value.
5. Finish with the full suite green (`.venv/bin/pytest`), then commit with the message given.

**Rules for every reviewer.**

1. Compare each test file with the code block in this plan. Any change to an assertion, tolerance or expected value is a rejection unless the implementer reported it and the owner agreed.
2. Check the Global Constraints, in particular: no network code outside `fetch.py` and `collect.py`, no writes outside `<data_root>/cardlab/`, no `torch`, no secrets in code or output.
3. Check that the task's **Interfaces** block is honoured exactly; later tasks depend on it.

**When an implementer stops.** On Tasks 2 and 6–10, re-run the task with the strongest model rather than relaxing the test. Anywhere else, read the report first: a wrong test in this plan is possible, and the fix is to correct the plan, not to bend the code.

## File structure

| File | Responsibility |
|---|---|
| `cardlab/config.py` | `Settings`: paths, env files, every constant from spec §5.3 and §8.5 |
| `cardlab/cli.py` | typer app; one thin command per stage |
| `cardlab/sources.py` | read-only adapter for B's JSONL; card roster and scope |
| `cardlab/labels.py` | title-grade parsing, label ranks, raw-condition ranges |
| `cardlab/phash.py` | 64-bit perceptual hash |
| `cardlab/fetch.py` | stage 0: download bytes, `fetch_log.parquet`, pristine assets |
| `cardlab/collect.py` | stage 0: eBay Browse client, call ledger, smoke test, raw JSONL |
| `cardlab/ingest.py` | stage 1: `corpus.parquet` |
| `cardlab/geometry.py` | quad ordering, metrics, warps, px/mm |
| `cardlab/pristine.py` | reference image → nominal frame, `border_kind` |
| `cardlab/register.py` | stage 2: card quad, holders, orientation, back, identity |
| `cardlab/measure.py` | stage 3: centering, silhouette, whitening, colour cast |
| `cardlab/regions.py` | stage 4: region crops, masks, quality, gradability |
| `cardlab/anomaly.py` | stage 5: `anomaly_border`, `anomaly_silhouette` |
| `cardlab/pipeline.py` | `process_photo` (stages 2–4 for one image) and the batch runner |
| `cardlab/dataset.py` | stage 6: physical-card groups, `by_card` split, labels, manifest |
| `cardlab/qc.py` | slice-1 QC report (spec §12 items 1, 2, 5, 6, 8) |
| `cardlab/scorer.py` | stage 7: listing features, training, saved bundle |
| `cardlab/score_listing.py` | one listing in, the §11a.4 output out |
| `cardlab/synth.py` | synthetic card scenes with known ground truth; used by the tests and by the centering precision check |

## Global Constraints

- Only `cardlab/fetch.py` and `cardlab/collect.py` may open network connections. Tests never touch the network; HTTP is mocked with respx.
- `cardlab` writes only under `<data_root>/cardlab/`. It never writes to `silver/`, `bronze/`, `tables/`, `ops/`, `store/`, and never edits `cardprep/` or anything outside `BAC_ML_POKEMON_TEAM/` except that data folder.
- Flag, never drop: every stage keeps every input row and adds columns. Each column has exactly one writing stage.
- No upscaling: native warps and region crops are never larger than the source measures. Only the 1024 × 1430 analysis warp may upsample.
- Constants, verbatim from the spec: `CARD_ASPECT = 0.715882` (63 × 88 mm); `CANON_W, CANON_H = 1024, 1430`; `MIN_REGION_PX = 48`; `GLARE_MAX = 0.35`; `register_quality ≥ 0.6`; `px_per_mm ≥ 8`; aspect error ≤ 8 %; corner angles 90° ± 8°; quad/image area ratio in [0.15, 0.95]; `SHARPNESS_MIN_REL = 0.5`; eBay cap 4,800 calls/day; perceptual-hash cluster distance ≤ 6.
- Label ranks: 3 `psa_api`, 2 `human`, 1 `title` / `descriptor` / `condition`, 0 `none`. Nothing but the PSA cert API may set `psa_verified = true`.
- Scorer inputs never include `card_id`, rarity, or `identity_score`.
- Secrets: never read, print, log, or commit key values. Code may report only whether a name is set.
- No `torch` import anywhere in `cardlab`.
- Commit after every task with the message given. Do not push.

## Spec clarifications made by this plan

Each is a choice the spec left open or a place it contradicts itself. Flag any you disagree with before starting.

1. **No D adapter.** D has never run and there is no `cards.db`. `sources.py` reads B only; the Browse collector supplies the rest.
2. **`holder_seed` and `holder`.** The spec has stage 1 seed `holder` and stage 2 confirm it, which breaks "one writer per column". Stage 1 writes `holder_seed`; stage 2 writes `holder`.
3. **Raw per-region measurements live in stage 4.** `whitening_frac` and `outline_dev_mm` are written with the tiles; stage 5 only normalises them into `anomaly_border` and `anomaly_silhouette`.
4. **Deferred to next steps:** the `surface_holo` and `full_canonical` tiles (N3), `jpeg_quality` (N4), back-of-card centering.
5. **Back detection without a template.** `is_back` uses a blue-border test. The universal back template of spec §7.2b is built from collected backs in N5.
6. **One batch command.** `cardlab process` runs stages 2–5 and still writes the four separate Parquet files.
7. **Range labels.** A raw-condition range is trained in two passes: fit on point labels plus range midpoints, then refit with each range label replaced by the first model's prediction clipped into its range.
8. **`register_quality` weights** (Task 7) and the holder inset thresholds (Task 8) are defaults to tune on the real audit sample.

## Review Focus

Inputs the spec implies but would not otherwise be tested. Each has a test in the task named.

1. **A photo with several cards or a lot** → `register_reason = "multi_card"`, and `score` answers "can't tell" rather than scoring one of them (Tasks 7, 16).
2. **A landscape or upside-down photo** → orientation is resolved and `corner_tl` is the card's own top-left (Task 8).
3. **A dead image URL** (404, HTML error page, zero bytes; common for ended listings) → the row is kept with a reason and the run continues (Task 4).
4. **A listing with one small photo** (card under 8 px/mm) → `can_tell = false` with a resolution reason, no crash (Tasks 10, 16).
5. **A title that mentions a grade without having one** ("PSA 10 candidate", "PSA 10?") → not parsed as a grade (Task 3).

---

### Task 1: Package scaffold, settings, and the `.env` handoff

**Files:**
- Modify: `pyproject.toml`
- Create: `cardlab/__init__.py`, `cardlab/config.py`, `cardlab/cli.py`, `tests/cardlab/__init__.py`, `tests/cardlab/test_config.py`

**Interfaces:**
- Produces: `cardlab.config.REPO_ROOT: Path`; `Settings` with fields `data_root: Path`, `ebay_client_id: str`, `ebay_client_secret: str`, `ebay_daily_call_cap: int = 4800`, `scope_min_rarity_rank: int = 2`, `download_concurrency: int = 8`, `card_aspect: float = 0.715882`, `canon_w: int = 1024`, `canon_h: int = 1430`, `min_region_px: int = 48`, `glare_max: float = 0.35`, `register_quality_min: float = 0.6`, `px_per_mm_min: float = 8.0`, `aspect_tol: float = 0.08`, `angle_tol_deg: float = 8.0`, `area_ratio_min: float = 0.15`, `area_ratio_max: float = 0.95`, `sharpness_min_rel: float = 0.5`, `phash_max_hamming: int = 6`; path properties `cardlab_dir`, `silver_dir`, `raw_ebay_dir`, `photos_dir`, `pristine_dir`, `dataset_dir`, `models_dir`, `fetch_log_path`, `corpus_path`, `registered_path`, `measured_path`, `tiles_path`, `scores_path`, `sharpness_refs_path`; `guard_write(path: Path) -> Path`; `get_settings() -> Settings`; `cardlab.cli.app` (typer).

- [ ] **Step 1: Create the branch and environment**

```bash
git checkout -b cardlab-slice-1 lucas
python3 -m venv .venv && .venv/bin/pip install -U pip
```

- [ ] **Step 2: Write the failing test**

```python
# tests/cardlab/test_config.py
from pathlib import Path
import pytest
from cardlab.config import REPO_ROOT, Settings


def test_defaults_point_at_b_data_and_own_root():
    s = Settings(_env_file=None)
    assert s.data_root == REPO_ROOT.parent / "data"
    assert s.silver_dir == s.data_root / "silver"
    assert s.cardlab_dir == s.data_root / "cardlab"
    assert s.photos_dir == s.cardlab_dir / "photos"
    assert s.corpus_path == s.cardlab_dir / "corpus.parquet"
    assert (s.card_aspect, s.canon_w, s.canon_h) == (0.715882, 1024, 1430)
    assert (s.min_region_px, s.glare_max, s.ebay_daily_call_cap) == (48, 0.35, 4800)


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("CARDLAB_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("EBAY_CLIENT_ID", "id-x")
    s = Settings(_env_file=None)
    assert s.data_root == tmp_path and s.ebay_client_id == "id-x"


def test_guard_write_refuses_paths_outside_cardlab(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    assert s.guard_write(s.cardlab_dir / "x.parquet") == s.cardlab_dir / "x.parquet"
    with pytest.raises(ValueError):
        s.guard_write(s.silver_dir / "listings.jsonl")
```

- [ ] **Step 3: Run it to verify it fails**

Run: `.venv/bin/pytest tests/cardlab/test_config.py -v` → FAIL, `ModuleNotFoundError: cardlab`.

- [ ] **Step 4: Implement**

`pyproject.toml`: add `"scikit-image>=0.22"` to `dependencies`; set `[tool.setuptools] packages = ["cardprep", "cardlab"]`; add `[project.scripts] cardlab = "cardlab.cli:app"`. Then `.venv/bin/pip install -e ".[dev]"`.

`cardlab/config.py`: `Settings(BaseSettings)` with `SettingsConfigDict(env_file=(REPO_ROOT.parent / ".env", REPO_ROOT / ".env"), env_prefix="CARDLAB_", extra="ignore")`. The two eBay fields use `Field("", validation_alias="EBAY_CLIENT_ID")` and `"EBAY_CLIENT_SECRET"` so they ignore the prefix. `guard_write` resolves the path and raises `ValueError` unless it is inside `cardlab_dir`.

`cardlab/cli.py`: `app = typer.Typer(no_args_is_help=True)` and one command, `env-check`, which prints the env-file paths that exist and `EBAY_CLIENT_ID set: True|False`, `EBAY_CLIENT_SECRET set: True|False`. It prints no values.

- [ ] **Step 5: Run the tests** → `.venv/bin/pytest tests/cardlab/test_config.py -v` PASS; `.venv/bin/pytest` (whole suite) PASS.

- [ ] **Step 6: Hand the `.env` to the user and stop**

Run `.venv/bin/cardlab env-check`. Confirm `.env` appears in both `.gitignore` files. Tell the user: "The eBay keys go in `<absolute path printed by env-check>` as `EBAY_CLIENT_ID=` (App ID) and `EBAY_CLIENT_SECRET=` (Cert ID)." Do not open the file. Continue with Tasks 2–13, which need no keys; Task 14 needs the user's confirmation.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml cardlab tests/cardlab
git commit -m "feat(cardlab): package scaffold and settings"
```

---

### Task 2: Synthetic card scenes

**Files:**
- Create: `cardlab/synth.py`, `tests/cardlab/synth.py` (one line: `from cardlab.synth import *`), `tests/cardlab/test_synth.py`

**Interfaces:**
- Produces (in `cardlab/synth.py`; used by the tests of Tasks 4–16 and by `measure.precision_check`):
  - `render_card(height_px: int = 1232, borders_mm: tuple[float, float, float, float] = (3.0, 3.0, 3.0, 3.0), border_bgr: tuple[int, int, int] = (205, 205, 205), art_seed: int = 0, back: bool = False, full_art: bool = False, foil_border: bool = False) -> np.ndarray` — a flat BGR card, width `round(height_px * 63 / 88)`, borders given as L, R, T, B, rounded 3 mm corners, a dark title bar across the top 10 % of the art so the card is not symmetric under 180°. `back=True` draws a saturated blue 4 mm border.
  - `to_asset(card: np.ndarray) -> np.ndarray` — resized to 600 × 825, like a tcgdex asset.
  - `Scene` dataclass: `image: np.ndarray`, `quad: np.ndarray` (4 × 2 float32, the card's own TL, TR, BR, BL in image pixels), `px_per_mm: float`, `holder: str`, `borders_mm: tuple`.
  - `place(card, canvas: tuple[int, int] = (1800, 1800), bg_bgr=(60, 90, 60), angle_deg: float = 0.0, tilt: float = 0.0, holder: str = "none", seed: int = 0) -> Scene` — holders drawn as a faint translucent rectangle with a thin edge: sleeve 66 × 91 mm, toploader 76 × 101 mm, slab 81 × 135 mm with the card 28 mm below the slab's top.
  - `nick_corner(card, corner: str = "tl", size_mm: float = 1.5) -> np.ndarray`; `whiten_edge(card, side: str = "l", frac: float = 0.3, seed: int = 0) -> np.ndarray`; `add_glare(img, box: tuple[int, int, int, int]) -> np.ndarray`; `two_cards(seed: int = 0) -> np.ndarray`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_synth.py
import numpy as np
from tests.cardlab.synth import place, render_card, to_asset


def test_card_has_true_aspect():
    card = render_card(height_px=1232)
    assert card.shape[:2] == (1232, 882)


def test_place_reports_the_cards_own_corners():
    s = place(render_card(), angle_deg=0.0)
    w = np.linalg.norm(s.quad[1] - s.quad[0]); h = np.linalg.norm(s.quad[3] - s.quad[0])
    assert abs(w - 882) < 1 and abs(h - 1232) < 1 and abs(s.px_per_mm - 14.0) < 0.01
    flipped = place(render_card(), angle_deg=180.0)
    assert flipped.quad[0][1] > flipped.quad[3][1]      # own top-left is now below own bottom-left


def test_holder_does_not_move_the_card_quad():
    a, b = place(render_card(), holder="none"), place(render_card(), holder="toploader")
    assert np.allclose(a.quad, b.quad) and b.holder == "toploader"


def test_asset_is_tcgdex_sized():
    assert to_asset(render_card()).shape[:2] == (825, 600)
```

- [ ] **Step 2: Run** → FAIL, import error.
- [ ] **Step 3: Implement `cardlab/synth.py`** with the signatures above, and the one-line re-export in `tests/cardlab/synth.py`. Art is `np.random.default_rng(art_seed)` noise blurred with a 9 × 9 Gaussian; `foil_border=True` adds high-contrast noise (σ ≈ 25 grey levels) to the border; `tilt` is the fraction by which the top edge is shortened in the perspective warp.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git commit -am "test(cardlab): synthetic card scenes"` after `git add tests/cardlab`.

---

### Task 3: B adapter, card scope, and label parsing

**Files:**
- Create: `cardlab/sources.py`, `cardlab/labels.py`, `tests/cardlab/conftest.py`, `tests/cardlab/test_sources.py`, `tests/cardlab/test_labels.py`

**Interfaces:**
- Produces:
  - `sources.CANDIDATE_COLUMNS = ["source", "item_id", "item_group", "position", "url", "card_id", "card_set_id", "card_local_id", "match_confidence", "title", "price", "ended_at", "buying_format", "best_offer_accepted", "seller", "grader", "grade_raw", "grade_source", "raw_condition", "psa_cert"]`
  - `sources.item_group(item_id: str) -> str` — the legacy numeric eBay id (`"v1|366749903594|0"` → `"366749903594"`).
  - `sources.read_cards(silver_dir: Path) -> pd.DataFrame` — `card_id, set_id, local_id, name, rarity_norm, rarity_rank, image_url_hi`.
  - `sources.scope_cards(cards: pd.DataFrame, min_rank: int = 2) -> pd.DataFrame`.
  - `sources.read_b(silver_dir: Path) -> pd.DataFrame` — `CANDIDATE_COLUMNS`; `source` is `"soldcomps_listing"` or `"soldcomps_sale"`.
  - `labels.parse_title_grade(title: str | None) -> tuple[str, float] | None`
  - `labels.label_rank(grade_source: str) -> int`
  - `labels.grade_bucket(grader: str | None, grade: float | None) -> str`
  - `labels.RAW_CONDITION_RANGES: dict[str, tuple[int, int]]`; `labels.target_interval(grader, grade, raw_condition) -> tuple[float, float] | None`
  - `conftest.silver_dir` fixture.

Field mapping from B (real column names): listings → `item_id=item_id`, `url=image_url`, `price=price`, `buying_format=listing_type`, `ended_at=None`, `seller=seller`, `grader=grader`, `grade_raw=grade`, `psa_cert=cert_number`; sales → `item_id=sale_id`, `url=image_url`, `price=sold_price`, `ended_at`, `buying_format`, `best_offer_accepted`, `seller`. Both: `position=0`, `card_set_id="sv01"`, `card_local_id=card_id.split("-")[1]`, `grade_source="title"` when `grader` is set else `"none"`, `raw_condition=None`.

- [ ] **Step 1: Write the fixture and failing tests**

```python
# tests/cardlab/conftest.py
import json
import pytest

LISTINGS = [
    {"item_id": "366749903594", "card_id": "sv01-253", "image_url": "https://i.ebayimg.com/images/g/aaa/s-l1600.jpg",
     "title": "Miraidon ex 253/198 SV01: Scarlet & Violet Base Set Holo", "price": 7.75, "listing_type": "buyItNow",
     "match_confidence": "high", "grader": None, "grade": None, "cert_number": None, "seller": None, "status": "active"},
    {"item_id": "366749903595", "card_id": "sv01-253", "image_url": "https://i.ebayimg.com/images/g/bbb/s-l1600.webp",
     "title": "Miraidon ex 253/198 PSA 10 Scarlet & Violet Base Pokemon 2023", "price": 80.0, "listing_type": "auction",
     "match_confidence": "high", "grader": "PSA", "grade": 10.0, "cert_number": None, "seller": None, "status": "active"},
]
SALES = [
    {"sale_id": "168778537656", "card_id": "sv01-254", "image_url": "https://i.ebayimg.com/images/g/ccc/s-l1600.webp",
     "title": "Koraidon ex 254/198 Hyper Rare", "sold_price": 34.99, "ended_at": "2026-10-23", "buying_format": "buyItNow",
     "best_offer_accepted": True, "seller": "ronkrips", "match_confidence": "no_number", "grader": None, "grade": None},
    {"sale_id": "168778537657", "card_id": "sv01-254", "image_url": None,
     "title": "Koraidon ex CGC 9.5", "sold_price": 50.0, "ended_at": "2026-10-20", "buying_format": "auction",
     "best_offer_accepted": False, "seller": "x", "match_confidence": "high", "grader": "CGC", "grade": 9.5},
]
CARDS = [
    {"card_id": "sv01-001", "set_id": "sv01", "local_id": "001", "name": "Pineco", "rarity_norm": "common", "rarity_rank": 0,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/001/high.webp"},
    {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "Miraidon ex", "rarity_norm": "hyper_rare", "rarity_rank": 7,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/253/high.webp"},
    {"card_id": "sv01-254", "set_id": "sv01", "local_id": "254", "name": "Koraidon ex", "rarity_norm": "hyper_rare", "rarity_rank": 7,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/254/high.webp"},
]


@pytest.fixture
def silver_dir(tmp_path):
    d = tmp_path / "silver"; d.mkdir()
    for name, rows in {"listings": LISTINGS, "sales": SALES, "cards": CARDS}.items():
        (d / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return d
```

```python
# tests/cardlab/test_sources.py
import pytest
from cardlab.config import Settings
from cardlab.sources import CANDIDATE_COLUMNS, item_group, read_b, read_cards, scope_cards


def test_read_b_maps_listings_and_sales(silver_dir):
    df = read_b(silver_dir)
    assert list(df.columns) == CANDIDATE_COLUMNS and len(df) == 4          # the sale with no image is kept
    sale = df[df.item_id == "168778537656"].iloc[0]
    assert (sale.source, sale.price, sale.ended_at, sale.seller) == ("soldcomps_sale", 34.99, "2026-10-23", "ronkrips")
    graded = df[df.item_id == "366749903595"].iloc[0]
    assert (graded.grader, graded.grade_raw, graded.grade_source, graded.card_local_id) == ("PSA", 10.0, "title", "253")
    assert df[df.item_id == "366749903594"].iloc[0].grade_source == "none"
    assert df.url.isna().sum() == 1


def test_item_group_normalises_ids():
    assert item_group("v1|366749903594|0") == item_group("366749903594") == "366749903594"


def test_scope_is_rare_and_above(silver_dir):
    assert list(scope_cards(read_cards(silver_dir)).card_id) == ["sv01-253", "sv01-254"]


def test_real_inventory_matches_the_spec():
    s = Settings()
    if not (s.silver_dir / "listings.jsonl").exists():
        pytest.skip("B's data is not on this machine")
    df = read_b(s.silver_dir)
    assert (df.source == "soldcomps_listing").sum() == 1575 and (df.source == "soldcomps_sale").sum() == 1192
    assert df.url.nunique() == 2739
    cards = read_cards(s.silver_dir)
    assert len(cards) == 258 and len(scope_cards(cards)) == 93
```

```python
# tests/cardlab/test_labels.py
import pytest
from cardlab.labels import grade_bucket, label_rank, parse_title_grade, target_interval


@pytest.mark.parametrize("title,expected", [
    ("Miraidon ex 253/198 PSA 10 Scarlet & Violet Base Pokemon 2023", ("PSA", 10.0)),
    ("Pokémon Miraidon EX 253/198 Hyper Rare Full Art Holo CGC 9.5 2023", ("CGC", 9.5)),
    ("POKEMON 2023 SVI EN Hyper Rare MIRAIDON EX #253 PSA 9", ("PSA", 9.0)),
    ("Miraidon ex 253/198 NM PSA 10 candidate", None),
    ("Rare Candy 256/198 Gold - PSA 10?", None),
    ("Nest Ball 255/198 pack fresh, not PSA 10", None),
    ("Koraidon ex 254/198 Hyper Rare", None),
    (None, None),
])
def test_parse_title_grade(title, expected):
    assert parse_title_grade(title) == expected


def test_ranks_and_buckets():
    assert [label_rank(s) for s in ["psa_api", "human", "title", "descriptor", "condition", "none"]] == [3, 2, 1, 1, 1, 0]
    assert grade_bucket("PSA", 10.0) == "psa_10" and grade_bucket("PSA", 8.0) == "psa_other"
    assert grade_bucket("CGC", 9.5) == "cgc_other" and grade_bucket(None, None) == "raw"


def test_target_interval():
    assert target_interval("PSA", 9.0, None) == (9.0, 9.0)
    assert target_interval("CGC", 9.5, None) is None                 # other graders are not trained on
    assert target_interval(None, None, "Near Mint or Better") == (7.0, 10.0)
    assert target_interval(None, None, "Lightly Played (Excellent)") == (5.0, 6.0)
    assert target_interval(None, None, "Moderately Played (Very Good)") == (3.0, 4.0)
    assert target_interval(None, None, "Heavily Played (Poor)") == (1.0, 2.0)
    assert target_interval(None, None, None) is None
```

- [ ] **Step 2: Run** → `.venv/bin/pytest tests/cardlab/test_sources.py tests/cardlab/test_labels.py -v` FAIL, import errors.
- [ ] **Step 3: Implement both modules.** `parse_title_grade`: graders `PSA|BGS|CGC|SGC|ACE|TAG`, grade `\d{1,2}(\.5)?` between 1 and 10 directly after the grader; return `None` when the 12 characters before the match contain `not|non|like|possible|potential` or the 14 characters after it contain `candidate|contender|potential|worthy|ready|quality|?`. Raw-condition keys match on their first two words, case-insensitively.
- [ ] **Step 4: Run** → PASS (the real-inventory test passes on the owner's machine, skips elsewhere).
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): read B's listings and sales, parse grade labels"`.

---

### Task 4: Perceptual hash and fetch (stage 0)

**Files:**
- Create: `cardlab/phash.py`, `cardlab/fetch.py`, `tests/cardlab/test_phash.py`, `tests/cardlab/test_fetch.py`
- Modify: `cardlab/cli.py` (add `fetch`)

**Interfaces:**
- Consumes: `Settings`, `sources.read_b`, `sources.read_cards`, `sources.scope_cards`.
- Produces:
  - `phash.phash64(img_bgr: np.ndarray) -> int`; `phash.hamming(a: int, b: int) -> int`; `phash.to_hex(h: int) -> str` (16 hex chars); `phash.from_hex(s: str) -> int`.
  - `fetch.FETCH_LOG_COLUMNS = ["url", "status", "bytes", "sha256", "phash", "ext", "local_path", "src_w", "src_h", "fetched_at"]`
  - `fetch.fetch_urls(urls: Iterable[str], settings: Settings) -> pd.DataFrame` — downloads each URL not already `ok` in `fetch_log.parquet`, writes `photos/<sha256>.<ext>`, rewrites the log, returns the whole log. `status` is `"ok"`, `"http_<code>"`, `"not_image"`, `"zero_bytes"` or `"error"`.
  - `fetch.fetch_pristine(cards: pd.DataFrame, settings: Settings) -> pd.DataFrame` — `pristine/<set_id>/<local_id>.webp` from `image_url_hi`; columns `card_id, local_path, status`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/cardlab/test_phash.py
import cv2
from cardlab.phash import from_hex, hamming, phash64, to_hex
from tests.cardlab.synth import render_card


def test_resized_and_recompressed_copies_stay_close():
    card = render_card(art_seed=1)
    small = cv2.resize(card, None, fx=0.3125, fy=0.3125, interpolation=cv2.INTER_AREA)   # s-l1600 -> s-l500
    ok, buf = cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert hamming(phash64(card), phash64(small)) <= 6
    assert hamming(phash64(card), phash64(cv2.imdecode(buf, cv2.IMREAD_COLOR))) <= 6


def test_different_art_is_far_and_hex_round_trips():
    a, b = phash64(render_card(art_seed=1)), phash64(render_card(art_seed=2))
    assert hamming(a, b) >= 16 and from_hex(to_hex(a)) == a and len(to_hex(a)) == 16
```

```python
# tests/cardlab/test_fetch.py
import cv2, httpx, respx
from cardlab.config import Settings
from cardlab.fetch import FETCH_LOG_COLUMNS, fetch_urls
from tests.cardlab.synth import render_card

JPEG = cv2.imencode(".jpg", render_card(height_px=400))[1].tobytes()
U = "https://i.ebayimg.com/images/g/{}/s-l1600.jpg"


@respx.mock
def test_fetch_keeps_every_url_and_explains_failures(tmp_path):
    respx.get(U.format("ok")).mock(return_value=httpx.Response(200, content=JPEG))
    respx.get(U.format("gone")).mock(return_value=httpx.Response(404))
    respx.get(U.format("html")).mock(return_value=httpx.Response(200, content=b"<html>ended</html>"))
    respx.get(U.format("empty")).mock(return_value=httpx.Response(200, content=b""))
    s = Settings(_env_file=None, data_root=tmp_path)
    log = fetch_urls([U.format(k) for k in ["ok", "gone", "html", "empty"]], s)
    assert list(log.columns) == FETCH_LOG_COLUMNS and len(log) == 4
    by = log.set_index("url").status.to_dict()
    assert by == {U.format("ok"): "ok", U.format("gone"): "http_404", U.format("html"): "not_image", U.format("empty"): "zero_bytes"}
    ok = log[log.status == "ok"].iloc[0]
    assert (s.photos_dir / f"{ok.sha256}.jpg").exists() and len(ok.phash) == 16 and (ok.src_w, ok.src_h) == (286, 400)


@respx.mock
def test_fetch_is_resumable(tmp_path):
    route = respx.get(U.format("ok")).mock(return_value=httpx.Response(200, content=JPEG))
    s = Settings(_env_file=None, data_root=tmp_path)
    fetch_urls([U.format("ok")], s); fetch_urls([U.format("ok")], s)
    assert route.call_count == 1
```

- [ ] **Step 2: Run** → FAIL, import errors.
- [ ] **Step 3: Implement.** `phash64`: grey, resize to 32 × 32 with `INTER_AREA`, `cv2.dct`, take the top-left 8 × 8, threshold at the median of the 63 non-DC coefficients. `fetch_urls`: `httpx.AsyncClient(timeout=30, follow_redirects=True)` with a semaphore of `settings.download_concurrency`, the pattern `cardprep/download.py` uses; decode with `cv2.imdecode` to validate and to read `src_w, src_h`; `ext` from the decoded format (`jpg`, `webp`, `png`); every write goes through `settings.guard_write`. CLI `cardlab fetch`: `read_b` URLs (non-null, unique) then `fetch_pristine(scope_cards(read_cards(...)))`, then prints counts by status.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Run M0 on the real data**

Run: `.venv/bin/cardlab fetch` → expect a status table over 2,739 URLs and 93 pristine assets. Record the counts; a second run must report 0 new downloads for the `ok` rows.

- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): stage 0 fetch with perceptual hashes"`.

---

### Task 5: Ingest (stage 1)

**Files:**
- Create: `cardlab/ingest.py`, `tests/cardlab/test_ingest.py`
- Modify: `cardlab/cli.py` (add `ingest`)

**Interfaces:**
- Consumes: `sources.read_b`, `fetch.FETCH_LOG_COLUMNS`, `labels.label_rank`, `labels.grade_bucket`.
- Produces:
  - `ingest.seed_holder(title: str | None, grader: str | None) -> str` — `"slab"` when `grader` is set; else `"toploader"` for `top ?loader`; else `"sleeve"` for `sleeve`; else `"unknown"`.
  - `ingest.build_corpus(candidates: pd.DataFrame, fetch_log: pd.DataFrame) -> pd.DataFrame` — one row per candidate, columns: `photo_id` (`"<source>:<item_id>:<position>"`), every `CANDIDATE_COLUMNS` field, `local_path, sha256, phash, duplicate_of, bytes, src_w, src_h, holder_seed, is_slab, grade_bucket, psa_grade, psa_verified, label_source_rank, ingest_ok, ingest_reason`.
  - `ingest.run(settings: Settings) -> Path` — writes `corpus.parquet`.

Rules: `ingest_reason` is `"no_url"` for a null URL, otherwise the fetch status when it is not `"ok"`. Among rows sharing a `sha256`, the first in (`source`, `item_id`) order keeps `duplicate_of = None` and the rest point at its `photo_id`. `psa_verified` is `False` for every row in slice 1; `psa_grade` is `None`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_ingest.py
import pandas as pd
from cardlab.fetch import FETCH_LOG_COLUMNS
from cardlab.ingest import build_corpus, seed_holder
from cardlab.sources import read_b


def _log(rows):
    return pd.DataFrame([dict(zip(FETCH_LOG_COLUMNS, r)) for r in rows], columns=FETCH_LOG_COLUMNS)


def test_corpus_keeps_every_candidate_and_flags_failures(silver_dir):
    cands = read_b(silver_dir)
    u = cands.url.dropna().tolist()
    log = _log([
        (u[0], "ok", 100, "sha-a", "0" * 16, "jpg", "photos/sha-a.jpg", 1200, 1600, "t"),
        (u[1], "ok", 100, "sha-a", "0" * 16, "webp", "photos/sha-a.webp", 1200, 1600, "t"),   # same bytes
        (u[2], "http_404", 0, None, None, None, None, None, None, "t"),
    ])
    c = build_corpus(cands, log)
    assert len(c) == len(cands) == 4
    assert c.photo_id.tolist()[0] == "soldcomps_listing:366749903594:0"
    assert c.ingest_ok.tolist() == [True, True, False, False]
    assert c.ingest_reason.tolist()[2:] == ["http_404", "no_url"]
    assert c.duplicate_of.tolist()[:2] == [None, "soldcomps_listing:366749903594:0"]
    graded = c[c.item_id == "366749903595"].iloc[0]
    assert (graded.holder_seed, graded.is_slab, graded.grade_bucket, graded.label_source_rank) == ("slab", True, "psa_10", 1)
    assert not c.psa_verified.any()


def test_seed_holder():
    assert seed_holder("Miraidon ex in top loader", None) == "toploader"
    assert seed_holder("Miraidon ex sleeved", None) == "sleeve"
    assert seed_holder("Miraidon ex", "PSA") == "slab" and seed_holder("Miraidon ex", None) == "unknown"
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** CLI `cardlab ingest` calls `ingest.run`, which also concatenates `collect.read_ebay_raw` rows once Task 14 exists (guard with `settings.raw_ebay_dir.exists()`). **Step 4: Run** → PASS.
- [ ] **Step 5: Run on the real data** — `.venv/bin/cardlab ingest` → 2,767 rows (1,575 + 1,192); print `ingest_ok` counts and duplicate count.
- [ ] **Step 6: Commit** — `git commit -am "feat(cardlab): stage 1 ingest"` after `git add`.

---

### Task 6: Geometry helpers and the pristine reference

**Files:**
- Create: `cardlab/geometry.py`, `cardlab/pristine.py`, `tests/cardlab/test_geometry.py`, `tests/cardlab/test_pristine.py`

**Interfaces:**
- Produces:
  - `geometry.CARD_W_MM = 63.0`, `geometry.CARD_H_MM = 88.0`
  - `geometry.order_quad(pts: np.ndarray) -> np.ndarray` — 4 × 2, ordered TL, TR, BR, BL by image position.
  - `geometry.QuadMetrics(aspect_error: float, max_angle_err_deg: float, area_ratio: float, convex: bool)`; `geometry.quad_metrics(quad: np.ndarray, image_shape: tuple) -> QuadMetrics` — `aspect_error = |w/h − 0.715882| / 0.715882` with `w, h` the mean opposite side lengths.
  - `geometry.native_size(quad) -> tuple[int, int]` — `h = floor(mean of the two long sides + 0.01)`, `w = round(h * 0.715882)`.
  - `geometry.warp_matrix(quad, size: tuple[int, int], margin_px: int = 0) -> np.ndarray` (3 × 3, source → warp); `geometry.warp(img, m, size) -> np.ndarray`.
  - `geometry.px_per_mm(quad) -> float` — `sqrt(area_px) / sqrt(63 * 88)`.
  - `pristine.PristineRef(canon_bgr: np.ndarray, frame_frac: tuple[float, float, float, float] | None, border_kind: str, border_lab: tuple[float, float, float] | None, corner_radius_mm: float)` — `frame_frac` is L, R, T, B: the distance from the card edge to the printed frame, L and R as a fraction of card width, T and B of card height.
  - `pristine.load_pristine(path: Path) -> PristineRef`; `pristine.from_image(asset_bgr: np.ndarray) -> PristineRef`.
  - `pristine.BACK_BAND_FRAC = 0.025`

- [ ] **Step 1: Write the failing tests**

```python
# tests/cardlab/test_geometry.py
import numpy as np
from cardlab.geometry import native_size, order_quad, px_per_mm, quad_metrics, warp, warp_matrix
from tests.cardlab.synth import place, render_card


def test_metrics_of_a_true_card():
    s = place(render_card())
    m = quad_metrics(s.quad, s.image.shape)
    assert m.convex and m.aspect_error < 0.002 and m.max_angle_err_deg < 0.5
    assert abs(px_per_mm(s.quad) - 14.0) < 0.05 and native_size(s.quad) == (882, 1232)


def test_order_quad_and_warp_recover_the_card():
    card = render_card()
    s = place(card, angle_deg=12.0)
    q = order_quad(s.quad[[2, 0, 3, 1]])
    out = warp(s.image, warp_matrix(q, (882, 1232)), (882, 1232))
    assert out.shape[:2] == (1232, 882) and np.abs(out.astype(int) - card.astype(int)).mean() < 6
```

```python
# tests/cardlab/test_pristine.py
from cardlab.pristine import from_image
from tests.cardlab.synth import render_card, to_asset


def test_frame_position_and_plain_border():
    ref = from_image(to_asset(render_card(borders_mm=(3.0, 3.0, 3.0, 3.0))))
    assert ref.canon_bgr.shape[:2] == (1430, 1024) and ref.border_kind == "plain"
    l, r, t, b = ref.frame_frac
    assert abs(l - 3 / 63) < 0.005 and abs(r - 3 / 63) < 0.005 and abs(t - 3 / 88) < 0.005 and abs(b - 3 / 88) < 0.005


def test_full_art_has_no_frame_and_foil_is_flagged():
    assert from_image(to_asset(render_card(full_art=True))).border_kind == "none"
    assert from_image(to_asset(render_card(full_art=True))).frame_frac is None
    assert from_image(to_asset(render_card(foil_border=True))).border_kind == "foil"
```

- [ ] **Step 2: Run** → FAIL. 
- [ ] **Step 3: Implement.** `from_image`: resize the asset to 1024 × 1430 (this corrects the 0.7273 asset aspect) after trimming a 1 px outline; border colour = median LAB of the outer 1.5 % strip per side; walking inward along each side's middle 60 %, the frame edge is the first position where ΔE from the border colour exceeds 12 for 3 consecutive pixels; no such edge within 12 % of the side on any side → `border_kind = "none"`, `frame_frac = None`; otherwise `"foil"` when the standard deviation of L inside the band exceeds 10, else `"plain"`. `corner_radius_mm = 3.0`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Sanity-check the real assets** — in a Python shell, load all 93 pristine files and print the count of each `border_kind`. This is the first real answer to how many cards have a measurable frame (spec P2); report it to the user.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): geometry helpers and pristine reference"`.

---

### Task 7: Registration — find the card quad

**Files:**
- Create: `cardlab/register.py`, `tests/cardlab/test_register_quad.py`

**Interfaces:**
- Consumes: `cardprep.crop.foreground_mask(img, work_size=512, color_tol=18, min_component_frac=0.01) -> (mask, scale)`, `geometry.*`, `Settings`.
- Produces:
  - `register.find_card_quad(img: np.ndarray, settings: Settings) -> tuple[np.ndarray | None, float, float, str | None]` — `(quad in source pixels ordered TL, TR, BR, BL by image position, line_residual_px, mask_iou, reason)`. `reason` is `None` on success, else one of `"no_foreground"`, `"multi_card"`, `"not_convex"`, `"angle"`, `"area"`, `"aspect"`.
  - `register.quality(line_residual_px: float, m: QuadMetrics, mask_iou: float) -> float` — `clip(1 − (0.4·residual/3.0 + 0.3·aspect_error/0.08 + 0.2·max_angle_err/8.0 + 0.1·(1 − mask_iou)), 0, 1)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_register_quad.py
import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.geometry import order_quad, quad_metrics
from cardlab.register import find_card_quad, quality
from tests.cardlab.synth import place, render_card, two_cards

S = Settings(_env_file=None)


@pytest.mark.parametrize("angle,tilt", [(0.0, 0.0), (7.0, 0.0), (-11.0, 0.04)])
def test_corners_are_found_to_subpixel_scale(angle, tilt):
    scene = place(render_card(), angle_deg=angle, tilt=tilt)
    quad, residual, iou, reason = find_card_quad(scene.image, S)
    assert reason is None
    assert np.abs(quad - order_quad(scene.quad)).max() <= 1.5
    assert quality(residual, quad_metrics(quad, scene.image.shape), iou) >= 0.8


def test_two_cards_are_refused_not_guessed():
    quad, _, _, reason = find_card_quad(two_cards(), S)
    assert quad is None and reason == "multi_card"


def test_blank_image_has_no_foreground():
    quad, _, _, reason = find_card_quad(np.full((800, 800, 3), 200, np.uint8), S)
    assert quad is None and reason == "no_foreground"
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement `find_card_quad`.**
  1. Coarse: `foreground_mask` → connected components. If two or more components each cover at least 40 % of the largest one's area and are card-shaped (bounding aspect within 25 % of 0.7159 either way round), return `"multi_card"`. Otherwise `cv2.minAreaRect` of the largest component, scaled back to source pixels.
  2. Refine, per side: in a band ± 2 % of the card's long side around the coarse side, sample the gradient magnitude along 200 evenly spaced normals, take each normal's strongest step with parabolic subpixel interpolation, fit a line with RANSAC (inlier tolerance 1.0 px); `line_residual_px` is the mean inlier residual over the four sides. Intersect adjacent lines for the corners.
  3. Validate against `Settings` (`aspect_tol`, `angle_tol_deg`, `area_ratio_min/max`) and return the first failing reason.
  4. `mask_iou` = IoU of the filled quad and the foreground component, at mask resolution.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): find the card quad with line-fit corners"`.

---

### Task 8: Registration — holders, orientation, back, identity

**Files:**
- Modify: `cardlab/register.py`
- Create: `tests/cardlab/test_register_photo.py`

**Interfaces:**
- Consumes: `find_card_quad`, `quality`, `PristineRef`, `geometry.*`.
- Produces:
  - `register.Registration` dataclass: `quad: np.ndarray | None` (the card's own TL, TR, BR, BL), `native_w: int | None`, `native_h: int | None`, `warp: np.ndarray | None`, `orientation: int | None` (0 or 180, `None` when undecided), `holder: str`, `is_back: bool | None`, `identity_score: float | None`, `aspect_error: float | None`, `register_quality: float`, `register_reason: str | None`.
  - `register.find_inner_quad(img, outer: np.ndarray, settings) -> tuple[np.ndarray | None, str]` — holder is `"sleeve"` (mean inset ≤ 3 mm), `"toploader"` (3–10 mm), `"slab"` (> 10 mm, or top inset more than twice the bottom inset), `"none"` when no inner quad exists and the outer quad is card-shaped.
  - `register.detect_back(canon_bgr: np.ndarray) -> bool | None`
  - `register.orient(canon_bgr, pristine: PristineRef | None) -> tuple[int | None, float]`
  - `register.identity_score(canon_bgr, pristine: PristineRef) -> float`
  - `register.register_photo(img: np.ndarray, pristine: PristineRef | None, holder_hint: str, settings: Settings) -> Registration`

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_register_photo.py
import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.geometry import warp
from cardlab.pristine import from_image
from cardlab.register import register_photo
from tests.cardlab.synth import place, render_card, to_asset

S = Settings(_env_file=None)
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


@pytest.mark.parametrize("holder", ["sleeve", "toploader", "slab"])
def test_the_card_inside_a_holder_is_registered_not_the_holder(holder):
    scene = place(CARD, angle_deg=4.0, holder=holder)
    r = register_photo(scene.image, REF, "unknown", S)
    assert r.register_reason is None and r.holder == holder
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_bare_card_is_holder_none():
    r = register_photo(place(CARD).image, REF, "unknown", S)
    assert r.holder == "none" and r.register_quality >= 0.8 and r.identity_score >= 0.6


@pytest.mark.parametrize("angle", [90.0, 180.0, 270.0])
def test_rotated_photos_end_up_the_right_way_up(angle):
    scene = place(CARD, angle_deg=angle)
    r = register_photo(scene.image, REF, "unknown", S)
    assert r.orientation is not None and np.abs(r.quad - scene.quad).max() <= 2.0
    upright = warp(scene.image, r.warp, (r.native_w, r.native_h))
    assert np.abs(upright.astype(int) - CARD.astype(int)).mean() < 8


def test_holder_without_a_visible_card_is_not_measured():
    blank = np.zeros_like(CARD); blank[:] = (60, 90, 60)                      # same colour as the scene: invisible
    scene = place(blank, bg_bgr=(60, 90, 60), holder="toploader")
    r = register_photo(scene.image, None, "toploader", S)
    assert r.quad is None and r.register_reason == "holder_no_inner_quad" and r.register_quality == 0.0


def test_back_is_detected_and_has_no_identity():
    r = register_photo(place(render_card(back=True)).image, REF, "unknown", S)
    assert r.is_back is True and r.identity_score is None


def test_never_upscaled():
    scene = place(render_card(height_px=700), canvas=(1200, 1200))
    r = register_photo(scene.image, None, "unknown", S)
    assert r.native_h <= 702 and r.native_w <= 503          # within the corner tolerance, never a resample upward
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  - `find_inner_quad`: inside the outer quad, look for a second rectangular edge loop whose aspect error is under 4 % and whose sides sit 1–40 mm inside the outer ones (mm from the outer quad's scale, assuming the outer is the nominal holder size for its aspect); refine it with the Task 7 line fit. When `holder_hint` or the outer aspect says holder (outer aspect error > 3 %) and no inner quad is found, the caller sets `"holder_no_inner_quad"`.
  - `detect_back`: on the 1024 × 1430 analysis warp, take the outer 2.5 % band on each side; return `True` when all four bands have median OpenCV-LAB `b ≤ 108` and chroma ≥ 25, `False` when none do, `None` otherwise.
  - `orient`: resize the analysis warp and its 180° rotation to 64 × 90 and compare each to the pristine at the same size with `skimage.metrics.structural_similarity` (grey). Return the better rotation and the margin; margin < 0.05 or no pristine → `(None, margin)`. A landscape quad is first rotated so its long side is vertical.
  - `identity_score`: mean of that SSIM (rescaled to 0–1) and `1 −` the normalised LAB-histogram distance (8 bins per channel, Bhattacharyya). `None` for backs.
  - `register_photo` order: quad → inner quad → analysis warp → back test → orientation → reorder `quad` so index 0 is the card's own top-left → native size and `warp` → identity → `register_quality` (0.0 whenever `register_reason` is set).
- [ ] **Step 4: Run** → PASS, and `tests/cardlab/test_register_quad.py` still PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): holders, orientation, back and identity in registration"`.

---

### Task 9: Measurement (stage 3)

**Files:**
- Create: `cardlab/measure.py`, `tests/cardlab/test_measure.py`

**Interfaces:**
- Consumes: `Registration`, `PristineRef`, `geometry.px_per_mm`, `pristine.BACK_BAND_FRAC`.
- Produces:
  - `measure.Measurement` dataclass: `px_per_mm: float`, `centering_lr: float | None`, `centering_tb: float | None`, `centering_measurable: bool`, `centering_reason: str | None` (`"no_frame"`, `"frame_occluded"`, `"low_resolution"`, `"is_back"`), `borders_mm: tuple[float, float, float, float] | None`, `silhouette_dev_mm: float`, `border_kind: str`, `whitening: dict[str, float] | None` (keys `"l", "r", "t", "b"`), `color_cast: float | None`, and two in-memory fields that are never written to Parquet: `whitening_mask: np.ndarray | None` (bool, native warp) and `outline_dev: np.ndarray` (N × 3: native x, native y, deviation in mm).
  - `measure.measure_photo(img: np.ndarray, reg: Registration, pristine: PristineRef | None, settings: Settings) -> Measurement`
  - `measure.precision_check(n: int = 50, seed: int = 0) -> dict` — keys `"n"`, `"mean_abs_err"`, `"p95_abs_err"`; renders `n` random scenes with `cardlab.synth` (borders 1.5–4.5 mm, angle ± 12°, tilt 0–0.04) and compares `centering_lr` to truth.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_measure.py
import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.measure import measure_photo, precision_check
from cardlab.pristine import from_image
from cardlab.register import register_photo
from tests.cardlab.synth import nick_corner, place, render_card, to_asset, whiten_edge

S = Settings(_env_file=None)
REF = from_image(to_asset(render_card()))                      # nominal 3 mm borders


def _measure(card, ref=REF, **kw):
    scene = place(card, **kw)
    return measure_photo(scene.image, register_photo(scene.image, ref, "unknown", S), ref, S)


@pytest.mark.parametrize("l,r", [(3.0, 3.0), (2.5, 3.5), (4.5, 1.5)])       # 50/50, 42/58, 75/25
def test_centering_matches_truth_within_half_a_percent(l, r):
    m = _measure(render_card(borders_mm=(l, r, 3.0, 3.0)), angle_deg=5.0)
    assert m.centering_measurable and abs(m.centering_lr - l / (l + r)) <= 0.005
    assert abs(m.centering_tb - 0.5) <= 0.005 and abs(m.px_per_mm - 14.0) < 0.1


def test_precision_check_meets_the_design_target():
    out = precision_check(n=20, seed=0)
    assert out["n"] == 20 and out["mean_abs_err"] <= 0.005


def test_no_frame_means_no_number():
    full = render_card(full_art=True)
    m = _measure(full, ref=from_image(to_asset(full)))
    assert (m.centering_measurable, m.centering_lr, m.centering_reason) == (False, None, "no_frame")
    assert _measure(render_card(), ref=None).centering_reason == "no_frame"


def test_silhouette_sees_a_nicked_corner():
    assert _measure(render_card()).silhouette_dev_mm < 0.3
    assert 1.0 <= _measure(nick_corner(render_card(), "tl", 1.5)).silhouette_dev_mm <= 2.0


def test_whitening_is_per_side_and_skips_foil():
    m = _measure(whiten_edge(render_card(), "l", 0.3))
    assert m.whitening["l"] >= 0.2 and max(m.whitening[k] for k in "rtb") <= 0.05
    foil = render_card(foil_border=True)
    f = _measure(foil, ref=from_image(to_asset(foil)))
    assert f.border_kind == "foil" and f.whitening is None and f.color_cast is None
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** on the native warp with a 4 % margin (`geometry.warp_matrix(..., margin_px=round(0.04 * native_h))`).
  - **Centering** (spec §8.1): for each side, a search band centred on the pristine frame position, ± 60 % of the nominal border width; along each of up to 400 scanlines find the strongest LAB step with parabolic subpixel refinement; fit a degree-2 polynomial with RANSAC and take its mean offset from the card edge; `centering_lr = L / (L + R)`, `centering_tb = T / (T + B)`. Fewer than 60 % inlier scanlines on any side → `"frame_occluded"`. `px_per_mm < 8` → `"low_resolution"`. Backs → `"is_back"`.
  - **Silhouette** (§8.2): the foreground outline inside the margin warp against an ideal rounded rectangle with the pristine corner radius; `silhouette_dev_mm` is the largest absolute deviation after a 5-sample median filter along the contour, which ignores single-pixel noise but keeps a small nick.
  - **Whitening** (§8.3): the band between the card edge and the frame (the outer 2.5 % on a back); per side, the fraction of band pixels with `L > median + 3·MAD` and chroma `< median − 3·MAD`. `border_kind != "plain"` → `None`.
  - **Colour cast** (§8.4): ΔE between the band's median LAB and `pristine.border_lab`, plain borders only.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): stage 3 measurement"`.

---

### Task 10: Regions, quality, gradability (stage 4)

**Files:**
- Create: `cardlab/regions.py`, `tests/cardlab/test_regions.py`

**Interfaces:**
- Consumes: `Registration`, `Measurement`, `geometry.warp_matrix`.
- Produces:
  - `regions.REGION_NAMES = ["corner_tl", "corner_tr", "corner_bl", "corner_br", "edge_t", "edge_l", "edge_r", "edge_b", "surface_art"]`
  - `regions.RegionTile(name: str, canonical_box: tuple[float, float, float, float], native_box: tuple[int, int, int, int], px: int, image: np.ndarray, mask: np.ndarray)` — boxes are `x0, y0, x1, y1`; canonical in card fractions (may be negative), native in native-warp pixels; `px` is the short side.
  - `regions.cut_regions(img: np.ndarray, reg: Registration, settings: Settings) -> list[RegionTile]` — corner: a square of side `0.14 × native_h` centred on the corner; edge: the full side × a band `0.06 × native_h` wide centred on the edge; `surface_art`: the central 60 % × 60 %.
  - `regions.tile_row(tile: RegionTile, meas: Measurement) -> dict` — keys `tile_name, canonical_box, native_box, px, sharpness, glare_frac, whitening_frac, outline_dev_mm`.
  - `regions.SharpnessRefs(version: str, by_card_tile: dict[str, float], by_tile: dict[str, float])` with `lookup(card_id: str | None, tile_name: str) -> float`, `to_json() -> str`, `from_json(s: str)`; keys of `by_card_tile` are `"<card_id>|<tile_name>"`.
  - `regions.build_sharpness_refs(tiles: pd.DataFrame, version: str) -> SharpnessRefs` — medians; a `(card_id, tile)` pair with fewer than 10 rows falls back to the tile-wide median.
  - `regions.region_gradable(row: dict, register_quality: float, px_per_mm: float, card_id: str | None, refs: SharpnessRefs, settings: Settings) -> tuple[bool, str | None]` — reasons, checked in this order: `"register"`, `"resolution"`, `"region_px"`, `"blur"`, `"glare <n>%"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_regions.py
import cv2
import numpy as np
from cardlab.config import Settings
from cardlab.measure import measure_photo
from cardlab.pristine import from_image
from cardlab.regions import REGION_NAMES, SharpnessRefs, cut_regions, region_gradable, tile_row
from cardlab.register import register_photo
from tests.cardlab.synth import add_glare, place, render_card, to_asset, whiten_edge

S = Settings(_env_file=None)
REF = from_image(to_asset(render_card()))
REFS = SharpnessRefs("t", {}, {n: 1e-6 for n in REGION_NAMES})          # blur test always passes unless a test raises it


def _rows(image):
    reg = register_photo(image, REF, "unknown", S)
    meas = measure_photo(image, reg, REF, S)
    return reg, meas, {t.name: (t, tile_row(t, meas)) for t in cut_regions(image, reg, S)}


def test_nine_regions_at_native_size_with_masks():
    reg, _, rows = _rows(place(render_card(height_px=1232)).image)
    assert list(rows) == REGION_NAMES
    corner, _ = rows["corner_tl"]
    assert abs(corner.px - 172) <= 2 and corner.image.shape[:2] == corner.mask.shape
    assert 0.2 < corner.mask.mean() < 0.35                     # about a quarter of a corner tile is card
    edge, _ = rows["edge_t"]
    assert abs(edge.px - 74) <= 2 and abs(edge.image.shape[1] - 882) <= 2


def test_region_measurements_follow_the_defect():
    _, _, rows = _rows(place(whiten_edge(render_card(), "l", 0.3)).image)
    assert rows["edge_l"][1]["whitening_frac"] >= 0.2 and rows["edge_r"][1]["whitening_frac"] <= 0.05
    assert rows["surface_art"][1]["whitening_frac"] is None


def test_gradability_reasons():
    reg, meas, rows = _rows(place(render_card(height_px=1232)).image)
    ok = lambda name, **kw: region_gradable(rows[name][1], kw.get("q", reg.register_quality), kw.get("ppm", meas.px_per_mm), "sv01-253", REFS, S)
    assert ok("corner_tl") == (True, None)
    assert ok("corner_tl", q=0.5) == (False, "register")
    assert ok("corner_tl", ppm=6.0) == (False, "resolution")


def test_small_card_loses_its_edges_first():
    scene = place(render_card(height_px=720), canvas=(1200, 1200))             # 8.2 px/mm; edge band 43 px
    reg, meas, rows = _rows(scene.image)
    assert region_gradable(rows["edge_t"][1], reg.register_quality, meas.px_per_mm, None, REFS, S) == (False, "region_px")
    assert region_gradable(rows["corner_tl"][1], reg.register_quality, meas.px_per_mm, None, REFS, S)[0] is True


def test_glare_and_blur_are_per_region():
    scene = place(render_card())
    x0, y0 = scene.quad[0].astype(int)
    glared = add_glare(scene.image, (x0 + 180, y0 + 250, x0 + 700, y0 + 1000))    # covers most of surface_art
    reg, meas, rows = _rows(glared)
    g, reason = region_gradable(rows["surface_art"][1], reg.register_quality, meas.px_per_mm, None, REFS, S)
    assert g is False and reason.startswith("glare ")
    assert region_gradable(rows["corner_tl"][1], reg.register_quality, meas.px_per_mm, None, REFS, S)[0] is True
    reg, meas, rows = _rows(cv2.GaussianBlur(scene.image, (0, 0), 4))
    sharp_refs = SharpnessRefs("t", {}, {n: 10_000.0 for n in REGION_NAMES})
    assert region_gradable(rows["corner_tl"][1], reg.register_quality, meas.px_per_mm, None, sharp_refs, S) == (False, "blur")
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Crop each region straight from the source with one perspective warp into the region's native-size canvas (no intermediate upscaling). The mask is the rounded-rectangle card silhouette in that canvas. `sharpness`: Laplacian variance of the grey tile after downscaling so its long side is at most 256. `glare_frac`: share of masked pixels with OpenCV-LAB `L > 250` and local chroma standard deviation (5 × 5) below 4. `whitening_frac`: mean of `meas.whitening_mask` over the tile's border-band pixels, `None` for `surface_art` or when the mask is `None`. `outline_dev_mm`: the largest `meas.outline_dev` deviation inside the tile, `None` for `surface_art`. `region_gradable` thresholds come from `Settings`; the blur test is `sharpness < sharpness_min_rel * refs.lookup(card_id, tile_name)`; the glare reason is `f"glare {round(100 * glare_frac)}%"`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): stage 4 regions, quality and gradability"`.

---

### Task 11: Anomaly scores and the batch pipeline (stages 2–5 end to end)

**Files:**
- Create: `cardlab/anomaly.py`, `cardlab/pipeline.py`, `tests/cardlab/test_anomaly.py`, `tests/cardlab/test_pipeline.py`
- Modify: `cardlab/cli.py` (add `process`)

**Interfaces:**
- Consumes: `register_photo`, `measure_photo`, `cut_regions`, `tile_row`, `build_sharpness_refs`, `region_gradable`, `pristine.load_pristine`.
- Produces:
  - `anomaly.WHITEN_FULL = 0.25`, `anomaly.SILHOUETTE_FULL_MM = 2.0`
  - `anomaly.score_tiles(tiles: pd.DataFrame) -> pd.DataFrame` — input columns `photo_id, tile_name, gradable, whitening_frac, outline_dev_mm`; adds `anomaly_border = clip((whitening_frac − photo_min) / 0.25, 0, 1)` where `photo_min` is the smallest `whitening_frac` among that photo's gradable corner and edge tiles, and `anomaly_silhouette = clip(outline_dev_mm / 2.0, 0, 1)`. Both are `None` when the tile is not gradable or the raw value is `None`.
  - `pipeline.PhotoResult(reg: Registration, meas: Measurement | None, tiles: list[dict])`
  - `pipeline.process_photo(img: np.ndarray, pristine: PristineRef | None, holder_hint: str, settings: Settings) -> PhotoResult` — `meas` is `None` and `tiles` empty when registration failed.
  - `pipeline.photo_columns(result: PhotoResult) -> dict` — the stage 2 and 3 columns for one photo: `quad_xy` (8 floats), `warp_matrix` (9 floats), `native_w`, `native_h`, `orientation`, `holder`, `is_back`, `identity_score`, `aspect_error`, `register_quality`, `register_reason`, `px_per_mm`, `centering_lr`, `centering_tb`, `centering_measurable`, `centering_reason`, `silhouette_dev_mm`, `border_kind`, `color_cast`.
  - `pipeline.run(settings: Settings) -> dict[str, Path]` — reads `corpus.parquet`; writes `registered.parquet` and `measured.parquet` (corpus rows plus the columns above, split by stage), `tiles.parquet` (one row per photo and region, with `gradable`, `gradable_reason`), `scores.parquet` (tiles plus the two anomaly columns), `sharpness_refs.json`; adds photo-level `sharpness` (median over tiles), `glare_frac` (maximum), `gradable` (any region), `gradable_reason` (the most common region reason, `None` when gradable) to `measured.parquet`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/cardlab/test_anomaly.py
import pandas as pd
from cardlab.anomaly import score_tiles


def test_scores_are_normalised_within_the_photo():
    t = pd.DataFrame({
        "photo_id": ["p"] * 4, "tile_name": ["edge_l", "edge_r", "corner_tl", "surface_art"],
        "gradable": [True, True, False, True],
        "whitening_frac": [0.30, 0.05, 0.50, None], "outline_dev_mm": [0.2, 0.0, 3.0, None]})
    out = score_tiles(t).set_index("tile_name")
    assert out.loc["edge_l", "anomaly_border"] == 1.0 and out.loc["edge_r", "anomaly_border"] == 0.0
    assert abs(out.loc["edge_l", "anomaly_silhouette"] - 0.1) < 1e-9
    assert pd.isna(out.loc["corner_tl", "anomaly_border"]) and pd.isna(out.loc["surface_art", "anomaly_silhouette"])
```

```python
# tests/cardlab/test_pipeline.py
import cv2
import pandas as pd
from cardlab.config import Settings
from cardlab.pipeline import process_photo, run
from cardlab.pristine import from_image
from tests.cardlab.synth import place, render_card, to_asset, two_cards

S0 = Settings(_env_file=None)


def test_process_photo_runs_all_stages_and_survives_failure():
    ok = process_photo(place(render_card()).image, from_image(to_asset(render_card())), "unknown", S0)
    assert ok.reg.register_reason is None and len(ok.tiles) == 9 and ok.meas.centering_measurable
    bad = process_photo(two_cards(), None, "unknown", S0)
    assert bad.reg.register_reason == "multi_card" and bad.meas is None and bad.tiles == []


def test_batch_keeps_every_row(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    s.photos_dir.mkdir(parents=True); (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.photos_dir / "a.png"), place(render_card()).image)
    cv2.imwrite(str(s.photos_dir / "b.png"), two_cards())
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    pd.DataFrame({
        "photo_id": ["x:1:0", "x:2:0", "x:3:0"], "card_id": ["sv01-253"] * 3, "card_set_id": ["sv01"] * 3,
        "card_local_id": ["253"] * 3, "holder_seed": ["unknown"] * 3,
        "local_path": [str(s.photos_dir / "a.png"), str(s.photos_dir / "b.png"), None],
        "ingest_ok": [True, True, False]}).to_parquet(s.corpus_path)
    out = run(s)
    measured, tiles, scores = (pd.read_parquet(out[k]) for k in ["measured", "tiles", "scores"])
    assert len(measured) == 3 and measured.gradable.tolist() == [True, False, False]
    assert measured.register_reason.tolist()[1] == "multi_card"
    assert len(tiles) == 9 and {"anomaly_border", "anomaly_silhouette"} <= set(scores.columns)
    assert s.sharpness_refs_path.exists()
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `run` makes two passes over tiles: first compute every tile row, then `build_sharpness_refs(tiles, version=<UTC date>)`, then apply `region_gradable`. Pristine references are loaded once per `card_id` and cached. Rows with `ingest_ok = False` or a `duplicate_of` are carried through unprocessed; a corpus without a `duplicate_of` column is treated as having none. Process photos with a `ProcessPoolExecutor`. CLI `cardlab process`.
- [ ] **Step 4: Run** → PASS, then the whole suite: `.venv/bin/pytest` PASS.
- [ ] **Step 5: Run on the real photos** — `.venv/bin/cardlab process`. Print: share of fetched single photos with `register_quality ≥ 0.6` (spec M2 wants ≥ 80 %; **below 60 % stop and report**, spec §19), counts by `holder` and by `register_reason`, share with measurable centering, share of photos gradable.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): anomaly scores and the stage 2-5 batch pipeline"`.

---

### Task 12: Dataset (stage 6)

**Files:**
- Create: `cardlab/dataset.py`, `tests/cardlab/test_dataset.py`
- Modify: `cardlab/cli.py` (add `dataset`)

**Interfaces:**
- Consumes: `phash.from_hex`, `phash.hamming`, `labels.target_interval`, `labels.label_rank`, the Parquet files of Tasks 5 and 11.
- Produces:
  - `dataset.physical_groups(corpus: pd.DataFrame, max_hamming: int = 6) -> pd.Series` — a group label per row; rows are joined when they share `item_group`, `sha256`, a non-null `psa_cert`, or (within the same `card_id`) have perceptual hashes within `max_hamming`.
  - `dataset.split_by_card(card_ids: list[str], k: int = 5, seed: int = 0) -> dict[str, int]` — card → fold, folds as equal as possible; raises `ValueError` when there are fewer than `k` cards.
  - `dataset.find_leaks(manifest: pd.DataFrame) -> pd.DataFrame` — rows of `(kind, key, folds)` for every `group`, `sha256` or `phash_cluster` present in more than one fold; empty means pass.
  - `dataset.build_labels(corpus: pd.DataFrame) -> pd.DataFrame` — columns `photo_id, item_group, tile_name, label_type, value, value_lo, value_hi, grade_source, label_source_rank, annotator, labelled_at, seconds_spent, triaged`; `label_type` is `"psa_grade"`, `"other_grade"` or `"raw_condition"`.
  - `dataset.build_manifest(measured, scores, labels, groups, folds) -> pd.DataFrame` — one row per (photo, tile) with the photo columns, the tile columns, `group`, `fold`, `label_lo`, `label_hi`, `label_source_rank`.
  - `dataset.run(settings: Settings) -> dict[str, Path]` — writes `dataset/manifest.parquet`, `dataset/labels.parquet`, `dataset/splits.json` (`{"by_card": {card_id: fold}}`).

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_dataset.py
import pandas as pd
import pytest
from cardlab.dataset import build_labels, find_leaks, physical_groups, split_by_card


def _corpus():
    return pd.DataFrame({
        "photo_id": ["a", "b", "c", "d", "e"],
        "item_group": ["1", "1", "2", "3", "4"],                 # a,b: same listing
        "sha256": ["s1", "s2", "s3", "s3", "s5"],                # c,d: same bytes
        "phash": ["0000000000000000", "ffffffffffffffff", "00000000000000f0", "00000000000000f0", "0000000000000003"],
        "psa_cert": [None, None, None, None, None],
        "card_id": ["sv01-253"] * 5})                            # e is within 2 bits of a


def test_groups_join_listing_bytes_and_near_duplicates():
    g = physical_groups(_corpus(), max_hamming=6)
    assert g[0] == g[1] == g[4] and g[2] == g[3] and g[0] != g[2]


def test_same_cert_is_one_card():
    c = _corpus(); c["phash"] = [f"{i:016x}" for i in [0, 2**63, 2**40, 2**20, 2**50 + 2**30 + 2**10 + 2**5 + 2**3 + 2**2 + 2 + 2**60]]
    c["sha256"] = list("vwxyz"); c["item_group"] = list("12345"); c.loc[[0, 3], "psa_cert"] = "12345678"
    g = physical_groups(c)
    assert g[0] == g[3] and len(set(g)) == 4


def test_split_puts_each_card_in_one_fold():
    folds = split_by_card([f"sv01-{i:03d}" for i in range(30)], k=5, seed=0)
    assert sorted(set(folds.values())) == [0, 1, 2, 3, 4] and all(list(folds.values()).count(f) == 6 for f in range(5))
    with pytest.raises(ValueError):
        split_by_card(["a", "b"], k=5)


def test_leaks_are_reported():
    m = pd.DataFrame({"group": ["g1", "g1", "g2"], "sha256": ["s1", "s2", "s3"], "phash_cluster": [0, 1, 2], "fold": [0, 1, 1]})
    leaks = find_leaks(m)
    assert leaks.kind.tolist() == ["group"] and leaks.key.tolist() == ["g1"]
    assert find_leaks(m.assign(fold=[0, 0, 1])).empty


def test_labels_carry_their_source():
    c = pd.DataFrame({"photo_id": ["a", "b", "c"], "item_group": ["1", "2", "3"], "grader": ["PSA", "CGC", None],
                      "grade_raw": [9.0, 9.5, None], "raw_condition": [None, None, "Lightly Played (Excellent)"],
                      "grade_source": ["title", "title", "descriptor"], "label_source_rank": [1, 1, 1]})
    lab = build_labels(c).set_index("photo_id")
    assert lab.label_type.to_dict() == {"a": "psa_grade", "b": "other_grade", "c": "raw_condition"}
    assert (lab.loc["a", "value_lo"], lab.loc["a", "value_hi"]) == (9.0, 9.0)
    assert (lab.loc["c", "value_lo"], lab.loc["c", "value_hi"]) == (5.0, 6.0) and pd.isna(lab.loc["b", "value_lo"])
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Groups with a union-find; compare perceptual hashes only within a `card_id` to keep it tractable. A group that spans two `card_id`s (a mismatched title) is assigned to the fold of its most frequent card and listed in the run's printed summary. `run` raises if `find_leaks` is non-empty.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): stage 6 groups, by_card split, labels and manifest"`.

---

### Task 13: Slice-1 QC report

**Files:**
- Create: `cardlab/qc.py`, `tests/cardlab/test_qc.py`
- Modify: `cardlab/cli.py` (add `qc`)

**Interfaces:**
- Consumes: the Parquet files of Tasks 5, 11, 12; `measure.precision_check`; `dataset.find_leaks`.
- Produces:
  - `qc.funnel(corpus: pd.DataFrame, measured: pd.DataFrame) -> pd.DataFrame` — columns `stage, holder, count`; stages `discovered`, `downloaded`, `registered`, `gradable`.
  - `qc.reasons(measured: pd.DataFrame) -> pd.DataFrame` — columns `stage, reason, count`, from `ingest_reason`, `register_reason`, `gradable_reason`.
  - `qc.write_qc(settings: Settings, sample: int = 100, seed: int = 0) -> Path` — `dataset/qc.html` with sections whose element ids are `funnel`, `centering`, `duplicates`, `sample`, `leaks`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_qc.py
import pandas as pd
from cardlab.qc import funnel, reasons


def test_funnel_counts_each_stage_by_holder():
    corpus = pd.DataFrame({"photo_id": list("abcd"), "ingest_ok": [True, True, True, False]})
    measured = pd.DataFrame({
        "photo_id": list("abcd"), "ingest_ok": [True, True, True, False], "ingest_reason": [None, None, None, "http_404"],
        "holder": ["none", "sleeve", "none", None], "register_quality": [0.9, 0.7, 0.0, None],
        "register_reason": [None, None, "multi_card", None], "gradable": [True, False, False, False],
        "gradable_reason": [None, "blur", "register", None]})
    f = funnel(corpus, measured).groupby("stage")["count"].sum().to_dict()
    assert f == {"discovered": 4, "downloaded": 3, "registered": 2, "gradable": 1}
    r = reasons(measured)
    assert set(zip(r.stage, r.reason, r["count"])) >= {("ingest", "http_404", 1), ("register", "multi_card", 1), ("gradable", "blur", 1)}
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `write_qc`: (1) funnel and reasons tables; (2) centering — 20-bin histograms of `centering_lr` and `centering_tb` as HTML bar rows, measurable-versus-reason counts, and the `precision_check(n=50)` result printed next to the ± 0.5 % target; (5) duplicate rate from `duplicate_of`; (6) a grid of `sample` random photos, each a ≤ 400 px JPEG under `dataset/qc_assets/` with the quad drawn on it and its holder, register quality, centering and gradable regions as a caption; (8) "PASS" or the `find_leaks` table. Plain HTML and inline CSS, the style of `cardprep/pipeline.py::write_review_page`; no plotting library.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Build the real report** — `.venv/bin/cardlab dataset && .venv/bin/cardlab qc`. Open `data/cardlab/dataset/qc.html`. **Ask the user to look at the sample grid** before going further: it is the human audit the spec requires, and holder mistakes show up here first.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): slice-1 QC report"`.

---

### Task 14: eBay Browse collector (stage 0)

**Requires the user's confirmation from Task 1, Step 6.** Run `.venv/bin/cardlab env-check` first; both names must report `True`.

**Files:**
- Create: `cardlab/collect.py`, `tests/cardlab/test_collect.py`
- Modify: `cardlab/cli.py` (add `smoke`, `collect`), `cardlab/ingest.py` (include Browse rows)

**Interfaces:**
- Consumes: `Settings`, `sources.CANDIDATE_COLUMNS`, `sources.item_group`, `labels.parse_title_grade`, `fetch.fetch_urls`.
- Produces:
  - `collect.DailyCapReached(RuntimeError)`; `collect.CallLedger(path: Path, daily_cap: int)` with `spend(n: int = 1) -> None` and `used_today() -> int`; persisted as JSON `{"<UTC date>": count}`.
  - `collect.EbayClient(client_id: str, client_secret: str, ledger: CallLedger, transport: httpx.BaseTransport | None = None)` with `search(q: str, limit: int = 200, offset: int = 0, category_id: str = "183454", fieldgroups: str | None = None) -> dict` and `get_item(legacy_item_id: str) -> dict`.
  - `collect.image_urls(item: dict) -> list[str]` — primary image first, then `additionalImages`, each rewritten to `s-l1600`.
  - `collect.parse_descriptors(item: dict) -> dict` — keys `grader, grade, psa_cert, raw_condition`.
  - `collect.parse_summary(item: dict, card: dict) -> list[dict]` — one `CANDIDATE_COLUMNS` row per image, `source = "ebay_browse"`.
  - `collect.collect_scope(client: EbayClient, cards: pd.DataFrame, settings: Settings, pages: int = 2) -> int` — appends raw summaries to `raw/ebay/sv01.jsonl`, returns the number written.
  - `collect.read_ebay_raw(raw_dir: Path) -> pd.DataFrame` — `CANDIDATE_COLUMNS`, de-duplicated on `(item_id, position)`.
  - `collect.smoke(client: EbayClient, card: dict, out_dir: Path) -> dict` — keys `search_has_additional_images`, `extended_has_additional_images`, `get_item_image_count`, `descriptor_names`.

HTTP contract: token `POST https://api.ebay.com/identity/v1/oauth2/token`, Basic auth with the id and secret, form body `grant_type=client_credentials&scope=https://api.ebay.com/oauth/api_scope`, cached until 60 s before `expires_in`. Search `GET https://api.ebay.com/buy/browse/v1/item_summary/search` with `q`, `category_ids`, `limit`, `offset`. Item `GET https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id?legacy_item_id=<id>`. Both send `Authorization: Bearer <token>` and `X-EBAY-C-MARKETPLACE-ID: EBAY_US`. Every search and item call spends one ledger unit before it is sent.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_collect.py
import httpx, pytest, respx
from cardlab.collect import CallLedger, DailyCapReached, EbayClient, image_urls, parse_descriptors, parse_summary

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH = "https://api.ebay.com/buy/browse/v1/item_summary/search"
CARD = {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "Miraidon ex"}
ITEM = {"itemId": "v1|366749903594|0", "legacyItemId": "366749903594", "title": "Miraidon ex 253/198 Hyper Rare",
        "image": {"imageUrl": "https://i.ebayimg.com/images/g/aaa/s-l500.jpg"},
        "additionalImages": [{"imageUrl": "https://i.ebayimg.com/images/g/bbb/s-l225.jpg"}],
        "price": {"value": "12.50", "currency": "USD"}, "seller": {"username": "s1"}, "buyingOptions": ["FIXED_PRICE"]}
GRADED = {"conditionDescriptors": [
    {"name": "Professional Grader", "values": [{"content": "Professional Sports Authenticator (PSA)"}]},
    {"name": "Grade", "values": [{"content": "9"}]},
    {"name": "Certification Number", "values": [{"content": "12345678"}]}]}
RAW = {"conditionDescriptors": [{"name": "Card Condition", "values": [{"content": "Lightly Played (Excellent)"}]}]}


@respx.mock
def test_token_is_fetched_once_and_calls_are_counted(tmp_path):
    token = respx.post(TOKEN).mock(return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200}))
    search = respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"itemSummaries": [ITEM]}))
    ledger = CallLedger(tmp_path / "ledger.json", daily_cap=2)
    client = EbayClient("id", "secret", ledger)
    client.search("Miraidon ex 253"); client.search("Miraidon ex 253", offset=200)
    assert token.call_count == 1 and search.call_count == 2 and ledger.used_today() == 2
    req = search.calls[0].request
    assert req.headers["X-EBAY-C-MARKETPLACE-ID"] == "EBAY_US" and req.url.params["category_ids"] == "183454"
    with pytest.raises(DailyCapReached):
        client.search("Miraidon ex 253")
    assert search.call_count == 2 and CallLedger(tmp_path / "ledger.json", daily_cap=2).used_today() == 2


def test_summary_becomes_one_row_per_image_at_full_size():
    rows = parse_summary(ITEM, CARD)
    assert [r["position"] for r in rows] == [0, 1]
    assert rows[0]["url"].endswith("/aaa/s-l1600.jpg") and rows[1]["url"].endswith("/bbb/s-l1600.jpg")
    assert (rows[0]["source"], rows[0]["item_id"], rows[0]["item_group"]) == ("ebay_browse", "366749903594", "366749903594")
    assert (rows[0]["match_confidence"], rows[0]["price"], rows[0]["seller"], rows[0]["grade_source"]) == ("high", 12.5, "s1", "none")
    assert image_urls({"image": {"imageUrl": "https://i.ebayimg.com/x/s-l500.jpg"}}) == ["https://i.ebayimg.com/x/s-l1600.jpg"]


def test_title_number_decides_match_confidence():
    assert parse_summary({**ITEM, "title": "Miraidon ex 081/198"}, CARD)[0]["match_confidence"] == "mismatch"
    assert parse_summary({**ITEM, "title": "Miraidon ex gold"}, CARD)[0]["match_confidence"] == "no_number"


def test_descriptors_give_grades_certs_and_raw_condition():
    assert parse_descriptors(GRADED) == {"grader": "PSA", "grade": 9.0, "psa_cert": "12345678", "raw_condition": None}
    assert parse_descriptors(RAW) == {"grader": None, "grade": None, "psa_cert": None, "raw_condition": "Lightly Played (Excellent)"}
    assert parse_descriptors({}) == {"grader": None, "grade": None, "psa_cert": None, "raw_condition": None}
    row = parse_summary({**ITEM, **GRADED}, CARD)[0]
    assert (row["grader"], row["grade_raw"], row["grade_source"], row["psa_cert"]) == ("PSA", 9.0, "descriptor", "12345678")
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Query per card: `f"{name} {local_id}"`. `match_confidence`: `"high"` when the title holds `<local_id>/198` or `#<local_id>` (leading zeros optional), `"mismatch"` when it holds a different `NNN/198`, else `"no_number"`. Grade precedence: descriptors (`grade_source = "descriptor"`), then `parse_title_grade` (`"title"`), else `"none"`. Grader names map by their bracketed abbreviation. `buying_format` from `buyingOptions[0]`. The CLI builds the client from `Settings`; `cardlab collect` runs `collect_scope` over `scope_cards(...)` and stops cleanly on `DailyCapReached`, printing calls used.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Run the smoke test against eBay** — `.venv/bin/cardlab smoke` (3 calls; raw responses saved under `data/cardlab/raw/ebay/smoke/`). Report the four answers to the user. **If the real `conditionDescriptors` shape or names differ from the `GRADED` / `RAW` fixtures, update the fixtures to the real shape, fix `parse_descriptors`, and re-run the tests before collecting.** If the key is absent entirely, tell the user: raw cards then have no weak labels in slice 1 and next step N1 moves up.
- [ ] **Step 6: Collect and re-run the pipeline**

```bash
.venv/bin/cardlab collect      # ≈ 190 search calls for 93 cards × 2 pages
.venv/bin/cardlab fetch && .venv/bin/cardlab ingest && .venv/bin/cardlab process && .venv/bin/cardlab dataset && .venv/bin/cardlab qc
```

Report rows per source, cards with at least 30 gradable photos (spec M1 wants ≥ 1,500 listings across ≥ 30 cards), and label counts by `label_type`.

- [ ] **Step 7: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): eBay Browse collector with call ledger and smoke test"`.

---

### Task 15: Scorer (stage 7)

**Files:**
- Create: `cardlab/scorer.py`, `tests/cardlab/test_scorer.py`
- Modify: `cardlab/cli.py` (add `train`)

**Interfaces:**
- Consumes: `regions.REGION_NAMES`, `regions.SharpnessRefs`, `dataset/manifest.parquet`.
- Produces:
  - `scorer.REGION_FEATURES = ["anomaly_border", "anomaly_silhouette", "whitening_frac", "outline_dev_mm", "sharpness", "glare_frac"]`
  - `scorer.FEATURE_COLUMNS: list[str]` — `f"{side}__{region}__{feat}"` for `side` in `("front", "back")`, every region, every region feature; then `"centering_lr_dev"`, `"centering_tb_dev"`, `"px_per_mm"`, `"n_gradable"`, `"holder_none"`, `"holder_sleeve"`, `"holder_toploader"`, `"holder_slab"`.
  - `scorer.listing_features(tiles: pd.DataFrame) -> dict[str, float]` — `tiles` is the manifest rows of one listing; for each side and region the row with the highest `sharpness` among gradable ones supplies the features, missing ones are `nan`; `centering_*_dev = |value − 0.5|` from the sharpest front photo with measurable centering; `holder_*` from that same photo.
  - `scorer.coverage(features: dict) -> tuple[bool, str | None]` — a region counts as gradable when its `sharpness` feature is not `nan`; true when at least 2 corners and 2 edges are gradable on one side; otherwise the reason `"<n> of 9 regions gradable"`, counted on the better side.
  - `scorer.Prediction(score: float | None, interval: tuple[float, float] | None, can_tell: bool, reason: str | None)`
  - `scorer.ScorerBundle` with attributes `model, model_name, feature_columns, sharpness_refs, trained_range, label_basis, residual_q80, metrics, version`; `predict(features: dict) -> Prediction`; `save(directory: Path) -> None` (`model.joblib`, `refs.json`, `metrics.json`); `ScorerBundle.load(directory: Path)`.
  - `scorer.train(manifest: pd.DataFrame, settings: Settings) -> ScorerBundle`

`metrics` keys: `n_listings`, `n_point_labels`, `n_range_labels`, `mae_heldout`, `within_one_heldout`, `baseline_mae`, `beats_baseline`, `mae_seen`, `spearman_raw`, `by_holder` (holder → MAE), `slab_mae`, `raw_spearman`, `model_name`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_scorer.py
import numpy as np
import pandas as pd
from cardlab.config import Settings
from cardlab.regions import REGION_NAMES, SharpnessRefs
from cardlab.scorer import FEATURE_COLUMNS, ScorerBundle, coverage, listing_features, train

S = Settings(_env_file=None)


def _manifest(n_cards=12, per_card=8, signal=True, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for c in range(n_cards):
        for i in range(per_card):
            grade = float(rng.choice([7, 8, 9, 10], p=[0.1, 0.15, 0.4, 0.35]))
            wear = (10 - grade) / 3 if signal else rng.random()
            for name in REGION_NAMES:
                rows.append({
                    "photo_id": f"p{c}-{i}", "item_group": f"g{c}-{i}", "group": f"g{c}-{i}", "card_id": f"sv01-{c:03d}",
                    "fold": c % 5, "tile_name": name, "is_back": False, "gradable": True, "holder": "none",
                    "anomaly_border": np.clip(wear + rng.normal(0, 0.05), 0, 1), "anomaly_silhouette": np.clip(wear + rng.normal(0, 0.05), 0, 1),
                    "whitening_frac": wear * 0.2, "outline_dev_mm": wear, "sharpness": 0.001 + 0.001 * rng.random(), "glare_frac": 0.0,
                    "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True, "px_per_mm": 14.0,
                    "label_lo": grade, "label_hi": grade, "label_source_rank": 1})
    return pd.DataFrame(rows)


def test_features_never_identify_the_card():
    assert not any(k in c for c in FEATURE_COLUMNS for k in ("card_id", "rarity", "identity"))
    assert len(FEATURE_COLUMNS) == 2 * 9 * 6 + 8


def test_best_gradable_view_and_coverage():
    m = _manifest(n_cards=1, per_card=1)
    f = listing_features(m)
    assert set(f) == set(FEATURE_COLUMNS) and f["n_gradable"] == 9 and np.isnan(f["back__corner_tl__sharpness"])
    assert coverage(f) == (True, None)
    m.loc[m.tile_name != "corner_tl", "gradable"] = False
    ok, reason = coverage(listing_features(m))
    assert ok is False and reason.startswith("1 of 9 regions gradable")


def test_training_beats_the_baseline_when_there_is_signal_and_says_so_when_not():
    good = train(_manifest(signal=True), S)
    assert good.metrics["beats_baseline"] is True and good.metrics["mae_heldout"] < good.metrics["baseline_mae"]
    assert good.label_basis == [1] and good.trained_range == (7.0, 10.0)
    bad = train(_manifest(signal=False), S)
    assert bad.metrics["beats_baseline"] is False


def test_prediction_is_clipped_honest_and_survives_a_round_trip(tmp_path):
    b = train(_manifest(), S)
    f = listing_features(_manifest(n_cards=1, per_card=1))
    worst = {**f, **{c: 1.0 for c in FEATURE_COLUMNS if "anomaly" in c}}
    p = b.predict(worst)
    assert p.can_tell and 7.0 <= p.score <= 10.0 and p.interval[0] >= 7.0 and p.interval[1] <= 10.0
    none = b.predict({**f, "n_gradable": 1.0, **{c: np.nan for c in FEATURE_COLUMNS if "__" in c and "corner_tl" not in c}})
    assert none.can_tell is False and none.score is None and none.reason
    b.save(tmp_path / "scorer-test")
    again = ScorerBundle.load(tmp_path / "scorer-test")
    assert again.predict(worst).score == p.score and isinstance(again.sharpness_refs, SharpnessRefs)
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  - One training row per `group` (physical card), via `listing_features`. The target comes from the row's `label_lo`, `label_hi`; rows with no label are left out of training.
  - Candidates: `"hgb"` = `HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05)`; `"ridge"` = `make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0))`.
  - Range labels use the two-pass method (clarification 7).
  - Cross-validate over the manifest's `fold` column. `mae_heldout` and `within_one_heldout` are computed on held-out **point** labels only. `baseline_mae` predicts the most common training grade. Pick the candidate with the lower `mae_heldout`; `beats_baseline = mae_heldout < 0.95 * baseline_mae`, so a tie with the baseline does not count as beating it.
  - `residual_q80` = the 80th percentile of held-out absolute residuals. `predict`: score clipped to `trained_range` and rounded to one decimal; `interval = (score − q80, score + q80)` clipped to `trained_range` and rounded to the nearest 0.5.
  - `trained_range` = (minimum `label_lo`, maximum `label_hi`) over training rows. `label_basis` = sorted unique `label_source_rank`.
  - Refit the chosen candidate on all labelled rows for the saved bundle. `sharpness_refs` is loaded from `settings.sharpness_refs_path` when it exists, else built from the manifest.
  - CLI `cardlab train`: reads the manifest, trains, saves to `models/scorer-<UTC date>/`, prints `metrics`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): stage 7 scorer with honest baseline check"`.

---

### Task 16: `cardlab score <listing>`

**Files:**
- Create: `cardlab/score_listing.py`, `tests/cardlab/test_score_listing.py`
- Modify: `cardlab/cli.py` (add `score`)

**Interfaces:**
- Consumes: `pipeline.process_photo`, `pipeline.photo_columns`, `anomaly.score_tiles`, `regions.region_gradable`, `scorer.listing_features`, `ScorerBundle`, `EbayClient.get_item`, `collect.image_urls`, `fetch.fetch_urls`, `sources.read_cards`, `pristine.load_pristine`.
- Produces:
  - `score_listing.parse_listing_ref(ref: str) -> str` — the legacy item id from plain digits, `v1|<id>|0`, or an `ebay.com/itm/<id>` URL; `ValueError` otherwise.
  - `score_listing.resolve_card(title: str | None, cards: pd.DataFrame) -> str | None` — the roster card whose `local_id` appears as `<local_id>/198` or `#<local_id>` in the title.
  - `score_listing.score_photos(images: list[np.ndarray], title: str | None, bundle: ScorerBundle, settings: Settings, cards: pd.DataFrame) -> dict`
  - `score_listing.score_listing(ref: str, bundle: ScorerBundle, settings: Settings, client: EbayClient) -> dict`

The returned dict has exactly these keys (spec §11a.4): `score`, `interval`, `trained_range`, `can_tell`, `reason`, `label_basis`, `regions`, `centering`, `holder`, `card_id`, `in_scope`. `regions` maps `"<side>:<region>"` to `{"gradable", "reason", "photo", "anomaly_border", "anomaly_silhouette"}`. `centering` is `{"lr", "tb"}` or `{"unmeasurable": <reason>}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_score_listing.py
import cv2, httpx, pandas as pd, pytest, respx
from cardlab.collect import CallLedger, EbayClient
from cardlab.config import Settings
from cardlab.score_listing import parse_listing_ref, resolve_card, score_listing, score_photos
from cardlab.scorer import train
from tests.cardlab.synth import place, render_card, to_asset, two_cards
from tests.cardlab.test_scorer import _manifest

KEYS = {"score", "interval", "trained_range", "can_tell", "reason", "label_basis", "regions", "centering", "holder", "card_id", "in_scope"}
CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


@pytest.fixture
def env(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    return s, train(_manifest(), s)


def test_refs_and_card_resolution():
    assert parse_listing_ref("366749903594") == parse_listing_ref("v1|366749903594|0") == "366749903594"
    assert parse_listing_ref("https://www.ebay.com/itm/366749903594?nordt=true") == "366749903594"
    with pytest.raises(ValueError):
        parse_listing_ref("miraidon")
    assert resolve_card("Miraidon ex 253/198 Hyper Rare", CARDS) == "sv01-253"
    assert resolve_card("Charizard 4/102", CARDS) is None and resolve_card(None, CARDS) is None


def test_scores_a_good_listing_with_every_output_field(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198", bundle, s, CARDS)
    assert set(out) == KEYS and out["can_tell"] and 7.0 <= out["score"] <= 10.0
    assert out["card_id"] == "sv01-253" and out["in_scope"] and set(out["centering"]) == {"lr", "tb"}
    assert out["trained_range"] == (7.0, 10.0) and out["label_basis"] == [1] and out["holder"] == "none"


def test_unrecognised_card_is_scored_without_centering_and_flagged(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Charizard 4/102", bundle, s, CARDS)
    assert out["in_scope"] is False and out["card_id"] is None and out["centering"] == {"unmeasurable": "no_frame"}
    assert out["can_tell"] is True


def test_cannot_tell_from_a_small_photo_or_a_lot(env):
    s, bundle = env
    small = score_photos([place(render_card(height_px=500), canvas=(900, 900)).image], "Miraidon ex 253/198", bundle, s, CARDS)
    assert small["can_tell"] is False and small["score"] is None and "resolution" in small["reason"]
    lot = score_photos([two_cards()], "Miraidon ex 253/198 lot", bundle, s, CARDS)
    assert lot["can_tell"] is False and lot["score"] is None and "multi_card" in lot["reason"]
    assert score_photos([], "x", bundle, s, CARDS)["reason"] == "no photos"


@respx.mock
def test_score_listing_fetches_the_gallery(env, tmp_path):
    s, bundle = env
    jpeg = cv2.imencode(".jpg", place(render_card()).image)[1].tobytes()
    respx.post("https://api.ebay.com/identity/v1/oauth2/token").mock(return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200}))
    respx.get(url__startswith="https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id").mock(return_value=httpx.Response(200, json={
        "title": "Miraidon ex 253/198", "image": {"imageUrl": "https://i.ebayimg.com/a/s-l500.jpg"},
        "additionalImages": [{"imageUrl": "https://i.ebayimg.com/b/s-l500.jpg"}]}))
    photos = respx.get(url__regex=r"https://i\.ebayimg\.com/[ab]/s-l1600\.jpg").mock(return_value=httpx.Response(200, content=jpeg))
    out = score_listing("366749903594", bundle, s, EbayClient("id", "secret", CallLedger(tmp_path / "l.json", 10)))
    assert photos.call_count == 2 and set(out) == KEYS and out["can_tell"]
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `score_photos`: resolve the card from the title; load its pristine when found; `process_photo` each image; if `identity_score` is below 0.3 on every front photo, drop the card match (`card_id = None`, `in_scope = False`) and re-measure without a pristine; apply `region_gradable` with `bundle.sharpness_refs`; `score_tiles`; build the one-listing frame `listing_features` expects; `bundle.predict`. `reason` when it cannot tell: the coverage reason plus `": "` and the most common region `gradable_reason`, or the most common `register_reason` when no photo registered (for example `"0 of 9 regions gradable: multi_card"`); `"no photos"` for an empty list. `score_listing`: `get_item` → `image_urls` → `fetch_urls` → read the files → `score_photos` with the item's title. CLI: `cardlab score <ref>` loads the newest `models/scorer-*` directory and prints the dict as indented JSON; `cardlab score --photos a.jpg b.jpg [--title "..."]` skips eBay entirely.
- [ ] **Step 4: Run** → PASS, then the whole suite: `.venv/bin/pytest` PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): score one eBay listing"`.

---

### Task 17: Run slice 1 on the real corpus and record the milestones

**Files:**
- Create: `docs/superpowers/plans/2026-11-16-cardlab-slice-1-results.md`

- [ ] **Step 1: Run everything from clean derived state**

```bash
.venv/bin/cardlab fetch && .venv/bin/cardlab ingest && .venv/bin/cardlab process
.venv/bin/cardlab dataset && .venv/bin/cardlab qc && .venv/bin/cardlab train
```

- [ ] **Step 2: Score five real listings** — one bare card, one sleeved or in a toploader, one slab, one with a single photo, one lot. Take their ids from `corpus.parquet`. Run `.venv/bin/cardlab score <id>` for each and keep the JSON.

- [ ] **Step 3: Write the results file** with one line per milestone and its measured number:

| Milestone | Target (spec §15) | Measured |
|---|---|---|
| M0 | every known URL fetched or explained | |
| M1 | ≥ 1,500 listings across ≥ 30 cards | |
| M2 | ≥ 80 % of fetched single-card photos at `register_quality ≥ 0.6`, per holder | |
| M3 | centering measurable on ≥ 90 % of registered non-full-art photos; precision check | |
| M4 | tile rows for every gradable photo | |
| M5 | border and silhouette scores on ≥ 95 % of gradable photos | |
| M6 | manifest, `by_card` split, QC from one command; leak check passes | |
| M8 | `score` answers for any sv01 listing; `beats_baseline` | |

Add: `metrics.json` in full; `trained_range`; label counts by type and rank; the five scored listings; and the top three error patterns seen in the QC sample grid and in the worst held-out predictions.

- [ ] **Step 4: Check the revision triggers (spec §19)** and state each outcome in the results file: registration under 60 %; inner quad wrong on more than 10 % of the audit sample for any holder; scorer does not beat the baseline; held-out error much worse than seen-card error.

- [ ] **Step 5: Recommend the order of next steps N1–N8** from that evidence, in the results file. Do not start any of them.

- [ ] **Step 6: Commit** — `git add docs && git commit -m "docs(cardlab): slice 1 results"`.
