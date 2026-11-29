> **SUPERSEDED (2026-11-17).** Do not execute. Replaced by `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` and `docs/superpowers/plans/2026-11-17-cardlab-stage-2.md`.

# cardlab Stage 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task (the method the project owner chose). Steps use checkbox (`- [ ]`) syntax for tracking. **Do not start until slice 1 is complete** — Task 1 checks that.

**Goal:** More listings and graded copies of each of the 93 sv01 cards in scope, and a neural-network wear signal per card region, kept in the saved scorer only if it beats the slice 1 scorer on cards it never saw.

**Architecture:** The slice 1 pipeline is unchanged. The collector gains deeper paging, a graded-only sweep, galleries for labelled listings, and a re-sweep that adds new listings over time; the card scope stays at the 93 rare-and-above cards. A new `embed` stage turns each front-side region crop into a vector with the pretrained image model `cardprep` already uses; small per-region probes turn each vector into one number, `nn_grade`; the scorer is trained with and without that number and the better one is saved.

**Tech Stack:** as slice 1, plus `torch` and `transformers` (already in `pyproject.toml` for `cardprep`), used only inside `cardlab/embed.py`.

**Spec:** `docs/superpowers/specs/2026-11-16-cardlab-stage-2-design.md`, which builds on `docs/superpowers/specs/2026-11-14-condition-corpus-factory-design.md` (rev 3.1). Read both.

## Execution

**Method:** subagent-driven, as in slice 1: a fresh implementer per task, a fresh reviewer per task, one whole-branch review at the end. Work on a new branch `cardlab-stage-2` created from the finished slice 1 branch. Run every command from `BAC_ML_POKEMON_TEAM/`.

| Tasks | Work | Model |
|---|---|---|
| 1, 2, 3, 7 | contract check, collector sweeps, QC table, wiring `score` | a lighter model is fine |
| 4 | region preparation and embedding | mid-tier or better |
| 5, 6 | probes and the with/without comparison | strongest available — a leak here inflates every number after it |
| 8 | real-data run and write-up | lighter to run it; strongest to judge the results |
| every review | per-task and whole-branch | strongest available, always |

**Rules for every implementer** (put these in each prompt verbatim):

1. Never change a test's assertions, tolerances or expected values to make it pass, and never mark a test skip or xfail. If a test looks wrong, stop and report why.
2. After three failed attempts at the same test, stop and report what was tried.
3. Use the exact names, signatures and constants in the task's **Interfaces** block. Add no files, features or dependencies the task does not name.
4. Never open, print or log `.env` or any key value.
5. Do not edit any slice 1 test file. New behaviour gets new test files.
6. Finish with the full suite green (`.venv/bin/pytest`), then commit with the message given.

**Rules for every reviewer:** compare each new test file with the code block in this plan and reject any loosened assertion; check the Global Constraints; check that no slice 1 test file changed (`git diff <slice-1 branch> -- tests/` shows only added files).

## File structure

| File | Change | Responsibility |
|---|---|---|
| `cardlab/config.py` | modify | stage 2 settings |
| `cardlab/collect.py` | modify | search filter, deeper paging, graded sweep, galleries |
| `cardlab/qc.py` | modify | label coverage per card |
| `cardlab/register.py` | modify | `from_row`: rebuild a `Registration` from stored columns |
| `cardlab/embed.py` | create | prepare region crops, run the image model, cache vectors |
| `cardlab/probe.py` | create | per-region probes and leak-free `nn_grade` |
| `cardlab/scorer.py` | modify | optional network features, variant comparison, exact-grade metrics |
| `cardlab/score_listing.py` | modify | `nn_grade` when the saved scorer uses the network |
| `cardlab/cli.py` | modify | `collect --graded`, `galleries`, `embed`, `train --nn` |
| `tests/cardlab/fakes.py` | create | `FakeEncoder`, a model-free stand-in |

## Global Constraints

- Every slice 1 Global Constraint still holds, with one change: `torch`, `transformers` and `cardprep.embed` may be imported **only inside functions of `cardlab/embed.py`**. Importing any `cardlab` module must not import `torch`.
- Tests never download or load a model. They use `FakeEncoder`.
- Network use stays in `fetch.py` and `collect.py`; the one addition is `transformers` downloading the model weights the first time `cardlab embed` or `cardlab score` needs them.
- Scope stays the 93 rare-and-above sv01 cards (`scope_min_rarity_rank` stays `2`). Only PSA grades are trained on. Range labels are never used to fit a probe.
- Every `nn_grade` used to evaluate a scorer on a fold comes from probes that never saw that fold (design spec §5.4).
- Slice 1's public signatures change only by gaining optional trailing parameters. No slice 1 test file is edited.
- Constants, verbatim from the design spec: model `google/siglip2-base-patch16-384`; 32 probe components; keep the network only if its held-out error is more than 5 % lower; 5 result pages per card; eBay cap 4,800 calls a day; stage 3 gate 3,000 PSA-labelled physical cards across 60 of the 93 cards.

## Review Focus

1. **A card or a fold with almost no labels** (a card with few graded copies) → probes return `nan` or `None` for it and the run continues (Task 5).
2. **The same listing arriving three ways** (general search, graded search, gallery call) → one row per photo, with the descriptor data kept (Task 2).
3. **The daily call cap reached mid-sweep** → the sweep stops cleanly and the next run picks up where it left off without repeating calls (Task 2).
4. **A photo or listing with no gradable front region** → nothing is sent to the image model, and `score` still answers "can't tell" (Tasks 4, 7).
5. **Every label in a fold being the same grade** → exact-grade metrics and the comparison do not divide by zero or crash (Task 6).

---

### Task 1: Preconditions, contract check, settings

**Files:**
- Create: `tests/cardlab/test_slice1_contract.py`, `tests/cardlab/test_config_stage2.py`, `docs/superpowers/plans/2026-11-16-cardlab-stage-2-results.md`
- Modify: `cardlab/config.py`

**Interfaces:**
- Produces: new `Settings` fields `collect_max_pages: int = 5`, `embed_model: str = "google/siglip2-base-patch16-384"`, `embed_batch_size: int = 16`, `probe_components: int = 32`, `probe_alpha: float = 10.0`, `nn_min_gain: float = 0.05`; property `embeddings_dir` (`cardlab_dir / "embeddings"`).

- [ ] **Step 1: Confirm slice 1 is finished**

`docs/superpowers/plans/2026-11-16-cardlab-slice-1-results.md` exists and `.venv/bin/pytest` is green on the slice 1 branch. If either is false, stop and tell the user. Then `git checkout -b cardlab-stage-2`.

- [ ] **Step 2: Record the three findings stage 2 depends on** (design spec §6) at the top of the new results file, copied from the slice 1 results: whether eBay returned `conditionDescriptors`; the slab row of the registration-by-holder table and the slab verdict from the audit; `metrics.json` of the slice 1 scorer (this is the "before"). **If slice 1 recorded that the inner quad was wrong on more than 10 % of audited slabs, stop and tell the user**: graded listings are slabs, and collecting more of them will not help until that is fixed.

- [ ] **Step 3: Write the failing tests**

```python
# tests/cardlab/test_slice1_contract.py
import dataclasses, inspect
import pandas as pd
import pytest
from cardlab.config import Settings


def _params(fn, n):
    return list(inspect.signature(fn).parameters)[:n]


def test_the_slice1_interfaces_stage2_builds_on():
    from cardlab import collect, regions, register, score_listing, scorer
    assert _params(collect.EbayClient.search, 6) == ["self", "q", "limit", "offset", "category_id", "fieldgroups"]
    assert _params(collect.EbayClient.get_item, 2) == ["self", "legacy_item_id"]
    assert _params(collect.collect_scope, 4) == ["client", "cards", "settings", "pages"]
    assert _params(collect.parse_summary, 2) == ["item", "card"]
    assert _params(regions.cut_regions, 3) == ["img", "reg", "settings"]
    assert regions.REGION_NAMES == ["corner_tl", "corner_tr", "corner_bl", "corner_br", "edge_t", "edge_l", "edge_r", "edge_b", "surface_art"]
    assert {f.name for f in dataclasses.fields(regions.RegionTile)} >= {"name", "px", "image", "mask"}
    assert {f.name for f in dataclasses.fields(register.Registration)} >= {
        "quad", "native_w", "native_h", "warp", "orientation", "holder", "is_back", "identity_score",
        "aspect_error", "register_quality", "register_reason"}
    assert _params(scorer.listing_features, 1) == ["tiles"]
    assert _params(scorer.train, 2) == ["manifest", "settings"]
    assert _params(score_listing.score_photos, 5) == ["images", "title", "bundle", "settings", "cards"]
    assert len(scorer.FEATURE_COLUMNS) == 116


def test_the_manifest_has_the_columns_stage2_reads():
    path = Settings().dataset_dir / "manifest.parquet"
    if not path.exists():
        pytest.skip("no manifest on this machine")
    need = {"photo_id", "tile_name", "group", "fold", "card_id", "is_back", "gradable", "sharpness", "label_lo", "label_hi",
            "sha256", "local_path", "quad_xy", "warp_matrix", "native_w", "native_h", "orientation", "holder",
            "identity_score", "aspect_error", "register_quality", "register_reason"}
    assert need <= set(pd.read_parquet(path).columns)
```

```python
# tests/cardlab/test_config_stage2.py
from cardlab.config import Settings


def test_stage2_settings():
    s = Settings(_env_file=None)
    assert (s.scope_min_rarity_rank, s.collect_max_pages) == (2, 5)          # scope unchanged: the 93 rare-and-above cards
    assert s.embed_model == "google/siglip2-base-patch16-384" and s.embed_batch_size == 16
    assert s.embeddings_dir == s.cardlab_dir / "embeddings"
    assert (s.probe_components, s.probe_alpha, s.nn_min_gain) == (32, 10.0, 0.05)
```

- [ ] **Step 4: Run** → `.venv/bin/pytest tests/cardlab/test_slice1_contract.py tests/cardlab/test_config_stage2.py -v`. The config test FAILS. **The contract tests must PASS as they are. If one fails, slice 1 was built differently from its plan: stop and report the difference; this plan has to be adjusted before anything else is built.**
- [ ] **Step 5: Implement** the settings in `cardlab/config.py`.
- [ ] **Step 6: Run** → both files PASS; whole suite PASS.
- [ ] **Step 7: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): stage 2 settings and slice 1 contract check"`.

---

### Task 2: Deeper collection

**Files:**
- Modify: `cardlab/collect.py`, `cardlab/cli.py`
- Create: `tests/cardlab/test_collect_stage2.py`

**Interfaces:**
- Consumes: `EbayClient`, `CallLedger`, `DailyCapReached`, `parse_summary`, `read_ebay_raw`, `collect_scope` from slice 1.
- Produces:
  - `EbayClient.search(q, limit=200, offset=0, category_id="183454", fieldgroups=None, filter: str | None = None) -> dict` — sends `filter` when given.
  - `collect.GRADED_FILTER = "conditionIds:{2750}"`
  - `collect.collect_scope(client, cards, settings, pages: int | None = None, graded: bool = False, refresh: bool = False) -> int` — `pages` defaults to `settings.collect_max_pages`. `refresh=True` sweeps again even when a stored sweep is complete, appending what eBay returns now; `read_ebay_raw` keeps one row per `(item_id, position)`. Paging for a card stops when a page returns fewer than `limit` items or `offset + limit >= response["total"]`. `graded=True` searches `f"{name} {local_id} PSA"` with `GRADED_FILTER`. Every raw row carries `sweep` (`"general"` or `"graded"`), `offset`, `total` and `kind = "summary"`. A `(card_id, sweep, offset)` already in the raw file is not requested again, and a sweep whose last stored page was short, or reached `total`, is complete and makes no calls.
  - `collect.collect_galleries(client, corpus: pd.DataFrame, settings, max_calls: int | None = None) -> int` — one `get_item` for each `item_group` whose rows have `source == "ebay_browse"` and `grader == "PSA"` and that has no raw row of `kind` `"item"` or `"item_missing"` yet. Appends the payload with `kind = "item"` and the card's `card_id`; an HTTP 404 appends `kind = "item_missing"`. Returns the number of calls made; returns early on `DailyCapReached` or when `max_calls` is reached.
  - `collect.read_ebay_raw(raw_dir) -> pd.DataFrame` — also parses `kind == "item"` rows with `parse_summary`. On duplicate `(item_id, position)` the order of preference is item payload, then graded sweep, then general sweep.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_collect_stage2.py
import json
import httpx, pandas as pd, respx
from cardlab.collect import GRADED_FILTER, CallLedger, EbayClient, collect_galleries, collect_scope, read_ebay_raw
from cardlab.config import Settings

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH = "https://api.ebay.com/buy/browse/v1/item_summary/search"
ITEM = "https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id"
CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


def _summary(i, title="Miraidon ex 253/198 PSA 10"):
    return {"itemId": f"v1|{i}|0", "legacyItemId": str(i), "title": title,
            "image": {"imageUrl": f"https://i.ebayimg.com/images/g/{i}/s-l500.jpg"}, "price": {"value": "50"}}


def _client(tmp_path, cap=100):
    respx.post(TOKEN).mock(return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200}))
    return EbayClient("id", "secret", CallLedger(tmp_path / "ledger.json", cap))


@respx.mock
def test_paging_stops_when_ebay_runs_out_and_is_not_repeated(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    pages = [httpx.Response(200, json={"total": 250, "itemSummaries": [_summary(i) for i in range(200)]}),
             httpx.Response(200, json={"total": 250, "itemSummaries": [_summary(i) for i in range(200, 250)]})]
    route = respx.get(url__startswith=SEARCH).mock(side_effect=pages)
    client = _client(tmp_path)
    assert collect_scope(client, CARDS, s) == 250 and route.call_count == 2            # not 5
    assert collect_scope(client, CARDS, s) == 0 and route.call_count == 2              # resumable


@respx.mock
def test_refresh_sweeps_again_without_duplicating_rows(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(side_effect=[
        httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}),
        httpx.Response(200, json={"total": 2, "itemSummaries": [_summary(7), _summary(8)]})])
    client = _client(tmp_path)
    collect_scope(client, CARDS, s)
    assert collect_scope(client, CARDS, s, refresh=True) == 2 and route.call_count == 2
    assert sorted(read_ebay_raw(s.raw_ebay_dir).item_id) == ["7", "8"]


@respx.mock
def test_graded_sweep_uses_the_filter_and_marks_its_rows(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}))
    collect_scope(_client(tmp_path), CARDS, s, graded=True)
    params = route.calls[0].request.url.params
    assert params["filter"] == GRADED_FILTER == "conditionIds:{2750}" and params["q"] == "Miraidon ex 253 PSA"
    rows = [json.loads(l) for l in (s.raw_ebay_dir / "sv01.jsonl").read_text().splitlines()]
    assert rows[0]["sweep"] == "graded" and rows[0]["kind"] == "summary" and rows[0]["offset"] == 0


@respx.mock
def test_one_listing_seen_three_ways_is_one_row_per_photo(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}))
    payload = {**_summary(7), "additionalImages": [{"imageUrl": "https://i.ebayimg.com/images/g/7b/s-l500.jpg"}],
               "conditionDescriptors": [{"name": "Professional Grader", "values": [{"content": "Professional Sports Authenticator (PSA)"}]},
                                        {"name": "Grade", "values": [{"content": "10"}]},
                                        {"name": "Certification Number", "values": [{"content": "12345678"}]}]}
    respx.get(url__startswith=ITEM).mock(return_value=httpx.Response(200, json=payload))
    client = _client(tmp_path)
    collect_scope(client, CARDS, s); collect_scope(client, CARDS, s, graded=True)
    assert collect_galleries(client, read_ebay_raw(s.raw_ebay_dir), s) == 1
    df = read_ebay_raw(s.raw_ebay_dir)
    assert df[["item_id", "position"]].values.tolist() == [["7", 0], ["7", 1]]
    assert set(df.grade_source) == {"descriptor"} and set(df.psa_cert) == {"12345678"}


@respx.mock
def test_galleries_stop_at_the_cap_resume_and_skip_dead_listings(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    corpus = pd.DataFrame({"item_group": ["1", "2", "3", "4"], "item_id": ["1", "2", "3", "4"], "card_id": ["sv01-253"] * 4,
                           "source": ["ebay_browse", "ebay_browse", "ebay_browse", "soldcomps_sale"],
                           "grader": ["PSA", "PSA", None, "PSA"]})
    route = respx.get(url__startswith=ITEM).mock(side_effect=[httpx.Response(200, json=_summary(1)), httpx.Response(404)])
    assert collect_galleries(_client(tmp_path, cap=1), corpus, s) == 1                 # cap reached after one call
    assert collect_galleries(_client(tmp_path, cap=10), corpus, s) == 1                # only listing 2 remains
    assert collect_galleries(_client(tmp_path, cap=10), corpus, s) == 0 and route.call_count == 2
    kinds = [json.loads(l)["kind"] for l in (s.raw_ebay_dir / "sv01.jsonl").read_text().splitlines()]
    assert kinds == ["item", "item_missing"]
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** CLI: `cardlab collect` (general sweep over `scope_cards(cards, settings.scope_min_rarity_rank)`), `cardlab collect --graded`, `cardlab collect --refresh` (combinable with `--graded`), `cardlab galleries [--max-calls N]` (reads `corpus.parquet`). Each prints calls used today.
- [ ] **Step 4: Run** → PASS; whole suite PASS.
- [ ] **Step 5: Check the graded filter against eBay** — one call: `client.search("Miraidon ex 253 PSA", limit=50, filter=GRADED_FILTER)`. Every returned `conditionId` should be `"2750"`. If eBay ignores or rejects the filter, make `graded=True` search by the query alone, note it in the results file, and keep the `"PSA"` title match as the only signal. Do not change the test's expected filter string; report the deviation to the user first.
- [ ] **Step 6: Collect**

```bash
.venv/bin/cardlab collect && .venv/bin/cardlab collect --graded
.venv/bin/cardlab fetch && .venv/bin/cardlab ingest && .venv/bin/cardlab process && .venv/bin/cardlab dataset
.venv/bin/cardlab galleries
.venv/bin/cardlab fetch && .venv/bin/cardlab ingest && .venv/bin/cardlab process && .venv/bin/cardlab dataset
```

If the daily cap stops a sweep, re-run the same command the next day. Record in the results file: listings per card (before → after), photos, PSA-labelled physical cards, and calls used.

Tell the user that `cardlab collect --refresh && cardlab collect --graded --refresh`, followed by the same fetch-to-dataset commands, can be re-run every week or two to keep adding new listings of the same 93 cards (about 190 to 930 calls each time).

- [ ] **Step 7: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): deeper sv01 collection — more pages, graded sweep, galleries, re-sweep"`.

---

### Task 3: Label coverage in the QC report

**Files:**
- Modify: `cardlab/qc.py`
- Create: `tests/cardlab/test_qc_stage2.py`

**Interfaces:**
- Produces: `qc.label_coverage(manifest: pd.DataFrame) -> pd.DataFrame` — one row per `card_id` with `n_groups` (physical cards), `n_psa_groups` (those with a point label, `label_lo == label_hi`), and `g8`, `g9`, `g10`, `g_other` (physical cards per grade). `write_qc` gains a section with element id `labels` showing this table and the totals: cards with at least 1 and at least 10 labelled physical cards.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_qc_stage2.py
import pandas as pd
from cardlab.qc import label_coverage


def test_coverage_counts_physical_cards_not_tiles():
    m = pd.DataFrame({
        "card_id": ["a"] * 5 + ["b"] * 2, "group": ["g1", "g1", "g2", "g3", "g5", "g4", "g4"],
        "label_lo": [9.0, 9.0, 10.0, None, 7.0, None, None], "label_hi": [9.0, 9.0, 10.0, None, 10.0, None, None]})
    c = label_coverage(m).set_index("card_id")
    assert c.loc["a", ["n_groups", "n_psa_groups", "g8", "g9", "g10", "g_other"]].tolist() == [4, 2, 0, 1, 1, 0]
    assert c.loc["b", ["n_groups", "n_psa_groups"]].tolist() == [1, 0]
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Rebuild the report** — `.venv/bin/cardlab qc`; copy the two totals into the results file.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): label coverage per card in the QC report"`.

---

### Task 4: Region embeddings

**Files:**
- Create: `cardlab/embed.py`, `tests/cardlab/fakes.py`, `tests/cardlab/test_embed.py`
- Modify: `cardlab/register.py` (add `from_row`), `cardlab/cli.py` (add `embed`)

**Interfaces:**
- Consumes: `regions.cut_regions`, `regions.RegionTile`, `register.Registration`, `cardprep.embed.Embedder` (model loading only).
- Produces:
  - `register.from_row(row: Mapping) -> Registration` — from the stored columns `quad_xy` (8 floats → 4 × 2), `warp_matrix` (9 floats → 3 × 3), `native_w`, `native_h`, `orientation`, `holder`, `is_back`, `identity_score`, `aspect_error`, `register_quality`, `register_reason`.
  - `embed.KIND: dict[str, str]` — each of the nine region names → `"corner"`, `"edge"` or `"surface"`.
  - `embed.prepare_tile(tile: RegionTile) -> np.ndarray` — BGR copy; pixels where `mask` is false become `(128, 128, 128)`; then `corner_tr` is flipped left-right, `corner_bl` up-down, `corner_br` both, `edge_b` up-down, `edge_l` rotated 90° clockwise, `edge_r` rotated 90° counter-clockwise. Afterwards every corner has the card in its bottom-right quarter and every edge has the card in its lower half.
  - `embed.edge_chunks(strip: np.ndarray) -> list[np.ndarray]` — squares whose side is the strip's height, `ceil(width / height)` of them, evenly spread, the last one flush with the right end.
  - `embed.Encoder` (a `typing.Protocol`): attribute `model_name: str`; method `embed(images: list[np.ndarray]) -> np.ndarray` returning `n × d` float32 with unit-length rows (an empty list returns shape `(0, 0)`).
  - `embed.TileEmbedder(model_name: str, batch_size: int = 16)` — an `Encoder` over the real model.
  - `embed.region_vector(tile: RegionTile, encoder: Encoder) -> np.ndarray` — one unit-length vector; for edges the mean of the chunk vectors, renormalised.
  - `embed.embed_photos(photos: pd.DataFrame, tiles: pd.DataFrame, encoder: Encoder, settings: Settings) -> pd.DataFrame` — `photos` has one row per photo with `photo_id`, `sha256`, `local_path` and the `from_row` columns; `tiles` has `photo_id`, `tile_name`, `gradable`. Embeds every gradable tile not already cached, appends to `embeddings/vectors.npy` and `embeddings/index.parquet`, and returns the index: `photo_id, tile_name, kind, sha256, model_name, row`. The cache key is `(sha256, tile_name, model_name)`.
  - `embed.run(settings: Settings, encoder: Encoder | None = None, limit: int | None = None) -> Path` — front photos (`is_back` false) in groups that have a PSA point label.
  - `tests/cardlab/fakes.FakeEncoder` — `model_name = "fake"`, `n_images` counter, `embed` = each image resized to 8 × 8 grey, flattened, normalised.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_embed.py
import subprocess, sys
import cv2, numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.embed import KIND, edge_chunks, embed_photos, prepare_tile, region_vector
from cardlab.pipeline import photo_columns, process_photo
from cardlab.register import from_row
from cardlab.regions import REGION_NAMES, RegionTile
from tests.cardlab.fakes import FakeEncoder
from tests.cardlab.synth import place, render_card, two_cards


def _tile(name, h, w, card):                       # card: slice pair marking where the card is
    mask = np.zeros((h, w), bool); mask[card] = True
    img = np.full((h, w, 3), 200, np.uint8)
    return RegionTile(name, (0, 0, 1, 1), (0, 0, w, h), min(h, w), img, mask)


def _card_area(prepared):
    return np.any(prepared != 128, axis=2)


def test_kinds_cover_every_region():
    assert set(KIND) == set(REGION_NAMES) and set(KIND.values()) == {"corner", "edge", "surface"}


def test_corners_and_edges_are_turned_to_one_orientation():
    H = slice(50, 100); L = slice(0, 50)
    corners = {"corner_tl": (H, H), "corner_tr": (H, L), "corner_bl": (L, H), "corner_br": (L, L)}
    for name, where in corners.items():
        area = _card_area(prepare_tile(_tile(name, 100, 100, where)))
        assert area[50:, 50:].all() and not area[:50, :].any() and not area[:, :50].any(), name
    top = _card_area(prepare_tile(_tile("edge_t", 40, 300, (slice(20, 40), slice(None)))))
    bottom = _card_area(prepare_tile(_tile("edge_b", 40, 300, (slice(0, 20), slice(None)))))
    left = _card_area(prepare_tile(_tile("edge_l", 300, 40, (slice(None), slice(20, 40)))))
    right = _card_area(prepare_tile(_tile("edge_r", 300, 40, (slice(None), slice(0, 20)))))
    for area in (top, bottom, left, right):
        assert area.shape == (40, 300) and area[20:, :].all() and not area[:20, :].any()


def test_edges_are_cut_into_squares():
    strip = np.arange(74 * 882 * 3, dtype=np.uint32).reshape(74, 882, 3).astype(np.uint8)
    chunks = edge_chunks(strip)
    assert len(chunks) == 12 and all(c.shape == (74, 74, 3) for c in chunks)
    assert np.array_equal(chunks[0], strip[:, :74]) and np.array_equal(chunks[-1], strip[:, -74:])


def test_region_vectors_are_unit_length():
    enc = FakeEncoder()
    edge = region_vector(_tile("edge_t", 40, 300, (slice(20, 40), slice(None))), enc)
    assert abs(np.linalg.norm(edge) - 1) < 1e-5 and enc.n_images == 8
    corner = region_vector(_tile("corner_tl", 100, 100, (slice(50, 100), slice(50, 100))), enc)
    assert abs(np.linalg.norm(corner) - 1) < 1e-5 and enc.n_images == 9


def test_embed_photos_caches_and_skips_what_cannot_be_graded(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path); s.photos_dir.mkdir(parents=True)
    rows, tiles = [], []
    for pid, img in {"good": place(render_card()).image, "lot": two_cards()}.items():
        path = s.photos_dir / f"{pid}.png"; cv2.imwrite(str(path), img)
        res = process_photo(img, None, "unknown", s)
        rows.append({"photo_id": pid, "sha256": pid, "local_path": str(path), **photo_columns(res)})
        tiles += [{"photo_id": pid, "tile_name": t["tile_name"], "gradable": True} for t in res.tiles]
    photos, tiles = pd.DataFrame(rows), pd.DataFrame(tiles, columns=["photo_id", "tile_name", "gradable"])
    assert from_row(photos.iloc[0]).native_h == rows[0]["native_h"]
    enc = FakeEncoder()
    index = embed_photos(photos, tiles, enc, s)
    assert sorted(index.tile_name) == sorted(REGION_NAMES) and set(index.photo_id) == {"good"}      # the lot has no tiles
    assert np.load(s.embeddings_dir / "vectors.npy").shape == (9, 64) and index.row.tolist() == list(range(9))
    before = enc.n_images
    assert len(embed_photos(photos, tiles, enc, s)) == 9 and enc.n_images == before                 # all cached
    none = FakeEncoder()
    embed_photos(photos[photos.photo_id == "lot"], tiles, none, Settings(_env_file=None, data_root=tmp_path / "x"))
    assert none.n_images == 0


def test_importing_cardlab_does_not_import_torch():
    code = "import sys, cardlab.embed, cardlab.probe, cardlab.scorer, cardlab.score_listing; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```

(`cardlab.probe` is created in Task 5; until then that last test is expected to fail on the import and is the only failure allowed at the end of this task.)

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** `TileEmbedder.embed`: inside the method, `from cardprep.embed import Embedder, _features, _l2norm` and `import torch`; build the model once with `Embedder(model_name, batch_size)._model`; convert each BGR array to an RGB `PIL.Image`; batch through `model.get_image_features` under `torch.no_grad()`. `embed_photos`: for each photo read the file, `from_row`, `cut_regions`, keep tiles marked gradable, `region_vector` each; write through `settings.guard_write`. `run`: photo and tile rows come from `dataset/manifest.parquet`. CLI `cardlab embed [--limit N]`.
- [ ] **Step 4: Run** → all PASS except `test_importing_cardlab_does_not_import_torch`, which fails only with `ModuleNotFoundError: cardlab.probe`.
- [ ] **Step 5: Time the real model** — `.venv/bin/cardlab embed --limit 200`; record images per second and the device (`mps`, `cuda` or `cpu`) in the results file, and the projected time for the full run. Then run `.venv/bin/cardlab embed` in full.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): region embeddings from the pretrained image model"`.

---

### Task 5: Probes

**Files:**
- Create: `cardlab/probe.py`, `tests/cardlab/test_probe.py`

**Interfaces:**
- Consumes: the embedding index and vectors of Task 4; `group`, `fold`, `label_lo`, `label_hi` from the manifest.
- Produces:
  - `probe.KINDS = ("corner", "edge", "surface")`
  - `probe.fit_probe(x: np.ndarray, y: np.ndarray, components: int, alpha: float)` — a scikit-learn `Pipeline` of `PCA(n_components=min(components, len(x) - 1, x.shape[1]), whiten=True, random_state=0)` and `Ridge(alpha=alpha)`; returns `None` when `len(x) < 10`.
  - `probe.ProbeSet(models: dict[str, object | None], model_name: str)` with `predict(kind: str, x: np.ndarray) -> np.ndarray` (all `nan` when that kind has no model), `save(directory: Path)`, `ProbeSet.load(directory: Path)`.
  - `probe.training_table(index: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame` — the index joined to each tile's `group`, `fold` and `grade`; `grade` is the PSA point label (`label_lo` when `label_lo == label_hi`, else `nan`).
  - `probe.fit_all(table: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> ProbeSet` — one probe per kind on every row with a grade.
  - `probe.nested_nn_grade(table: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> dict[int | str, pd.Series]` — keys are every fold id and `"final"`; each value is `nn_grade` for every row of `table`, indexed like `table`.
    - Key *f*: rows in fold *f* are predicted by probes fitted on all other folds; rows in any other fold *g* are predicted by probes fitted on the folds that are neither *f* nor *g*.
    - Key `"final"`: each row is predicted by probes fitted on the other folds.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_probe.py
import numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.probe import KINDS, ProbeSet, fit_all, fit_probe, nested_nn_grade

S = Settings(_env_file=None)


def _data(n=120, d=64, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    grade = rng.choice([8.0, 9.0, 10.0], size=n)
    x = rng.normal(size=(n, d)).astype(np.float32)
    if signal:
        x[:, 0] += 3 * (grade - 9)
    table = pd.DataFrame({"photo_id": [f"p{i}" for i in range(n)], "tile_name": "corner_tl", "kind": "corner",
                          "row": range(n), "group": [f"g{i}" for i in range(n)], "fold": np.arange(n) % 5, "grade": grade})
    return table, x


def test_out_of_fold_scores_track_the_grade_when_there_is_signal():
    table, x = _data(signal=True)
    final = nested_nn_grade(table, x, S)["final"]
    assert np.corrcoef(final, table.grade)[0, 1] > 0.6


def test_out_of_fold_scores_cannot_see_the_answer():
    table, x = _data(signal=False)
    nested = nested_nn_grade(table, x, S)
    assert set(nested) == {0, 1, 2, 3, 4, "final"}
    for key in (0, "final"):
        assert abs(np.corrcoef(nested[key], table.grade)[0, 1]) < 0.25
    in_sample = fit_all(table, x, S).predict("corner", x)          # the leak this design avoids
    assert np.corrcoef(in_sample, table.grade)[0, 1] > 0.3


def test_fold_f_is_scored_by_probes_that_never_saw_it():
    table, x = _data(signal=True)
    nested = nested_nn_grade(table, x, S)
    held, rest = (table.fold == 0).to_numpy(), (table.fold != 0).to_numpy()
    outer = fit_probe(x[rest], table.grade.to_numpy()[rest], S.probe_components, S.probe_alpha)
    assert np.allclose(nested[0].to_numpy()[held], outer.predict(x[held]))
    in_fold_1 = (table.fold == 1).to_numpy(); neither = ((table.fold != 0) & (table.fold != 1)).to_numpy()
    inner = fit_probe(x[neither], table.grade.to_numpy()[neither], S.probe_components, S.probe_alpha)
    assert np.allclose(nested[0].to_numpy()[in_fold_1], inner.predict(x[in_fold_1]))


def test_thin_data_gives_nan_not_a_crash():
    table, x = _data(n=11)
    table.loc[table.fold == 2, "grade"] = np.nan                    # a fold with no labels at all: 9 labelled rows remain
    nested = nested_nn_grade(table, x, S)
    assert all(len(v) == 11 for v in nested.values()) and nested["final"].isna().all()   # under 10 training rows everywhere
    assert fit_probe(x[:9], table.grade.to_numpy()[:9], 32, 10.0) is None
    probes = fit_all(table.assign(kind="edge"), x, S)
    assert np.isnan(probes.predict("corner", x)).all() and KINDS == ("corner", "edge", "surface")


def test_probes_survive_a_round_trip(tmp_path):
    table, x = _data()
    probes = fit_all(table, x, S); probes.save(tmp_path / "probes")
    again = ProbeSet.load(tmp_path / "probes")
    assert np.allclose(again.predict("corner", x), probes.predict("corner", x)) and again.model_name == probes.model_name
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Rows without a grade are never used to fit but are always predicted. A probe is fitted per kind on that kind's rows. `ProbeSet.model_name` is the encoder's `model_name` taken from the index (`"fake"` in tests; pass `table.model_name.iloc[0]` when the column exists, else `"unknown"`). Save with `joblib`.
- [ ] **Step 4: Run** → PASS, and `tests/cardlab/test_embed.py` now passes in full.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): per-region probes with leak-free nn_grade"`.

---

### Task 6: Scorer with and without the network signal

**Files:**
- Modify: `cardlab/scorer.py`
- Create: `tests/cardlab/test_scorer_nn.py`

**Interfaces:**
- Consumes: `probe.nested_nn_grade`, `probe.ProbeSet`, slice 1's `FEATURE_COLUMNS`, `listing_features`, `train`, `ScorerBundle`.
- Produces:
  - `scorer.NN_FEATURE_COLUMNS = [f"front__{r}__nn_grade" for r in REGION_NAMES]`
  - `scorer.listing_features(tiles: pd.DataFrame, with_nn: bool = False) -> dict[str, float]` — unchanged by default; with `with_nn` it also returns `NN_FEATURE_COLUMNS`, read from the `nn_grade` column of the same best-gradable-view rows (`nan` when the column or the value is missing).
  - `scorer.exact_metrics(y_true, y_pred) -> dict` — `{"exact": share of rows where round(pred) == true, "confusion": {"<true>→<pred>": count}}`; `{"exact": nan, "confusion": {}}` for empty input.
  - `scorer.train(manifest: pd.DataFrame, settings: Settings, nn: dict | None = None, probes: ProbeSet | None = None) -> ScorerBundle` — `nn` maps each fold id and `"final"` to a Series of `nn_grade` aligned to `manifest`'s index. Without `nn` the behaviour is exactly slice 1's.
  - `ScorerBundle` gains `uses_nn: bool`, `probes: ProbeSet | None`, `embed_model: str | None`; `save` and `load` persist them; a bundle saved by slice 1 loads with `uses_nn = False`.
  - `metrics` gains `exact_heldout`, `baseline_exact`, `confusion`, and, when `nn` is given, `variants` (`{"measure": {...}, "measure+nn": {...}}`, each with `mae_heldout`, `mae_seen`, `exact_heldout`) and `chosen`.

Selection rule: choose `"measure+nn"` when `mae_nn < (1 − nn_min_gain) × mae_measure` (strictly less, both held-out); otherwise `"measure"`. The gap `mae_heldout − mae_seen` is reported for both variants but does not decide. The bundle's `feature_columns` are `FEATURE_COLUMNS`, plus `NN_FEATURE_COLUMNS` only when the network variant is chosen; `uses_nn` says which.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_scorer_nn.py
import numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.scorer import FEATURE_COLUMNS, NN_FEATURE_COLUMNS, ScorerBundle, exact_metrics, listing_features, train
from tests.cardlab.test_scorer import _manifest

S = Settings(_env_file=None)


def _nn(m, informative, seed=1):
    rng = np.random.default_rng(seed)
    value = m.label_lo + rng.normal(0, 0.2, len(m)) if informative else pd.Series(rng.normal(9, 0.7, len(m)), index=m.index)
    return {k: pd.Series(np.asarray(value), index=m.index) for k in [0, 1, 2, 3, 4, "final"]}


def test_features_are_unchanged_unless_asked():
    m = _manifest(n_cards=1, per_card=1).assign(nn_grade=9.5)
    assert set(listing_features(m)) == set(FEATURE_COLUMNS)
    f = listing_features(m, with_nn=True)
    assert set(f) == set(FEATURE_COLUMNS) | set(NN_FEATURE_COLUMNS) and len(NN_FEATURE_COLUMNS) == 9
    assert f["front__corner_tl__nn_grade"] == 9.5
    assert np.isnan(listing_features(m.drop(columns="nn_grade"), with_nn=True)["front__edge_t__nn_grade"])


def test_the_network_is_kept_only_when_it_earns_it(tmp_path):
    noisy = _manifest(signal=False)
    kept = train(noisy, S, nn=_nn(noisy, informative=True))
    v = kept.metrics["variants"]
    assert kept.metrics["chosen"] == "measure+nn" and kept.uses_nn is True
    assert v["measure+nn"]["mae_heldout"] < 0.95 * v["measure"]["mae_heldout"]
    assert kept.feature_columns == FEATURE_COLUMNS + NN_FEATURE_COLUMNS
    dropped = train(_manifest(signal=True), S, nn=_nn(_manifest(signal=True), informative=False))
    assert dropped.metrics["chosen"] == "measure" and dropped.uses_nn is False and dropped.feature_columns == FEATURE_COLUMNS
    kept.save(tmp_path / "s"); again = ScorerBundle.load(tmp_path / "s")
    assert again.uses_nn is True and again.feature_columns == kept.feature_columns


def test_without_nn_training_is_slice_1(tmp_path):
    b = train(_manifest(), S)
    assert b.uses_nn is False and b.probes is None and "variants" not in b.metrics
    assert {"exact_heldout", "baseline_exact", "confusion"} <= set(b.metrics)


def test_exact_metrics():
    out = exact_metrics([9, 9, 10, 8], [9.2, 9.6, 9.7, 8.4])
    assert out["exact"] == 0.75 and out["confusion"] == {"9→9": 1, "9→10": 1, "10→10": 1, "8→8": 1}
    assert np.isnan(exact_metrics([], [])["exact"]) and exact_metrics([], [])["confusion"] == {}


def test_one_grade_everywhere_does_not_crash():
    m = _manifest(); m["label_lo"] = 9.0; m["label_hi"] = 9.0
    b = train(m, S, nn=_nn(m, informative=False))
    assert b.metrics["beats_baseline"] is False and b.metrics["chosen"] == "measure" and b.trained_range == (9.0, 9.0)
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** For the network variant, the features of a training or held-out card during evaluation of fold *f* are built from `nn[f]`; the final refit uses `nn["final"]`. `mae_seen` is the error of each fold's model on its own training rows, averaged over folds. `baseline_exact` is the exact-grade share of always answering the most common training grade. When the chosen variant is `"measure+nn"`, the top-level `mae_heldout`, `beats_baseline`, `exact_heldout` and `confusion` describe it; otherwise they describe `"measure"`. `probes` and `embed_model` (`probes.model_name`) are stored only when `uses_nn`.
- [ ] **Step 4: Run** → PASS; `tests/cardlab/test_scorer.py` (slice 1) still PASS, unedited.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): train with and without the network signal, keep the better"`.

---

### Task 7: `score` with the network, and the commands

**Files:**
- Modify: `cardlab/score_listing.py`, `cardlab/cli.py`
- Create: `tests/cardlab/test_score_listing_nn.py`

**Interfaces:**
- Consumes: `embed.region_vector`, `embed.KIND`, `embed.TileEmbedder`, `embed.Encoder`, `ProbeSet.predict`, `scorer.listing_features(..., with_nn=True)`, `probe.training_table`, `probe.nested_nn_grade`, `probe.fit_all`.
- Produces:
  - `score_listing.score_photos(images, title, bundle, settings, cards, encoder: Encoder | None = None) -> dict` — when `bundle.uses_nn`, each gradable front region is embedded and given `nn_grade = bundle.probes.predict(kind, vector)`; `regions[...]` entries gain `"nn_grade"`. `encoder` defaults to `TileEmbedder(bundle.embed_model, settings.embed_batch_size)`, created only if at least one front region is gradable. When `bundle.uses_nn` is false nothing changes and no encoder is created.
  - CLI `cardlab train --nn`: loads the manifest and `embeddings/`, builds `probe.training_table`, `nested_nn_grade` and `fit_all`, maps each `nn_grade` Series onto manifest rows by `(photo_id, tile_name)`, and calls `train(manifest, settings, nn=..., probes=...)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_score_listing_nn.py
import cv2, numpy as np, pandas as pd, pytest
from cardlab.config import Settings
from cardlab.probe import ProbeSet
from cardlab.score_listing import score_photos
from cardlab.scorer import train
from tests.cardlab.fakes import FakeEncoder
from tests.cardlab.synth import place, render_card, to_asset
from tests.cardlab.test_scorer import _manifest
from tests.cardlab.test_scorer_nn import _nn

CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


class _Const:
    def predict(self, x):
        return np.full(len(x), 9.0)


@pytest.fixture
def env(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    noisy = _manifest(signal=False)
    probes = ProbeSet({"corner": _Const(), "edge": _Const(), "surface": _Const()}, "fake")
    with_nn = train(noisy, s, nn=_nn(noisy, informative=True), probes=probes)
    return s, with_nn, train(_manifest(), s)


def test_regions_carry_nn_grade_when_the_scorer_uses_the_network(env):
    s, with_nn, _ = env
    enc = FakeEncoder()
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198", with_nn, s, CARDS, encoder=enc)
    assert out["can_tell"] and enc.n_images > 0
    assert out["regions"]["front:corner_tl"]["nn_grade"] == 9.0 and out["regions"]["front:surface_art"]["nn_grade"] == 9.0


def test_nothing_is_embedded_when_nothing_can_be_graded(env):
    s, with_nn, _ = env
    enc = FakeEncoder()
    out = score_photos([place(render_card(height_px=500), canvas=(900, 900)).image], "Miraidon ex 253/198", with_nn, s, CARDS, encoder=enc)
    assert out["can_tell"] is False and out["score"] is None and enc.n_images == 0


def test_a_measurement_only_scorer_never_touches_the_encoder(env):
    s, _, plain = env
    enc = FakeEncoder()
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198", plain, s, CARDS, encoder=enc)
    assert enc.n_images == 0 and "nn_grade" not in out["regions"]["front:corner_tl"]
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; `tests/cardlab/test_score_listing.py` (slice 1) still PASS, unedited; whole suite PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): nn_grade in score output and the train --nn command"`.

---

### Task 8: Real run, results, and the stage 3 recommendation

**Files:**
- Modify: `docs/superpowers/plans/2026-11-16-cardlab-stage-2-results.md`

- [ ] **Step 1: Run**

```bash
.venv/bin/cardlab dataset && .venv/bin/cardlab qc && .venv/bin/cardlab embed && .venv/bin/cardlab train --nn
```

- [ ] **Step 2: Score the same five listings slice 1 scored**, and keep the JSON next to slice 1's.

- [ ] **Step 3: Complete the results file**

| Measure | Slice 1 | Stage 2 |
|---|---|---|
| Listings per card: median, and the smallest | | |
| Listings / photos in total | | |
| PSA-labelled physical cards | | |
| Cards with ≥ 1 and ≥ 10 labelled physical cards | | |
| Labelled physical cards per grade (8, 9, 10, other) | | |
| Held-out error, measurements only | | |
| Held-out error, measurements + network | — | |
| Exact-grade accuracy on held-out cards, against the baseline | | |
| Seen-versus-unseen gap, each variant | | |
| Which variant was saved, and why | | |

Add the confusion table for the saved scorer, the five listings' before-and-after scores, and the embedding throughput.

- [ ] **Step 4: State plainly whether the network earned its place.** If it was dropped, say so and give the two held-out errors the selection rule compared. Do not adjust the margin to keep it.

- [ ] **Step 5: Check the stage 3 gate** (design spec §7): are there at least 3,000 PSA-labelled physical cards across at least 60 of the 93 cards? Write the two counts and the recommendation: fine-tuning next, or more collection first.

- [ ] **Step 6: Commit** — `git add docs && git commit -m "docs(cardlab): stage 2 results"`.
