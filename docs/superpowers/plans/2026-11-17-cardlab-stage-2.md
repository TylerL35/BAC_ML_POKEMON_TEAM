# cardlab Stage 2 Implementation Plan (rev 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task (the method the project owner chose). Steps use checkbox (`- [ ]`) syntax for tracking. Read **Execution** before dispatching anything.

**Goal:** Get the graded photos onto disk, find the card in them (including inside slabs) with better rules and a pretrained segmentation model, make centering measurable, then grade PSA 8 / 9 / 10 with a frozen DINOv3 ConvNeXt-Tiny, compared against SigLIP 2 and kept only if it earns its place.

**Architecture:** Everything extends the slice 1 `cardlab` package on a new branch. New rules ship behind a `registration_rules` setting (`"v1"` stays the default) until a correctness check on real photos adopts them. The segmentation model runs only on photos the rules reject, in a second, single-process pass. Network code is imported only inside the functions that use it.

**Tech Stack:** as slice 1 (Python 3.12 venv, OpenCV, NumPy, pandas/pyarrow, scikit-learn, scikit-image, typer, pytest, respx), plus `torch` and `transformers` (already declared), and SAM 2.1 through whichever of the official `sam2` package or `transformers` installs cleanly on the Mac.

**Rev 3 (2026-11-17 11:10 ET, owner-approved):** Task 5 is replaced by Task 5a (flag other-set listings) and Task 5b (find the card directly inside slabs); registration targets and the stop rule are measured on *focus photos* (Task 7); Task 6 records `register_method="direct"`; Task 11 reports accuracy on slab and non-slab test photos separately. Design §8 has the evidence. Tasks 1–4 are done and unaffected.

**Spec:** `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` (rev 3). It builds on `docs/superpowers/specs/2026-11-14-condition-corpus-factory-design.md` (rev 3.1) and `docs/superpowers/plans/2026-11-16-cardlab-slice-1-results.md`. Read all three. **Do not execute** `docs/superpowers/plans/2026-11-16-cardlab-stage-2.md`; this plan replaces it.

## Execution

**Branch:** `cardlab-stage-2`, created from `cardlab-slice-1` at its last commit. Run every command from `BAC_ML_POKEMON_TEAM/`.

**Before every task**, read `docs/superpowers/STEERING.md`. Apply any note dated after 2026-11-17 07:00 ET. Those notes come from the owner's reviewing assistant and never override this plan's Global Constraints.

| Tasks | Work | Model |
|---|---|---|
| 1, 2, 3, 5a, 12 | fetch, collector, live collection, other-set flag, `score` wiring | a lighter model is fine |
| 4, 5b, 6, 8 | true shape, slabs, segmentation, centering | strongest available |
| 7 | pipeline wiring and the adoption gate | strongest available |
| 9 | embeddings | mid-tier or better |
| 10, 11 | probes and the grader (leak-sensitive) | strongest available |
| 13 | final run and write-up | lighter to run; strongest to judge |
| every review | per task and whole branch | strongest available, always |

**Rules for every implementer** (put these in each prompt verbatim):

1. Never change a test's assertions, tolerances or expected values to make it pass, and never mark a test skip or xfail. If a test looks wrong, stop and report why.
2. After three failed attempts at the same test, stop and report what was tried.
3. Use the exact names, signatures and constants in the task's **Interfaces** block. Add no files, features or dependencies the task does not name.
4. Never open, print, log, copy or edit `.env`. If eBay or Hugging Face authentication fails, stop that step and report it.
5. Do not edit any slice 1 test file. New behaviour gets new test files.
6. Finish with the full suite green (`.venv/bin/pytest -q`), then commit with the message given. Never `git add -A`.

**Rules for every reviewer:**

- Compare each new test file with this plan's code block and reject any loosened assertion.
- Check that `git diff cardlab-slice-1 -- tests/` shows only added files.
- Check the Global Constraints.

**Results file:** `docs/superpowers/plans/2026-11-17-cardlab-stage-2-results.md`. Every live step appends its numbers there under the task's heading. A stop condition writes its question at the top under "Question for the owner", and the build waits.

## File structure

| File | Change | Responsibility |
|---|---|---|
| `cardlab/config.py` | modify | stage 2 settings |
| `cardlab/fetch.py`, `cardlab/collect.py` | modify | graded-first fetch; graded and deeper sweeps; galleries |
| `cardlab/geometry.py` | modify | `true_aspect_error` |
| `cardlab/synth.py` | modify | camera-projected scenes and opaque slabs for tests |
| `cardlab/register.py` | modify | rules v2, holder-shaped outlines, direct card search for slabs, segmentation fallback |
| `cardlab/sources.py`, `cardlab/dataset.py` | modify | other-set title flag; no labels for mismatches (Task 5a) |
| `cardlab/slabbench.py` | create | real-photo slab benchmark and its contact sheet (Task 5b) |
| `cardlab/segment.py` | create | segmentation model wrapper and mask-to-card selection |
| `cardlab/regcheck.py` | create | registration correctness check and audit page |
| `cardlab/pipeline.py` | modify | grader hint, rules setting, segmentation second pass |
| `cardlab/measure.py` | modify | centering robustness (Task 8) |
| `cardlab/embed.py` | create | region preparation, encoders, cache |
| `cardlab/probe.py` | create | per-region 8/9/10 probes, leak-free outputs |
| `cardlab/grader.py` | create | 8/9/10 grader, variants, keep rule, bundle |
| `cardlab/score_listing.py`, `cardlab/scorer.py`, `cardlab/cli.py` | modify | grader in `score`; new commands |
| `tests/cardlab/fakes_stage2.py` | create | `FakeSegmenter`, `FakeEncoder`, `card_mask` |

## Global Constraints

- Every slice 1 Global Constraint still holds: writes only under `<data_root>/cardlab/`; network only in `fetch.py`, `collect.py` and first-time model downloads; flag, never drop; no upscaling of stored tiles; no secrets in code or output.
- `torch`, `transformers` and the SAM package are imported only inside functions in `segment.py` and `embed.py`. Importing any other `cardlab` module must not load them.
- Tests never download or load a model; they use the fakes. Tests never touch the network; HTTP is mocked with respx.
- Slice 1 public signatures change only by gaining optional trailing parameters, and dataclasses only by gaining trailing fields with defaults.
- Scope: the 93 rare-and-above sv01 cards. Training labels: PSA 8, 9 and 10 point labels from titles only.
- Constants, verbatim from the design:
  - **Card-finding:** card shape tolerance 8 %; raw corner angles 90° ± 25° (rules v2); area cap 0.995 with corners at least 2 px inside the image; holder shapes slab 0.60 and toploader 0.7525.
  - **Correctness check:** the new photos' median `identity_score` within 0.05 of the existing successes'; at most 5 % of them below 0.3.
  - **Segmentation:** SAM 2.1; mask fill at least 0.90; area 5 %–99.5 %.
  - **Grading:** DINOv3 ConvNeXt-Tiny frozen, compared with `google/siglip2-base-patch16-384`; 32 principal components; at least 100 usable listings per grade; keep the network only with balanced accuracy at least 3 points above measurements-only.
  - **Targets:** registration ≥ 80 %, stop under 60 %, both on **focus photos** (rev 3: single photos at `position == 0` of listings not flagged `mismatch`; the overall share is still reported); slabs ≥ 80 %; centering ≥ 70 % of registered plain-border photos; Task 5b's real-photo slab benchmark ≥ 50 % (reported, not a stop).
  - **Stage 3 gate:** 3,000 labelled cards across 60 cards with 500 per grade.

## Plan clarifications of the design

1. **True shape without a known focal length.** The design proposed falling back to a fixed focal length of 1.2 × the image's long side. Tested numerically (2026-11-17), that fallback is up to 14 % wrong when the camera's real focal length differs. When the focal length can be estimated from the four corners, it is used. When it cannot (tilt along one axis only), the outline is accepted if **any** focal length between 0.6× and 2.0× the long side makes it card-shaped. This can let a tilted slab pass as card-shaped, but the existing rule already handles that: a photo whose title says graded must have an inner card found.
2. *(Superseded by rev 3: Task 5b finds the card directly and needs no per-grader ranges.)* **Per-grader slab sizes become per-grader ratio ranges**, because real CGC and BGS sizes are unmeasured: the card's width as a fraction of the slab's width, and the inset ranges. PSA, CGC and BGS start with the same values, tunable in `config.py` once the audit page shows real slabs.
3. **The segmentation model runs in the main process**, in a second pass after the worker pool. Model objects do not cross process boundaries well on macOS.
4. **`multi_card` and `cut_off` photos never go to the segmentation model**, so it can never pick one card out of a lot or grade a card it cannot fully see.
5. **The new grader lives beside the slice 1 scorer** (`grader.py`, saved under `models/grader-*`) instead of changing `scorer.train`, so slice 1's tests and bundles keep working. `score` prefers the newest grader.

## Review Focus

1. **Glare across the slab plastic** → never taken for the card's edge; the card is still found or the reason is `holder_no_inner_quad` (Task 5b).
2. **A card cut off by the photo's edge** → `cut_off`, never registered (Task 4).
3. **A graded title on the wrong card number** → not fetched as graded-first (Task 1).
4. **DINOv3 weights gated on Hugging Face** → a clear "accept the licence and log in" stop, not a crash halfway through a run (Task 9).
5. **A fold with no 8s** → metrics and the keep rule still work; the 9-vs-10 fallback says why (Task 11).

---

### Task 1: Stage 2 settings and graded-first fetch

**Files:**
- Modify: `cardlab/config.py`, `cardlab/fetch.py`, `cardlab/cli.py` (`fetch`)
- Create: `tests/cardlab/test_fetch_stage2.py`, `tests/cardlab/test_config_stage2.py`

**Interfaces:**
- Produces new `Settings` fields, with defaults:

  | Field | Default |
  |---|---|
  | `registration_rules: str` | `"v1"` |
  | `raw_angle_tol_deg: float` | `25.0` |
  | `area_ratio_max_v2: float` | `0.995` |
  | `edge_margin_px: int` | `2` |
  | `focal_range: tuple[float, float]` | `(0.6, 2.0)` |
  | `slab_aspect: float` | `0.60` |
  | `toploader_aspect: float` | `0.7525` |
  | `segment_fallback: bool` | `False` |
  | `sam_checkpoint: str` | `"facebook/sam2.1-hiera-tiny"` |
  | `embed_model: str` | `"facebook/dinov3-convnext-tiny-pretrain-lvd1689m"` |
  | `embed_compare_model: str` | `"google/siglip2-base-patch16-384"` |
  | `collect_max_pages: int` | `5` |
  | `graded_search_filter: str` | `"conditionIds:{2750}"` |
  | `graded_grades: tuple[float, ...]` | `(8.0, 9.0, 10.0)` |
  | `probe_components: int` | `32` |
  | `grader_min_per_grade: int` | `100` |
  | `grader_keep_margin: float` | `0.03` |

  Plus the property `embeddings_dir` (`cardlab_dir / "embeddings"`).
- Produces `fetch.graded_item_ids(browse: pd.DataFrame, grades: tuple[float, ...]) -> set[tuple[str, str]]`: the `(card_id, item_id)` pairs with `grader == "PSA"`, `grade_raw` in `grades`, and `match_confidence != "mismatch"`.
- Produces `fetch._limit_browse(browse, limit_per_card, keep: set[tuple[str, str]] | None = None)`: kept pairs are always retained and do not count against the cap.
- Produces `fetch.candidate_urls(settings, limit_per_card=None, graded_first: bool = True)`.

- [ ] **Step 1: Create the branch and record the start**

```bash
git checkout -b cardlab-stage-2 cardlab-slice-1
```

Create the results file with a heading per task and the slice 1 numbers this plan starts from (design §1 table).

- [ ] **Step 2: Write the failing tests**

```python
# tests/cardlab/test_config_stage2.py
from cardlab.config import Settings


def test_stage2_defaults_keep_slice1_behaviour():
    s = Settings(_env_file=None)
    assert (s.registration_rules, s.segment_fallback) == ("v1", False)
    assert (s.raw_angle_tol_deg, s.area_ratio_max_v2, s.edge_margin_px) == (25.0, 0.995, 2)
    assert s.focal_range == (0.6, 2.0) and (s.slab_aspect, s.toploader_aspect) == (0.60, 0.7525)
    assert s.embed_model == "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    assert s.embed_compare_model == "google/siglip2-base-patch16-384"
    assert s.graded_grades == (8.0, 9.0, 10.0) and s.collect_max_pages == 5
    assert (s.probe_components, s.grader_min_per_grade, s.grader_keep_margin) == (32, 100, 0.03)
    assert s.embeddings_dir == s.cardlab_dir / "embeddings"
```

```python
# tests/cardlab/test_fetch_stage2.py
import pandas as pd
from cardlab.fetch import _limit_browse, graded_item_ids

GRADES = (8.0, 9.0, 10.0)


def _rows():
    rows = [{"card_id": "sv01-253", "item_id": str(1000 + i), "position": 0, "url": f"u{i}",
             "grader": None, "grade_raw": None, "match_confidence": "high"} for i in range(30)]
    rows += [
        {"card_id": "sv01-253", "item_id": "9001", "position": 0, "url": "g1", "grader": "PSA", "grade_raw": 9.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9001", "position": 1, "url": "g1b", "grader": "PSA", "grade_raw": 9.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9002", "position": 0, "url": "g2", "grader": "PSA", "grade_raw": 7.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9003", "position": 0, "url": "g3", "grader": "PSA", "grade_raw": 10.0, "match_confidence": "mismatch"},
        {"card_id": "sv01-253", "item_id": "9004", "position": 0, "url": "g4", "grader": "CGC", "grade_raw": 10.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9005", "position": 0, "url": "g5", "grader": "PSA", "grade_raw": 8.0, "match_confidence": "no_number"},
    ]
    return pd.DataFrame(rows)


def test_graded_ids_are_psa_8_to_10_on_the_right_card():
    assert graded_item_ids(_rows(), GRADES) == {("sv01-253", "9001"), ("sv01-253", "9005")}


def test_graded_listings_are_kept_outside_the_cap_with_every_photo():
    kept = _limit_browse(_rows(), 25, keep=graded_item_ids(_rows(), GRADES))
    ids = set(kept.item_id)
    assert {"9001", "9005"} <= ids and not ids & {"9002", "9003", "9004"}
    assert len(ids - {"9001", "9005"}) == 25
    assert set(kept[kept.item_id == "9001"].url) == {"g1", "g1b"}


def test_without_keep_the_cap_is_unchanged():
    assert len(set(_limit_browse(_rows(), 25).item_id)) == 25
```

- [ ] **Step 3: Run** → `.venv/bin/pytest tests/cardlab/test_config_stage2.py tests/cardlab/test_fetch_stage2.py -v` → FAIL.
- [ ] **Step 4: Implement.** `candidate_urls` passes `keep=graded_item_ids(browse, settings.graded_grades)` when `graded_first`. The CLI `fetch` gains `--graded-first/--no-graded-first` (default on).
- [ ] **Step 5: Run** → PASS; full suite PASS.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs/superpowers/plans/2026-11-17-cardlab-stage-2-results.md && git commit -m "feat(cardlab): stage 2 settings and graded-first fetch"`.

---

### Task 2: Graded sweep, deeper paging, re-sweeps and galleries

**Files:**
- Modify: `cardlab/collect.py`, `cardlab/cli.py`
- Create: `tests/cardlab/test_collect_stage2.py`

**Interfaces:**
- Consumes: `EbayClient`, `CallLedger`, `DailyCapReached`, `parse_summary`, `read_ebay_raw`, `_card_query`, `SEARCH_LIMIT`, `RAW_NAME`.
- Produces:
  - `EbayClient.search(q, limit=SEARCH_LIMIT, offset=0, category_id=CATEGORY_POKEMON, fieldgroups=None, filter: str | None = None) -> dict`
  - `SWEEPS_NAME = "sweeps.jsonl"`, `GALLERIES_NAME = "galleries.jsonl"`, both under `raw_ebay/`
  - `collect_scope(client, cards, settings, pages: int | None = None, graded: bool = False, refresh: bool = False) -> int`. `pages` defaults to `settings.collect_max_pages`. The graded query is `_card_query(card) + " PSA"`, with `filter=settings.graded_search_filter` when that setting is non-empty.
    - Each page fetched appends `{"card_id", "sweep": "graded"|"general", "offset", "n", "total", "at"}` to `sweeps.jsonl`.
    - Paging stops when `n < SEARCH_LIMIT` or `offset + SEARCH_LIMIT >= total`.
    - Without `refresh`, a `(card_id, sweep, offset)` already in `sweeps.jsonl` is not requested again, and a complete sweep makes no calls.
  - `collect_galleries(client, settings, max_calls: int | None = None) -> int`. One `get_item(item_group)` per `item_group` that has `source == "ebay_browse"`, a PSA grade in `settings.graded_grades`, and `match_confidence != "mismatch"`, and is not yet in `galleries.jsonl`.
    - The payload's rows (`parse_summary(payload, card)`) are appended to `RAW_NAME`, skipping known `(item_id, position)` keys, and `{"item_group", "status": "ok"}` is recorded.
    - An HTTP 404 records `"missing"`.
    - It returns the number of calls made, stopping cleanly on `DailyCapReached` or `max_calls`.
  - CLI: `cardlab collect [--pages N] [--graded] [--refresh]`, `cardlab galleries [--max-calls N]`. Each prints calls used today.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_collect_stage2.py
import json
import httpx, pandas as pd, respx
from cardlab.collect import CallLedger, EbayClient, collect_galleries, collect_scope, read_ebay_raw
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
    route = respx.get(url__startswith=SEARCH).mock(side_effect=[
        httpx.Response(200, json={"total": 250, "itemSummaries": [_summary(i) for i in range(200)]}),
        httpx.Response(200, json={"total": 250, "itemSummaries": [_summary(i) for i in range(200, 250)]})])
    client = _client(tmp_path)
    assert collect_scope(client, CARDS, s) == 250 and route.call_count == 2
    assert collect_scope(client, CARDS, s) == 0 and route.call_count == 2
    sweeps = [json.loads(l) for l in (s.raw_ebay_dir / "sweeps.jsonl").read_text().splitlines()]
    assert [(w["sweep"], w["offset"], w["n"], w["total"]) for w in sweeps] == [("general", 0, 200, 250), ("general", 200, 50, 250)]


@respx.mock
def test_refresh_sweeps_again_without_duplicating_rows(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(side_effect=[
        httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}),
        httpx.Response(200, json={"total": 2, "itemSummaries": [_summary(7), _summary(8)]})])
    client = _client(tmp_path)
    collect_scope(client, CARDS, s)
    assert collect_scope(client, CARDS, s, refresh=True) == 1 and route.call_count == 2
    assert sorted(read_ebay_raw(s.raw_ebay_dir).item_id) == ["7", "8"]


@respx.mock
def test_graded_sweep_uses_the_query_and_filter(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}))
    collect_scope(_client(tmp_path), CARDS, s, graded=True)
    params = route.calls[0].request.url.params
    assert params["q"] == "Miraidon ex 253 PSA" and params["filter"] == "conditionIds:{2750}"
    (tmp_path / "b").mkdir()
    no_filter = Settings(_env_file=None, data_root=tmp_path / "b", graded_search_filter="")
    collect_scope(_client(tmp_path / "b"), CARDS, no_filter, graded=True)
    assert "filter" not in route.calls[-1].request.url.params


@respx.mock
def test_galleries_add_photos_stop_at_the_cap_and_skip_dead_listings(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"total": 3, "itemSummaries": [
        _summary(1), _summary(2), _summary(3, title="Miraidon ex 253/198 Hyper Rare")]}))
    collect_scope(_client(tmp_path), CARDS, s)
    gallery = {**_summary(1), "additionalImages": [{"imageUrl": "https://i.ebayimg.com/images/g/1b/s-l500.jpg"}]}
    route = respx.get(url__startswith=ITEM).mock(side_effect=[httpx.Response(200, json=gallery), httpx.Response(404)])
    assert collect_galleries(_client(tmp_path, cap=1), s) == 0          # cap already spent by the search
    assert collect_galleries(_client(tmp_path / "x", cap=10), s) == 2 and route.call_count == 2
    assert collect_galleries(_client(tmp_path / "y", cap=10), s) == 0
    df = read_ebay_raw(s.raw_ebay_dir)
    assert sorted(df[df.item_id == "1"].position) == [0, 1] and "3" in set(df.item_id)
    statuses = [json.loads(l)["status"] for l in (s.raw_ebay_dir / "galleries.jsonl").read_text().splitlines()]
    assert sorted(statuses) == ["missing", "ok"]
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** to the Interfaces block. The ledger file is per `CallLedger` path, so each `_client` in the last test starts its own budget; galleries never touch listing 3 (no grade).
- [ ] **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): graded sweep, deeper paging, re-sweeps and galleries"`.

---

### Task 3: Phase A live run — collect, fetch and the rules-v1 baseline

No code. Every number goes under "Task 3" in the results file.

- [ ] **Step 1:** `.venv/bin/cardlab env-check`. Both names must report `True`; if not, stop and ask the owner.
- [ ] **Step 2: Check the graded filter (one call).** In a Python shell, run `EbayClient.search("Miraidon ex 253 PSA", limit=50, filter="conditionIds:{2750}")`. If it errors or returns no items, set `CARDLAB_GRADED_SEARCH_FILTER=` for the rest of this plan and record it.
- [ ] **Step 3: Collect.**

```bash
.venv/bin/cardlab collect --graded
.venv/bin/cardlab collect
.venv/bin/cardlab ingest
.venv/bin/cardlab galleries
```

If the daily cap stops a command, record calls used and continue with Task 4. Re-run the stopped command after 00:00 UTC; each is resumable.
- [ ] **Step 4: Fetch and process (rules v1).**

```bash
.venv/bin/cardlab fetch --limit-per-card 25
.venv/bin/cardlab ingest && .venv/bin/cardlab process && .venv/bin/cardlab dataset
cp ../data/cardlab/measured.parquet ../data/cardlab/measured_rules_v1.parquet
```

- [ ] **Step 5: Record** in the results file:
  - listings and photos per source;
  - PSA listings by grade (8 / 9 / 10), collected and downloaded;
  - registration overall, by holder and, for slabs, by grader;
  - labelled listings with a usable photo, by grade;
  - eBay calls used;
  - disk free.
- [ ] **Step 6: Commit** — `git add docs && git commit -m "docs(cardlab): stage 2 phase A numbers"`.

---

### Task 4: True card shape and rules v2 for the card's own outline

**Files:**
- Modify: `cardlab/geometry.py`, `cardlab/synth.py`, `cardlab/register.py`
- Create: `tests/cardlab/test_geometry_stage2.py`, `tests/cardlab/test_register_v2.py`

**Interfaces:**
- Produces `geometry.true_aspect_error(quad: np.ndarray, image_shape: tuple, target: float = CARD_ASPECT, focal_range: tuple[float, float] = (0.6, 2.0)) -> float`. `quad` is TL, TR, BR, BL by image position. It returns the relative error `|w/h − target| / target` of the outline's real proportions. Algorithm (Zhang and He, whiteboard scanning), with the principal point at the image centre `(u0, v0)`:

```text
m1, m2, m3, m4 = homogeneous TL, TR, BL, BR            # note the order: m3 is BL, m4 is BR
k2 = ((m1 × m4) · m3) / ((m2 × m4) · m3)
k3 = ((m1 × m4) · m2) / ((m3 × m4) · m2)
n2 = k2·m2 − m1 ;  n3 = k3·m3 − m1
if |n2[2]| > 1e-9 and |n3[2]| > 1e-9:
    f² = −[(n2x·n3x − (n2x·n3z + n2z·n3x)·u0 + n2z·n3z·u0²) + (n2y·n3y − (n2y·n3z + n2z·n3y)·v0 + n2z·n3z·v0²)] / (n2z·n3z)
A = [[f,0,u0],[0,f,v0],[0,0,1]] ;  B = A⁻ᵀA⁻¹
w/h = sqrt((n2ᵀ B n2) / (n3ᵀ B n3))
```

  When `f² > 0`, use that `f`. Otherwise return the smallest error over 15 values of `f` spread evenly between `focal_range[0]` and `focal_range[1]` times the image's long side (plan clarification 1). A landscape outline (`w > h`) is compared against `1 / target`'s mirror: use `min(err(w/h), err(h/w))`.
- Produces `synth.project_rect(w_mm: float, h_mm: float, pitch_deg: float, yaw_deg: float, roll_deg: float, focal_px: float, canvas: tuple[int, int], card_px: int = 800) -> np.ndarray`. This is a pinhole projection of a `w_mm × h_mm` rectangle centred on the optical axis at distance `focal_px × h_mm / card_px`, rotated by `Rz(roll) · Ry(yaw) · Rx(pitch)`. It returns TL, TR, BR, BL as `float32`.
- Produces `synth.place_camera(card, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0, focal_px=1300.0, card_px=800, canvas=(1600, 1600), bg_bgr=(60, 90, 60)) -> Scene`. It warps `card` onto the projected quad and returns `scene.quad` = that quad.
- Produces, in `register.find_card_quad`, rules v2 when `settings.registration_rules == "v2"`:
  - the angle gate uses `raw_angle_tol_deg`;
  - right after the convexity check and before every other gate, any corner closer than `edge_margin_px` to the image border (or outside it) returns `"cut_off"`;
  - the area gate uses `area_ratio_max_v2`;
  - the aspect gate uses `true_aspect_error(quad, img.shape[:2], settings.card_aspect, settings.focal_range) <= settings.aspect_tol`.

  Rules v1 are unchanged byte for byte in behaviour.

- [ ] **Step 1: Write the failing tests**

```python
# tests/cardlab/test_geometry_stage2.py
import pytest
from cardlab.geometry import true_aspect_error
from cardlab.synth import project_rect

CANVAS = (1600, 1600)


@pytest.mark.parametrize("pitch,yaw,roll,f", [
    (0, 0, 0, 1300), (25, 0, 0, 1300), (40, 0, 0, 1100), (0, 35, 0, 2600), (35, 10, 20, 1300), (40, -25, -30, 2000)])
def test_tilted_card_is_card_shaped(pitch, yaw, roll, f):
    assert true_aspect_error(project_rect(63, 88, pitch, yaw, roll, f, CANVAS), CANVAS) <= 0.02


def test_flat_slab_is_not_card_shaped_but_is_slab_shaped():
    q = project_rect(81, 135, 0, 0, 0, 1300, CANVAS)
    assert true_aspect_error(q, CANVAS) > 0.15
    assert true_aspect_error(q, CANVAS, target=81 / 135) <= 0.02


def test_landscape_card_counts():
    assert true_aspect_error(project_rect(63, 88, 10, 5, 90, 1300, CANVAS), CANVAS) <= 0.02
```

```python
# tests/cardlab/test_register_v2.py
import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import find_card_quad, register_photo
from cardlab.synth import place, place_camera, render_card, to_asset

V1 = Settings(_env_file=None)
V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


@pytest.mark.parametrize("pitch,yaw,f", [(30, 0, 1300), (25, 10, 1300)])
def test_tilted_card_fails_v1_and_registers_under_v2(pitch, yaw, f):
    scene = place_camera(CARD, pitch_deg=pitch, yaw_deg=yaw, focal_px=f)
    assert find_card_quad(scene.image, V1)[3] in {"aspect", "angle"}
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.holder == "none"
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_card_cut_off_by_the_photo_edge_is_refused():
    scene = place(CARD)
    x0 = int(scene.quad[:, 0].min()) + 40
    assert find_card_quad(np.ascontiguousarray(scene.image[:, x0:]), V2)[3] == "cut_off"


def test_plain_slab_shape_is_still_not_a_card():
    blank = np.full((1350, 810, 3), 200, np.uint8)
    scene = place(blank)
    assert find_card_quad(scene.image, V2)[3] == "aspect"


def test_v1_is_unchanged_on_a_flat_card():
    scene = place(CARD, angle_deg=7.0)
    a, b = find_card_quad(scene.image, V1), find_card_quad(scene.image, V2)
    assert a[3] is None and b[3] is None and np.abs(a[0] - b[0]).max() <= 0.5
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** to the Interfaces block. `place_camera` uses `cv2.getPerspectiveTransform` from the card's corners to the projected quad, and the same alpha-composite path as `place`.
- [ ] **Step 4: Run** → PASS; full suite PASS (slice 1 registration tests unchanged).
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): true card shape from tilted corners; registration rules v2"`.

---

### Task 5a: Flag listings from other sets (rev 3)

> **Rev 3 (2026-11-17, owner-approved).** Real-data evidence: 752 of 3,082 downloaded PSA 8/9/10 listings (24 %) have titles naming another set (Japanese SV1V/SV1S/SV1a, Sword & Shield, Destined Rivals, Paldean Fates …). 89 of the 379 "usable" graded listings are among them. `identity_score` does not separate them (median 0.61 vs 0.71; every one is above 0.5), so the title is the defence. Run this task before Task 5b.

**Files:**
- Modify: `cardlab/sources.py`, `cardlab/collect.py`, `cardlab/dataset.py`
- Create: `tests/cardlab/test_sources_stage2.py`

**Interfaces:**
- Produces `sources.OTHER_SET: re.Pattern`, exactly:

```python
_OTHER_SET_CODES = r"PAL|OBF|PAR|MEW|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT"
OTHER_SET = re.compile(
    r"\b(?:" + _OTHER_SET_CODES + r")\s*EN\b"
    r"|PALDEA EVOLVED|OBSIDIAN FLAMES|PARADOX RIFT|PALDEAN FATES|TEMPORAL FORCES|TWILIGHT MASQUERADE"
    r"|SHROUDED FABLE|STELLAR CROWN|SURGING SPARKS|PRISMATIC EVOLUTION|JOURNEY TOGETHER|DESTINED RIVALS"
    r"|BLACK BOLT|WHITE FLARE|\bPOKEMON 151\b|\bSV ?151\b"
    r"|\bJP\b|\bJPN\b|JAPANESE|\bSV1[VSA]\b|\bSV-P\b|CHINESE|KOREAN"
    r"|\bSWSH\b|SWORD\s*(?:&|AND)\s*SHIELD",
    re.IGNORECASE,
)
```

- Produces `sources.other_set_title(title: object) -> bool` (`False` for `None`).
- `collect._match_confidence(title, local_id)` returns `"mismatch"` when `other_set_title(title)`, before any number check.
- `sources._listing_rows` and `sources._sale_rows` set `match_confidence = "mismatch"` on rows whose title is another set, so rows collected before this task are re-flagged at the next `ingest`.
- `dataset.build_labels(corpus)` emits no label row for a corpus row whose `match_confidence == "mismatch"`, when that column exists. ("Flag, never drop": the photo stays in the corpus and manifest; it just carries no training label.)

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_sources_stage2.py
import pandas as pd
import pytest
from cardlab.collect import _match_confidence
from cardlab.dataset import build_labels
from cardlab.sources import other_set_title


@pytest.mark.parametrize("title", [
    "2023 Pokemon SV1V Japanese Pachirisu Art Rare 084/078 PSA 10",
    "2025 POKEMON DRI EN-DESTINED RIVALS ULTRA RARE #218 ARVEN'S MABOSSTIFF EX PSA 10",
    "2022 POKEMON SWORD & SHIELD BRILLIANT STARS #147 PROFESSOR'S RESEARCH-HOLO PSA 9",
    "GRADED PSA 9 2024 Pokemon PAF EN Kingambit Shiny Rare #187",
    "PSA 10 Pokemon Quaquaval ex CSV2C-154/128 SAR S-Chinese 2025 Holo Gem Mint",
    "Pokemon TCG 2020 SWSH Professor's Research F/A Trainer #201/202 PSA 9 Mint",
])
def test_other_sets_are_flagged(title):
    assert other_set_title(title) is True


@pytest.mark.parametrize("title", [
    "2023 POKEMON SVI EN-SCARLET & VIOLET #248 IRON TREADS EX PSA 10",
    "PSA 10 Gardevoir ex 245/198 Special Illustration Rare Scarlet & Violet Brand New",
    "2023 Pokemon Scarlet & Violet Illustration Rare Fidough #213 PSA 9 Card",
    "Miraidon ex 253/198 Scarlet & Violet Base Set Hyper Rare PSA 8",
    None,
])
def test_sv01_titles_are_not_flagged(title):
    assert other_set_title(title) is False


def test_other_set_title_is_a_mismatch_even_with_the_right_number():
    assert _match_confidence("2023 Pokemon SV1V Japanese Miraidon 253/198 PSA 10", "253") == "mismatch"
    assert _match_confidence("Miraidon ex 253/198 Scarlet & Violet PSA 10", "253") == "high"


def test_mismatch_rows_get_no_label():
    corpus = pd.DataFrame({
        "photo_id": ["a", "b"], "card_id": ["sv01-253"] * 2, "grader": ["PSA", "PSA"],
        "grade_raw": [10.0, 9.0], "grade_source": ["title", "title"], "raw_condition": [None, None],
        "label_source_rank": [3, 3], "match_confidence": ["high", "mismatch"],
    })
    assert build_labels(corpus).photo_id.tolist() == ["a"]
```

If `build_labels` needs columns this fixture lacks, add them with null values and say so in the report; do not change the asserted ids.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** to the Interfaces block. **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Live re-flag.** `.venv/bin/cardlab ingest && .venv/bin/cardlab dataset`. No eBay calls. Record under "Task 5a" in the results file: PSA 8/9/10 listings downloaded, total and flagged `mismatch`, by grade; and listings with a usable photo, by grade, excluding flagged ones.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): flag listings whose title names another set"`.

---

### Task 5b: Slabs — find the card directly (rev 3)

> **Rev 3 (2026-11-17, owner-approved). This replaces rev 2's Task 5** (holder outline → `find_inner_card` with per-grader inset ranges). Evidence from 50 random failed PSA slab photos (contact sheets reviewed by the owner):
> - About 40 % fail because the slab **fills the photo** (sellers crop tight), so the foreground mask is the whole frame and the "outline" is the photo's own edge; about 20 % because the mask **leaks into a textured background** (wood, cloth, stands). Both break before any slab code runs, so an outer-outline-first design can only fix the remaining ~40 %, and Task 4's `cut_off` gate would reject the tight crops outright.
> - In nearly every photo the **card itself has a crisp edge** against the slab's well. A prototype that searches the whole photo for the largest card-shaped quadrilateral found the card in 35 of 50, at 0.07 s a photo.
> - Rev 2's `place_in_slab` drew the card's border (205, 205, 205) on a slab body of (205, 205, 210), so the card's edge was invisible. That is fixed below with a dark well.

**Files:**
- Modify: `cardlab/synth.py`, `cardlab/register.py`, `cardlab/cli.py`
- Create: `cardlab/slabbench.py`, `tests/cardlab/test_register_slab.py`, `tests/cardlab/test_slabbench.py`

**Interfaces:**
- Produces `synth.Scene.holder_quad: np.ndarray | None = None` (new trailing field) and `synth.place_in_slab(card: np.ndarray | None, grader="PSA", pitch_deg=0.0, roll_deg=0.0, glare=False, focal_px=2000.0, canvas=(1800, 1800), bg_bgr=(60, 90, 60), fill_frame=False, bg_texture=False, seed=0) -> Scene`.
  - Scale: the card is resized so the slab's 135 mm side is 70 % of the canvas's shorter side, then the flat slab is projected through a pinhole camera (`focal_px`, principal point at the canvas centre) after rotating it by `pitch_deg` about the horizontal axis and `roll_deg` about the vertical axis (as `place_camera` does).
  - Slab: **opaque** 81 × 135 mm, body `(205, 205, 210)`, a dark `(40, 40, 40)` 2 px outer edge, a moulded ridge line `(170, 170, 175)` 3 mm inside the edge, and a white label block 75 × 22 mm starting 5 mm from the top with black bars.
  - Card: 9 mm from each side and 13 mm from the bottom, in a **well** `(90, 90, 95)` that extends 1.5 mm beyond the card on every side.
  - `card=None` draws the slab and label with no well and no card; `quad` is then all zeros.
  - `glare=True` adds a white (255) band 12 mm wide crossing the card's right edge diagonally.
  - `bg_texture=True` draws 120 random lines (seeded by `seed`, widths 1–5 px, colours 40–200 per channel) over the background before the slab.
  - `fill_frame=True` crops the result to the slab's bounding box, so the slab touches all four photo edges; quads are shifted to match.
  - Returns `quad` (the card), `holder="slab"`, `holder_quad` (the slab).
- Produces `register.find_outer_quad(img, settings) -> tuple[np.ndarray | None, float, float, str | None, str]`: identical to `find_card_quad` plus `shape` ∈ {`"card"`, `"slab"`, `"toploader"`}. Under rules v2, an outline that fails the card check but has `true_aspect_error` within `aspect_tol` of `settings.slab_aspect` (or `settings.toploader_aspect`) returns `reason=None` and that shape. `find_card_quad` keeps its 4-tuple and behaviour (progress Ruling R4). Tasks 6 and 7 monkeypatch this function; keep the name and tuple.
- Produces `register.find_card_direct(img: np.ndarray, settings: Settings) -> tuple[np.ndarray | None, str | None]` → `(quad, reason)`, `reason ∈ {None, "multi_card", "no_card_quad"}`. Algorithm (prototype-tested; constants are starting values the builder may tune only by measuring on Task 5b Step 5's benchmark, recording each change):
  1. Work at long side 900 px. Grey → `bilateralFilter(d=7, sigmaColor=40, sigmaSpace=7)`. Glare mask: Lab `L > 250`, dilated by an 11 × 11 kernel.
  2. For each Canny pair `(30, 90)`, `(50, 150)`, `(80, 200)`: edges, zeroed inside the glare mask, dilated 3 × 3; `findContours(RETR_LIST)`.
  3. Per contour: convex hull; keep hulls covering 3 %–92 % of the image. `approxPolyDP` on the hull with ε = 0.01, 0.02, 0.03, 0.05 × perimeter until it gives 4 points; else skip.
  4. Coarse corners: for each of the 4 sides, fit a line (`cv2.fitLine`, `DIST_HUBER`) to hull-boundary points (densified to 1 px spacing) lying between 15 % and 85 % along the side and within 4 % of the side's length from it; intersect neighbouring lines. This keeps rounded corners from pulling the quad in.
  5. Keep the quad when, scaled back to source pixels: `true_aspect_error(quad, img.shape[:2], settings.card_aspect, settings.focal_range) <= settings.aspect_tol`; opposite sides differ in length by at most 1.35×; at least 70 % of 240 points sampled along its sides (60 per side, from 5 % to 95 % of each side) have an edge pixel within 3 px (working resolution); every corner is at least `edge_margin_px` inside the image.
  6. **Lots:** if two or more kept quads that do not overlap (intersection under 5 % of the smaller) each have at least 40 % of the largest's area → `(None, "multi_card")`.
  7. **Choose:** start from the largest kept quad. While a smaller kept quad lies inside it with all four side insets between 0.4 and 2.2 mm (millimetres from the outer quad's width ÷ 63), move to the largest such quad. This steps from the slab's well to the card, but not from the card to its art frame (about 3 mm in).
  8. Refine with slice 1's `_refine_sides` in a band of ±1.5 % of the card's long side, intersect, and return. Nothing kept → `(None, "no_card_quad")`.
- Produces the new trailing parameters `register_photo(img, pristine, holder_hint, settings, grader_hint: str | None = None, segmenter=None)` (Task 6 uses `segmenter`). Under rules v2:

```text
outer, _, _, reason, shape = find_outer_quad(img, settings)
slabby = grader_hint is not None or holder_hint == "slab" or shape in ("slab", "toploader")
if slabby and reason not in ("multi_card", "no_foreground"):
    quad, why = find_card_direct(img, settings)
    if quad is found  -> card = quad; holder = "slab" if (grader_hint or holder_hint == "slab" or shape == "slab")
                         else "toploader" if shape == "toploader" else (_holder_outside(img, quad, settings) or "none")
    elif why == "multi_card" -> fail "multi_card"
    elif reason is None and shape != "card" -> slice 1 find_inner_quad(img, outer, settings) path
    else -> fail "holder_no_inner_quad"
else:
    the rules-v2 path from Task 4, unchanged
```

  Rules v1 take the slice 1 path untouched. Registration then continues as today (portrait, orientation, back, identity, quality).
- Produces `slabbench.sample_failed_slabs(measured: pd.DataFrame, n: int = 200, seed: int = 0) -> pd.DataFrame`: rows with `ingest_ok` true, `duplicate_of` null, `grader == "PSA"`, `grade_source == "title"`, `holder == "slab"`, a non-null `register_reason`, and `match_confidence != "mismatch"`; then `sample(min(n, len), random_state=seed)`.
- Produces `slabbench.run_slab_bench(settings: Settings, baseline: Path, n: int = 200, seed: int = 0) -> dict` → `{"n", "found", "share", "median_identity_found_fronts", "reasons": {reason: count}}`. It runs `register_photo(img, pristine, "slab", settings, grader_hint=row.grader)` with `registration_rules="v2"` on each sampled photo ("found" = `register_quality >= 0.6`), and writes `dataset/slab_bench.html`: every sampled photo as a thumbnail at most 300 px wide with the found quad drawn, found ones first, then misses with their reason.
- Produces CLI `cardlab slab-bench BASELINE [--n 200] [--seed 0]`, printing the dict.

A working prototype of steps 1–7 (reference only) is at `.superpowers/sdd/2026-11-17-cardlab-stage-2/rev3-prototype-direct.py`. It differs from this spec in two ways: it uses a plain opposite-side ratio instead of `true_aspect_error`, and it does no refinement or lot check.

- [ ] **Step 1: Write the failing tests**

```python
# tests/cardlab/test_register_slab.py
import numpy as np
import pytest
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import find_card_direct, register_photo
from cardlab.synth import place, place_in_slab, render_card, to_asset

V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


@pytest.mark.parametrize("pitch,roll", [(0, 0), (0, 6), (25, 0), (20, -8)])
def test_card_inside_an_opaque_slab_is_found(pitch, roll):
    scene = place_in_slab(CARD, pitch_deg=pitch, roll_deg=roll)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and r.holder == "slab"
    assert np.abs(r.quad - scene.quad).max() <= 4.0


def test_slab_filling_the_whole_photo_is_found():
    scene = place_in_slab(CARD, fill_frame=True)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 4.0


def test_slab_on_a_textured_background_is_found():
    scene = place_in_slab(CARD, roll_deg=5, bg_texture=True)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 4.0


def test_glare_on_the_plastic_is_not_taken_for_the_card_edge():
    scene = place_in_slab(CARD, glare=True)
    r = register_photo(scene.image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_reason is None and np.abs(r.quad - scene.quad).max() <= 4.0


def test_the_well_is_not_taken_for_the_card():
    scene = place_in_slab(CARD)
    quad, reason = find_card_direct(scene.image, V2)
    assert reason is None and np.abs(quad - scene.quad).max() <= 4.0


def test_unknown_grader_still_finds_the_card_in_a_slab():
    scene = place_in_slab(CARD, roll_deg=4)
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.holder == "slab"


def test_empty_slab_is_refused():
    r = register_photo(place_in_slab(None).image, None, "slab", V2, grader_hint="PSA")
    assert r.quad is None and r.register_reason == "holder_no_inner_quad"


def test_three_slabs_in_one_photo_are_a_lot():
    a, b, c = (place_in_slab(CARD, canvas=(1800, 1800)).image for _ in range(3))
    strip = np.hstack([a, b, c])
    r = register_photo(strip, REF, "slab", V2, grader_hint="PSA")
    assert r.quad is None and r.register_reason == "multi_card"


@pytest.mark.parametrize("holder", ["sleeve", "toploader"])
def test_sleeves_and_toploaders_still_register_under_v2(holder):
    scene = place(CARD, angle_deg=4.0, holder=holder)
    r = register_photo(scene.image, REF, "unknown", V2)
    assert r.register_reason is None and r.holder == holder and np.abs(r.quad - scene.quad).max() <= 3.0
```

```python
# tests/cardlab/test_slabbench.py
import pandas as pd
from cardlab.slabbench import sample_failed_slabs


def test_sample_keeps_only_failed_psa_slabs_from_sv01_titles():
    base = dict(ingest_ok=True, duplicate_of=None, grader="PSA", grade_source="title",
                holder="slab", register_reason="aspect", match_confidence="high")
    rows = [dict(base, photo_id=f"ok{i}") for i in range(5)] + [
        dict(base, photo_id="registered", register_reason=None),
        dict(base, photo_id="bare", holder="none"),
        dict(base, photo_id="cgc", grader="CGC"),
        dict(base, photo_id="japanese", match_confidence="mismatch"),
        dict(base, photo_id="dupe", duplicate_of="x"),
    ]
    out = sample_failed_slabs(pd.DataFrame(rows), n=3, seed=0)
    assert len(out) == 3 and set(out.photo_id) <= {f"ok{i}" for i in range(5)}
    assert len(sample_failed_slabs(pd.DataFrame(rows), n=50)) == 5
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** to the Interfaces block. If a synthetic test fails, measure and report each corner's error against `scene.quad` before changing any constant; never loosen a test.
- [ ] **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Real-photo benchmark.** `.venv/bin/cardlab slab-bench ../data/cardlab/measured_rules_v1.parquet --n 200 --seed 0`. Record the dict under "Task 5b" in the results file, with the path to `slab_bench.html`. **Target: `share >= 0.50`** on these 200 photos that all fail today (the rest go to SAM in Task 6). Below target is reported, not a stop. If you tune a constant, re-run the benchmark and the full suite, and record before and after.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): find the card directly inside slabs (rules v2)"`.

---

### Task 6: Segmentation fallback (SAM 2.1)

**Files:**
- Create: `cardlab/segment.py`, `tests/cardlab/fakes_stage2.py`, `tests/cardlab/test_segment.py`
- Modify: `cardlab/register.py`

**Interfaces:**
- Produces `segment.Segmenter` (a `typing.Protocol`): attribute `name: str`; method `masks(img: np.ndarray) -> list[np.ndarray]` (boolean H × W, image resolution).
- Produces `segment.Sam2Segmenter(checkpoint: str, device: str | None = None, points_per_side: int = 16)`. It loads lazily on the first `masks` call, inside the method. The image is downscaled so its long side is at most 1024 before segmenting, and the masks are upscaled back. The device is `mps` when available, else `cpu`. Use the official `sam2` package's automatic mask generator or `transformers`' SAM 2 support, whichever installs cleanly; record which in the results file.
- Produces `segment.card_from_masks(masks: list[np.ndarray], image_shape: tuple, settings: Settings) -> tuple[np.ndarray | None, str, str | None]`, returning `(quad, holder, reason)`.
  - **Per mask:** take the largest external contour. Fit one line per side to its points, excluding the 15 % of each side nearest the corners, and intersect them, so rounded corners do not pull the outline in.
  - **Keep a mask when:** its true shape is card-, slab- or toploader-shaped within `aspect_tol`; it covers 5 %–99.5 % of the image with every corner at least `edge_margin_px` inside; and the mask fills at least 0.90 of its quad.
  - **Lots:** if two or more card-shaped masks that do not overlap are each at least 40 % of the largest's area, return `(None, "unknown", "multi_card")`.
  - **Choosing the card:** if a card-shaped mask sits at least 95 % inside a larger kept mask, take the innermost card-shaped mask, with `holder` from `register._classify_insets` on the insets in mm. Otherwise take the largest card-shaped mask with `holder="none"`.
  - **Nothing kept:** `(None, "unknown", "no_card_mask")`.
- Produces `register.Registration.register_method: str = "rules"` (new trailing field). `register_photo(..., segmenter=s)` calls `card_from_masks(s.masks(img), ...)` only when the rules fail with a reason other than `multi_card`, `cut_off` or `no_foreground`. The result is refined with the slice 1 line-fit (±1.5 % band), and the rest of registration runs as normal with `register_method="sam"`. Rev 3: a card found by Task 5b's `find_card_direct` gets `register_method="direct"`; every other rules success stays `"rules"`. Add one test to `tests/cardlab/test_segment.py`: `register_photo(place_in_slab(CARD).image, REF, "slab", V2, grader_hint="PSA").register_method == "direct"`.
- Produces, in `tests/cardlab/fakes_stage2.py`:
  - `card_mask(shape, quad, radius_frac=3 / 88) -> np.ndarray`: a rounded-rectangle card silhouette warped onto `quad`;
  - `FakeSegmenter(masks: list[np.ndarray])`, with `name = "fake"`, `calls: int`, and `masks(img)` returning the stored masks.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_segment.py
import subprocess, sys
import numpy as np
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import register_photo
from cardlab.segment import card_from_masks
from cardlab.synth import place_camera, place_in_slab, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeSegmenter, card_mask

V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


def test_tilted_card_mask_gives_the_card_corners():
    scene = place_camera(CARD, pitch_deg=30)
    bg = np.ones(scene.image.shape[:2], bool)
    quad, holder, reason = card_from_masks([bg, card_mask(scene.image.shape, scene.quad)], scene.image.shape, V2)
    assert reason is None and holder == "none" and np.abs(quad - scene.quad).max() <= 3.0


def test_nested_masks_give_the_innermost_card_and_the_holder():
    scene = place_in_slab(CARD)
    masks = [card_mask(scene.image.shape, scene.holder_quad, radius_frac=0.02), card_mask(scene.image.shape, scene.quad)]
    quad, holder, reason = card_from_masks(masks, scene.image.shape, V2)
    assert reason is None and holder == "slab" and np.abs(quad - scene.quad).max() <= 3.0


def test_two_cards_side_by_side_are_a_lot():
    a = np.array([[100, 100], [600, 100], [600, 798], [100, 798]], np.float32)
    shape = (1000, 1400, 3)
    _, _, reason = card_from_masks([card_mask(shape, a), card_mask(shape, a + [700, 0])], shape, V2)
    assert reason == "multi_card"


def test_segmenter_only_runs_when_the_rules_fail():
    scene = place_camera(CARD, pitch_deg=5)
    seg = FakeSegmenter([card_mask(scene.image.shape, scene.quad)])
    r = register_photo(scene.image, REF, "unknown", V2, segmenter=seg)
    assert r.register_method == "rules" and seg.calls == 0


def test_segmenter_rescues_a_photo_the_rules_reject(monkeypatch):
    import cardlab.register as reg
    scene = place_camera(CARD, pitch_deg=20)
    monkeypatch.setattr(reg, "find_outer_quad", lambda img, s: (None, 0.0, 0.0, "aspect", "card"))
    seg = FakeSegmenter([card_mask(scene.image.shape, scene.quad)])
    r = register_photo(scene.image, REF, "unknown", V2, segmenter=seg)
    assert r.register_reason is None and r.register_method == "sam" and seg.calls == 1
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_importing_segment_does_not_load_torch():
    code = "import sys, cardlab.segment, cardlab.register; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** to the Interfaces block.
- [ ] **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Try the real model on 20 photos.** Pick 20 real photos whose `register_reason` in `measured.parquet` is `aspect` or `holder_no_inner_quad`, and run `Sam2Segmenter(settings.sam_checkpoint)` plus `card_from_masks` on each. Record in the results file:
  - seconds per photo;
  - how many give a quad;
  - the package used;
  - device.

  If the tiny checkpoint finds a quad on fewer than half of the 20, try `facebook/sam2.1-hiera-small` on the same 20 and set `sam_checkpoint` to whichever finds more (the design leaves the size to the builder). If loading fails, record the error and stop to ask the owner.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): SAM 2.1 card-finding fallback"`.

---

### Task 7: Pipeline wiring, the correctness check, the audit page, and adoption

**Files:**
- Modify: `cardlab/pipeline.py`, `cardlab/cli.py`, `cardlab/config.py` (Step 7 only)
- Create: `cardlab/regcheck.py`, `tests/cardlab/test_regcheck.py`, `tests/cardlab/test_pipeline_stage2.py`

**Interfaces:**
- Produces `pipeline.process_photo(img, pristine, holder_hint, settings, grader_hint: str | None = None, segmenter=None)`. `photo_columns` adds `register_method`.
- Produces `pipeline.run(settings, segmenter=None, workers: int | None = None)`. `workers=0` runs the first pass in-process (used by tests and for debugging); `None` keeps slice 1's pool. The first pass runs the rules, passing each corpus row's `grader` as `grader_hint`. When `segmenter` is given, a second, single-process pass re-runs `process_photo(..., segmenter=segmenter)` on photos whose `register_reason` is not `multi_card`, `cut_off` or `no_foreground`. Results are cached in `sam_cache.jsonl` (`sha256`, checkpoint, quad or null, holder, reason), so a re-run skips cached photos.
- Produces `regcheck.registration_check(baseline: pd.DataFrame, candidate: pd.DataFrame) -> dict`.
  - Inputs are measured tables keyed by `photo_id`.
  - "New" means `register_quality >= 0.6` in `candidate` but not in `baseline`.
  - It uses front photos (`is_back` false) with a non-null `identity_score`.
  - It returns `n_baseline`, `n_new`, `median_baseline`, `median_new`, `share_new_below_0_3` and `passes` (`|median_new − median_baseline| <= 0.05` and `share_new_below_0_3 <= 0.05`).
  - It also returns `by_method`, the same dict per `register_method`, and `registration` with the shares overall, on **focus photos** (rev 3: `position == 0` and `match_confidence != "mismatch"`, when those columns exist), by `holder`, and for slabs by grader.
- Produces `regcheck.write_registration_audit(settings, baseline: pd.DataFrame, candidate: pd.DataFrame, per_bucket: int = 20, seed: int = 0) -> Path` → `dataset/registration_audit.html`. It shows thumbnails at most 400 px across, with the outline drawn, for each `register_method` among the new successes and for each remaining failure reason, plus the check's table.
- Produces CLI: `cardlab process [--rules v1|v2] [--segment/--no-segment]` (defaults from `Settings`), and `cardlab regcheck BASELINE CANDIDATE` (paths to measured Parquet files), which prints the dict and writes the audit page.

- [ ] **Step 1: Write the failing tests**

```python
# tests/cardlab/test_regcheck.py
import pandas as pd
from cardlab.regcheck import registration_check


def _t(rows):
    return pd.DataFrame(rows, columns=["photo_id", "register_quality", "is_back", "identity_score", "register_method", "holder", "grader"])


def test_new_successes_that_look_like_the_card_pass():
    base = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [("n1", 0.0, False, None, "rules", "unknown", None)])
    cand = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [("n1", 0.8, False, 0.68, "sam", "slab", "PSA")])
    out = registration_check(base, cand)
    assert (out["n_new"], out["passes"]) == (1, True) and out["by_method"]["sam"]["n_new"] == 1


def test_new_successes_on_the_wrong_shape_fail():
    base = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [(f"n{i}", 0.0, False, None, "rules", "unknown", None) for i in range(10)])
    cand = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [(f"n{i}", 0.8, False, 0.2, "rules", "none", None) for i in range(10)])
    out = registration_check(base, cand)
    assert out["passes"] is False and out["share_new_below_0_3"] == 1.0
```

```python
# tests/cardlab/test_pipeline_stage2.py
import cv2
import pandas as pd
from cardlab.config import Settings
from cardlab.pipeline import run
from cardlab.synth import place_camera, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeSegmenter, card_mask


def test_second_pass_only_touches_failures_and_is_cached(tmp_path, monkeypatch):
    s = Settings(_env_file=None, data_root=tmp_path, registration_rules="v2")
    s.photos_dir.mkdir(parents=True); (s.pristine_dir / "sv01").mkdir(parents=True)
    ok, hard = place_camera(render_card(), pitch_deg=5), place_camera(render_card(), pitch_deg=20)
    cv2.imwrite(str(s.photos_dir / "a.png"), ok.image); cv2.imwrite(str(s.photos_dir / "b.png"), hard.image)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    pd.DataFrame({"photo_id": ["x:1:0", "x:2:0"], "card_id": ["sv01-253"] * 2, "card_set_id": ["sv01"] * 2,
                  "card_local_id": ["253"] * 2, "holder_seed": ["unknown"] * 2, "grader": [None, None],
                  "sha256": ["a", "b"], "local_path": [str(s.photos_dir / "a.png"), str(s.photos_dir / "b.png")],
                  "ingest_ok": [True, True]}).to_parquet(s.corpus_path)
    import cardlab.register as reg
    real = reg.find_outer_quad
    monkeypatch.setattr(reg, "find_outer_quad", lambda img, st: (None, 0.0, 0.0, "aspect", "card") if img.shape == hard.image.shape and (img == hard.image).all() else real(img, st))
    seg = FakeSegmenter([card_mask(hard.image.shape, hard.quad)])
    measured = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])
    assert measured.register_method.tolist() == ["rules", "sam"] and seg.calls == 1
    run(s, segmenter=seg, workers=0)
    assert seg.calls == 1
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): registration check, audit page, segmentation second pass"`.
- [ ] **Step 6: Live comparison**

```bash
.venv/bin/cardlab process --rules v2 --no-segment
cp ../data/cardlab/measured.parquet ../data/cardlab/measured_rules_v2.parquet
.venv/bin/cardlab regcheck ../data/cardlab/measured_rules_v1.parquet ../data/cardlab/measured_rules_v2.parquet
.venv/bin/cardlab process --rules v2 --segment          # a few hours; resumable through sam_cache.jsonl
cp ../data/cardlab/measured.parquet ../data/cardlab/measured_rules_v2_sam.parquet
.venv/bin/cardlab regcheck ../data/cardlab/measured_rules_v1.parquet ../data/cardlab/measured_rules_v2_sam.parquet
```

Record both outputs in the results file.
- [ ] **Step 7: Adopt or not.**
  - **Rules v2:** change the default of `registration_rules` to `"v2"` only if the rules-only check `passes`.
  - **Segmentation:** change the default of `segment_fallback` to `True` only if `by_method["sam"]` passes.
  - Commit any change as `feat(cardlab): adopt registration rules v2 / segmentation fallback`, and record the decision with its numbers.
  - Re-run `.venv/bin/cardlab process && .venv/bin/cardlab dataset && .venv/bin/cardlab qc` with the adopted defaults.
- [ ] **Step 8: Stop rule.** If registration on **focus photos** (rev 3) is still under 60 %, write that at the top of the results file as the question for the owner, then stop the build. The audit page path goes with it.

---

### Task 8: Make centering measurable on real photos

**Files:**
- Modify: `cardlab/measure.py`, `cardlab/cli.py`
- Create: `cardlab/centering_audit.py`, `tests/cardlab/test_measure_stage2.py`

**Interfaces:**
- Produces `centering_audit.write_centering_audit(settings, n: int = 50, seed: int = 0) -> Path` → `dataset/centering_audit.html`. It covers registered front photos of `plain`-border cards with `centering_reason == "frame_occluded"`. For each it draws the search band and every scanline's chosen step, and gives a per-side table of where the strongest step fell: inside the band, at the band's inner limit, at its outer limit, or none. CLI: `cardlab centering-audit`.
- `measure.measure_photo` keeps its signature.

- [ ] **Step 1: Run the audit first, before writing the fix.** Build the audit module and command (no test needed for an HTML page beyond it rendering), run it, and record the per-side table in the results file.
- [ ] **Step 2: Write the failing robustness tests.** These are the cases real photos showed slice 1 missing:

```python
# tests/cardlab/test_measure_stage2.py
import numpy as np
from cardlab.config import Settings
from cardlab.measure import measure_photo, precision_check
from cardlab.pristine import from_image
from cardlab.register import register_photo
from cardlab.synth import add_glare, place, place_camera, render_card, to_asset

S = Settings(_env_file=None, registration_rules="v2")
REF = from_image(to_asset(render_card()))


def _measure(scene_image):
    reg = register_photo(scene_image, REF, "unknown", S)
    return measure_photo(scene_image, reg, REF, S)


def test_off_centre_80_20_is_measured():
    m = _measure(place(render_card(borders_mm=(4.8, 1.2, 3.0, 3.0))).image)
    assert m.centering_measurable and abs(m.centering_lr - 0.8) <= 0.01


def test_glare_over_part_of_one_border_still_measures():
    scene = place(render_card(borders_mm=(2.5, 3.5, 3.0, 3.0)))
    x0, y0 = scene.quad[0].astype(int)
    m = _measure(add_glare(scene.image, (x0 - 10, y0 + 200, x0 + 60, y0 + 560)))
    assert m.centering_measurable and abs(m.centering_lr - 2.5 / 6.0) <= 0.01


def test_tilted_photo_still_measures():
    m = _measure(place_camera(render_card(borders_mm=(2.5, 3.5, 3.0, 3.0)), pitch_deg=25).image)
    assert m.centering_measurable and abs(m.centering_lr - 2.5 / 6.0) <= 0.01


def test_synthetic_precision_still_passes():
    assert precision_check(n=20, seed=0)["mean_abs_err"] <= 0.005
```

- [ ] **Step 3: Run** → see which fail.
- [ ] **Step 4: Fix by evidence**, in this order, keeping each change only if it raises the share in the audit without failing any test:
  1. If more than half of the strongest steps sit at a band limit, widen the band from ±60 % to ±100 % of the nominal border.
  2. If the found lines are right but the inliers fall short, lower the inlier requirement from 0.6 to 0.4, rejecting scanlines inside glare (`L > 250`) before fitting.
  3. If the steps are consistently offset from the nominal frame, re-derive the pristine frame position. Measure it on the asset before stretching it to the card's shape.

  Record which changed and why.
- [ ] **Step 5: Run** → PASS; full suite PASS. Re-run `process`, `dataset`, `qc`. Record the centering-measurable share on registered photos of plain-border cards: the target is 70 %; if below, record it and continue.
- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): centering measurable on real photos"`.

---

### Task 9: Region embeddings (DINOv3 ConvNeXt-Tiny and SigLIP 2, frozen)

**Files:**
- Create: `cardlab/embed.py`, `tests/cardlab/test_embed.py`
- Modify: `cardlab/register.py` (`from_row`), `cardlab/cli.py` (`embed`), `tests/cardlab/fakes_stage2.py` (add `FakeEncoder`)

**Interfaces:**
- Produces `register.from_row(row: Mapping) -> Registration`. It rebuilds a `Registration` from the stored `quad_xy` (8 floats), `warp_matrix` (9 floats), `native_w`, `native_h`, `orientation`, `holder`, `is_back`, `identity_score`, `aspect_error`, `register_quality`, `register_reason` and `register_method`, which defaults to `"rules"`.
- Produces in `embed.py`:
  - `KIND: dict[str, str]`: every slice 1 region name maps to `"corner"`, `"edge"` or `"surface"`.
  - `prepare_tile(tile: RegionTile) -> np.ndarray`: pixels outside `mask` become `(128, 128, 128)`. Then `corner_tr` is flipped left-right, `corner_bl` up-down, `corner_br` both; `edge_b` is flipped up-down, `edge_l` rotated 90° clockwise, `edge_r` rotated 90° counter-clockwise. Afterwards every corner has the card in its bottom-right quarter and every edge has the card in its lower half.
  - `edge_chunks(strip: np.ndarray) -> list[np.ndarray]`: squares whose side is the strip's height, `ceil(width / height)` of them, evenly spread, with the last one flush with the right end.
  - `Encoder` (a `Protocol`): `model_name: str`; `embed(images: list[np.ndarray]) -> np.ndarray`, returning `n × d` float32 unit-length rows, or shape `(0, 0)` for an empty list.
  - `ModelAccessError(RuntimeError)`.
  - `DinoV3Encoder(model_name: str, device: str | None = None)`, built with `transformers.AutoModel` inside its methods. Crops go in at native size (none is under 48 px), with ImageNet normalisation; the vector is the global average pool of the last feature map (768 numbers for ConvNeXt-Tiny). A gated-model or 401/403 error on load raises `ModelAccessError` with this message: `"Accept the DINOv3 licence at https://huggingface.co/<model_name> and run `huggingface-cli login`, then re-run."`
  - `SiglipEncoder(model_name: str, device: str | None = None)`, reusing `cardprep.embed`'s model loading.
  - `region_vector(tile, encoder) -> np.ndarray`: unit length; for edges, the renormalised mean of the chunk vectors.
  - `embed_photos(photos: pd.DataFrame, tiles: pd.DataFrame, encoder: Encoder, settings: Settings) -> pd.DataFrame` embeds every gradable tile of the given photos, front and back, that is not already cached, and appends to `embeddings/<safe model name>/vectors.npy` and `index.parquet`. It returns the index: `photo_id, tile_name, kind, sha256, model_name, row`. The cache key is `(sha256, tile_name, model_name)`.
  - `run(settings, encoder: Encoder, limit: int | None = None) -> Path` covers photos whose physical-card group has a PSA 8/9/10 point label.
- Produces CLI: `cardlab embed [--model dinov3|siglip] [--limit N]`. On `ModelAccessError` it prints the message and exits with code 2.
- Produces, in `tests/cardlab/fakes_stage2.py`, `FakeEncoder`: `model_name = "fake"`, an `n_images` counter, and `embed` = each image resized to 8 × 8 grey, flattened and normalised.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_embed.py
import subprocess, sys
import cv2, numpy as np, pandas as pd, pytest
from cardlab.config import Settings
from cardlab.embed import KIND, DinoV3Encoder, ModelAccessError, edge_chunks, embed_photos, prepare_tile, region_vector
from cardlab.pipeline import photo_columns, process_photo
from cardlab.register import from_row
from cardlab.regions import REGION_NAMES, RegionTile
from cardlab.synth import place, render_card, two_cards
from tests.cardlab.fakes_stage2 import FakeEncoder


def _tile(name, h, w, card):
    mask = np.zeros((h, w), bool); mask[card] = True
    return RegionTile(name, (0, 0, 1, 1), (0, 0, w, h), min(h, w), np.full((h, w, 3), 200, np.uint8), mask)


def _area(p):
    return np.any(p != 128, axis=2)


def test_kinds_cover_every_region():
    assert set(KIND) == set(REGION_NAMES) and set(KIND.values()) == {"corner", "edge", "surface"}


def test_corners_and_edges_turn_to_one_orientation():
    H, L = slice(50, 100), slice(0, 50)
    for name, where in {"corner_tl": (H, H), "corner_tr": (H, L), "corner_bl": (L, H), "corner_br": (L, L)}.items():
        a = _area(prepare_tile(_tile(name, 100, 100, where)))
        assert a[50:, 50:].all() and not a[:50, :].any() and not a[:, :50].any(), name
    for name, shape, where in [("edge_t", (40, 300), (slice(20, 40), slice(None))), ("edge_b", (40, 300), (slice(0, 20), slice(None))),
                               ("edge_l", (300, 40), (slice(None), slice(20, 40))), ("edge_r", (300, 40), (slice(None), slice(0, 20)))]:
        a = _area(prepare_tile(_tile(name, *shape, where)))
        assert a.shape == (40, 300) and a[20:, :].all() and not a[:20, :].any(), name


def test_edges_are_cut_into_squares():
    strip = (np.arange(74 * 882 * 3) % 251).astype(np.uint8).reshape(74, 882, 3)
    chunks = edge_chunks(strip)
    assert len(chunks) == 12 and all(c.shape == (74, 74, 3) for c in chunks)
    assert np.array_equal(chunks[0], strip[:, :74]) and np.array_equal(chunks[-1], strip[:, -74:])


def test_region_vectors_are_unit_length():
    enc = FakeEncoder()
    assert abs(np.linalg.norm(region_vector(_tile("edge_t", 40, 300, (slice(20, 40), slice(None))), enc)) - 1) < 1e-5 and enc.n_images == 8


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
    assert sorted(index.tile_name) == sorted(REGION_NAMES) and set(index.photo_id) == {"good"}
    before = enc.n_images
    assert len(embed_photos(photos, tiles, enc, s)) == 9 and enc.n_images == before


def test_gated_model_gives_a_clear_stop(monkeypatch):
    import transformers
    def refuse(*a, **k):
        raise OSError("401 Client Error: gated repo")
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", refuse)
    with pytest.raises(ModelAccessError, match="huggingface-cli login"):
        DinoV3Encoder("facebook/dinov3-convnext-tiny-pretrain-lvd1689m").embed([np.zeros((64, 64, 3), np.uint8)])


def test_importing_cardlab_does_not_load_torch():
    code = "import sys, cardlab.embed, cardlab.scorer, cardlab.score_listing; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Real embeddings.** Run `.venv/bin/cardlab embed --model dinov3 --limit 200`. On exit code 2, stop and ask the owner to accept the licence and log in, quoting the printed message; never handle a token. Record images per second and the device, then run both models in full:

```bash
.venv/bin/cardlab embed --model dinov3
.venv/bin/cardlab embed --model siglip
```

- [ ] **Step 6: Commit** — `git add cardlab tests/cardlab docs && git commit -m "feat(cardlab): frozen DINOv3 and SigLIP 2 region embeddings"`.

---

### Task 10: Per-region probes for 8 / 9 / 10

**Files:**
- Create: `cardlab/probe.py`, `tests/cardlab/test_probe.py`

**Interfaces:**
- Produces:
  - `GRADES = (8.0, 9.0, 10.0)`, `KINDS = ("corner", "edge", "surface")`.
  - `fit_probe(x: np.ndarray, y: np.ndarray, components: int)`: a scikit-learn `Pipeline` of `StandardScaler`, `PCA(n_components=min(components, len(x) - 1, x.shape[1]), random_state=0)` and `LogisticRegression(max_iter=2000, class_weight="balanced")`. It returns `None` when there are fewer than 10 rows or fewer than two grades.
  - `ProbeSet(models: dict[str, object | None], model_name: str)` with `predict(kind: str, x: np.ndarray) -> pd.DataFrame`. The frame has columns `nn_p8, nn_p9, nn_p10, nn_grade`; a grade the probe never saw gets probability 0, and the result is all `nan` when that kind has no model. Also `save(directory)` and `ProbeSet.load(directory)`, via joblib.
  - `training_table(index: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame`: the embedding index joined to each tile's `group`, `fold` and `grade` (the PSA point label when `label_lo == label_hi` and it is in `GRADES`, else `nan`).
  - `nested_outputs(table: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> dict[int | str, pd.DataFrame]`. The keys are every fold id and `"final"`; each value has the four columns for every row of `table`.
    - **Key `f`:** rows in fold `f` come from probes fitted on all other folds. Rows in another fold `g` come from probes fitted on the folds that are neither `f` nor `g`.
    - **Key `"final"`:** each row comes from probes fitted on the other folds.
  - `fit_all(table, vectors, settings) -> ProbeSet`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_probe.py
import numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.probe import ProbeSet, fit_all, fit_probe, nested_outputs

S = Settings(_env_file=None)


def _data(n=150, d=64, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    grade = rng.choice([8.0, 9.0, 10.0], size=n)
    x = rng.normal(size=(n, d)).astype(np.float32)
    if signal:
        x[:, 0] += 3 * (grade - 9)
    table = pd.DataFrame({"photo_id": [f"p{i}" for i in range(n)], "tile_name": "corner_tl", "kind": "corner", "model_name": "fake",
                          "row": range(n), "group": [f"g{i}" for i in range(n)], "fold": np.arange(n) % 5, "grade": grade})
    return table, x


def test_out_of_fold_probabilities_track_the_grade():
    table, x = _data()
    out = nested_outputs(table, x, S)["final"]
    assert set(out.columns) == {"nn_p8", "nn_p9", "nn_p10", "nn_grade"}
    assert np.allclose(out[["nn_p8", "nn_p9", "nn_p10"]].sum(axis=1), 1.0)
    assert np.corrcoef(out.nn_grade, table.grade)[0, 1] > 0.6


def test_out_of_fold_outputs_cannot_see_the_answer():
    table, x = _data(signal=False)
    nested = nested_outputs(table, x, S)
    assert set(nested) == {0, 1, 2, 3, 4, "final"}
    for key in (0, "final"):
        assert abs(np.corrcoef(nested[key].nn_grade, table.grade)[0, 1]) < 0.25


def test_fold_f_is_scored_by_probes_that_never_saw_it():
    table, x = _data()
    nested = nested_outputs(table, x, S)
    held, rest = (table.fold == 0).to_numpy(), (table.fold != 0).to_numpy()
    outer = fit_probe(x[rest], table.grade.to_numpy()[rest], S.probe_components)
    p10 = outer.predict_proba(x[held])[:, list(outer.classes_).index(10.0)]
    assert np.allclose(nested[0].nn_p10.to_numpy()[held], p10)


def test_thin_data_gives_nan_not_a_crash():
    table, x = _data(n=11)
    table.loc[table.fold == 2, "grade"] = np.nan
    assert nested_outputs(table, x, S)["final"].nn_grade.isna().all()
    assert np.isnan(fit_all(table.assign(kind="edge"), x, S).predict("corner", x).nn_grade).all()


def test_probes_survive_a_round_trip(tmp_path):
    table, x = _data()
    probes = fit_all(table, x, S); probes.save(tmp_path / "p")
    assert np.allclose(ProbeSet.load(tmp_path / "p").predict("corner", x).nn_grade, probes.predict("corner", x).nn_grade)
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; full suite PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): leak-free per-region 8/9/10 probes"`.

---

### Task 11: The 8 / 9 / 10 grader, its variants, and the keep rule

**Files:**
- Create: `cardlab/grader.py`, `tests/cardlab/test_grader.py`
- Modify: `cardlab/scorer.py` (`Prediction` gains `probs: dict[str, float] | None = None`), `cardlab/cli.py` (`train-grader`)

**Interfaces:**
- Consumes: `scorer.listing_features`, `scorer.coverage`, `scorer.FEATURE_COLUMNS`, `probe.*`.
- Produces in `grader.py`:
  - `GRADES = (8.0, 9.0, 10.0)`.
  - `NN_COLUMNS = [f"{side}__{region}__{c}" for side in ("front", "back") for region in REGION_NAMES for c in ("nn_p10", "nn_grade")]`.
  - `grader_features(tiles: pd.DataFrame, with_nn: bool) -> dict[str, float]`: `scorer.listing_features(tiles)` plus, when `with_nn`, the `NN_COLUMNS` taken from the same best-view rows (`nan` when missing).
  - `exact_metrics(y_true, y_pred) -> dict`, with:
    - `exact`; `balanced` (the mean recall over the grades present in `y_true`);
    - `within_one`; `ten_vs_not` (accuracy of "is it a 10");
    - `confusion` (`{"<true>→<pred>": count}`).

    All values are `nan`, and `confusion` is `{}`, for empty input.
  - `train_grader(manifest: pd.DataFrame, settings: Settings, nn: dict[str, dict] | None = None, probes: dict[str, ProbeSet] | None = None) -> GraderBundle`. `nn` maps a variant name (`"dinov3"`, `"siglip"`) to the `nested_outputs`-style dict, aligned to `manifest` rows.
    - **Training rows:** one per physical-card group with a PSA point label in `GRADES` that passes `scorer.coverage`.
    - **9-vs-10 fallback:** if any grade has fewer than `settings.grader_min_per_grade` rows, drop grade 8 and train 9 vs 10; `trained_range` becomes `(9.0, 10.0)` and `metrics["short_grades"]` lists what fell short.
    - **Candidates:** `HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, class_weight="balanced")` and `make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))`, chosen per variant by held-out balanced accuracy over the `fold` column.
    - **Leak rule:** the network variants use `nn[variant][f]` when evaluating fold `f`, and `nn[variant]["final"]` for the saved refit.
    - **Metrics:** per variant (`"measure"`, `"measure+dinov3"`, `"measure+siglip"`), `exact_metrics` on held-out rows, plus `seen` exact accuracy, `baseline` (always the most common training grade), `chosen` and `n_per_grade`.
    - **Keep rule:** choose the network variant with the higher held-out `balanced`, and keep it only if it is at least `settings.grader_keep_margin` above `"measure"`; otherwise `"measure"`.
    - **Slab vs raw (rev 3, report only):** `metrics[variant]["by_holder"]` gives `exact_metrics` separately for held-out rows whose best front photo is in a slab and for the rest, plus each group's `n`. It never changes the keep rule. Add a test that the key exists and that the two `n` values sum to the held-out row count.
  - `GraderBundle` (dataclass): `model`, `variant`, `model_name`, `feature_columns`, `probes: ProbeSet | None`, `embed_model: str | None`, `sharpness_refs`, `trained_range`, `classes: list[float]`, `metrics`, `version`.
    - `predict(features) -> scorer.Prediction`: `score` is the expected grade rounded to 0.1; `probs` is `{"p8", "p9", "p10"}` (a grade not trained gets 0.0); `interval` is the lowest and highest grade among the fewest top grades whose probabilities sum to at least 0.8. The coverage rule is unchanged.
    - `save(directory)` and `GraderBundle.load(directory)`.
- Produces CLI: `cardlab train-grader`. It loads the manifest and the cached embeddings for each model, builds `probe.training_table`, `nested_outputs` and `fit_all` per model, trains, and saves to `models/grader-<UTC date>/`.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_grader.py
import numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.grader import NN_COLUMNS, GraderBundle, exact_metrics, grader_features, train_grader
from cardlab.regions import REGION_NAMES

S = Settings(_env_file=None, grader_min_per_grade=20)


def _manifest(n_cards=15, per_card=12, signal_in_nn=True, signal_in_measure=False, eights=True, seed=0):
    rng = np.random.default_rng(seed); rows = []
    grades = [8.0, 9.0, 10.0] if eights else [9.0, 10.0]
    for c in range(n_cards):
        for i in range(per_card):
            g = float(rng.choice(grades))
            border = (10 - g) / 2 + rng.normal(0, 0.02) if signal_in_measure else rng.random()
            for name in REGION_NAMES:
                rows.append({"photo_id": f"p{c}-{i}", "group": f"g{c}-{i}", "card_id": f"sv01-{c:03d}", "fold": c % 5,
                             "tile_name": name, "is_back": False, "gradable": True, "holder": "slab",
                             "anomaly_border": border, "anomaly_silhouette": rng.random(), "whitening_frac": rng.random() * 0.1,
                             "outline_dev_mm": rng.random(), "sharpness": 0.001 + 0.001 * rng.random(), "glare_frac": 0.0,
                             "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True, "px_per_mm": 14.0,
                             "label_lo": g, "label_hi": g, "label_source_rank": 1,
                             "nn_p10": float(g == 10.0) * 0.8 + 0.1 if signal_in_nn else rng.random(),
                             "nn_grade": g + rng.normal(0, 0.2) if signal_in_nn else 9 + rng.normal(0, 0.6)})
    return pd.DataFrame(rows)


def _nn(m):
    cols = m[["nn_p10", "nn_grade"]].assign(nn_p8=np.nan, nn_p9=np.nan)
    return {"dinov3": {k: cols for k in [0, 1, 2, 3, 4, "final"]}}


def test_features_include_nn_columns_only_when_asked():
    m = _manifest(n_cards=1, per_card=1)
    assert not set(NN_COLUMNS) & set(grader_features(m, with_nn=False))
    assert set(NN_COLUMNS) <= set(grader_features(m, with_nn=True)) and len(NN_COLUMNS) == 36


def test_network_is_kept_when_it_earns_it_and_dropped_when_not():
    good = _manifest(signal_in_nn=True)
    kept = train_grader(good, S, nn=_nn(good))
    v = kept.metrics["variants"]
    assert kept.variant == "measure+dinov3" and v["measure+dinov3"]["balanced"] >= v["measure"]["balanced"] + 0.03
    strong = _manifest(signal_in_nn=False, signal_in_measure=True, seed=1)   # the network adds nothing here
    assert train_grader(strong, S, nn=_nn(strong)).variant == "measure"


def test_too_few_eights_falls_back_to_9_vs_10():
    m = _manifest(eights=False)
    b = train_grader(m, S, nn=_nn(m))
    assert b.trained_range == (9.0, 10.0) and 8.0 in b.metrics["short_grades"] and b.classes == [9.0, 10.0]


def test_metrics_and_probabilities(tmp_path):
    out = exact_metrics([8, 9, 10, 10], [8.2, 9.6, 9.7, 10.0])
    assert out["exact"] == 0.75 and out["ten_vs_not"] == 0.75 and out["confusion"]["9→10"] == 1
    assert np.isnan(exact_metrics([], [])["balanced"])
    m = _manifest()
    b = train_grader(m, S, nn=_nn(m))
    p = b.predict(grader_features(m[m.group == m.group.iloc[0]], with_nn=b.variant != "measure"))
    assert p.can_tell and abs(sum(p.probs.values()) - 1) < 1e-6 and 8.0 <= p.score <= 10.0
    b.save(tmp_path / "g")
    assert GraderBundle.load(tmp_path / "g").variant == b.variant
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; slice 1's `test_scorer.py` still PASS, unedited; full suite PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): 8/9/10 grader with network variants and keep rule"`.

---

### Task 12: `score` with the grader, the segmentation fallback and probabilities

**Files:**
- Modify: `cardlab/score_listing.py`, `cardlab/cli.py`
- Create: `tests/cardlab/test_score_listing_stage2.py`

**Interfaces:**
- Produces `score_photos(images, title, bundle, settings, cards, segmenter=None, encoder=None) -> dict`. It accepts a `ScorerBundle` (slice 1 behaviour, `p8`/`p9`/`p10` all `None`) or a `GraderBundle`. For a grader with `probes`, every gradable region is embedded with `encoder`, which defaults to the encoder for `bundle.embed_model` and is created only when at least one region is gradable; each region gets `nn_grade`.
- The output gains `p8`, `p9`, `p10` and `register_methods` (the list of methods for the photos used).
- `trained_range` comes from the bundle.
- CLI `score`: loads the newest `models/grader-*`, else the newest `scorer-*`; passes `Sam2Segmenter(settings.sam_checkpoint)` when `settings.segment_fallback` is true.

- [ ] **Step 1: Write the failing test**

```python
# tests/cardlab/test_score_listing_stage2.py
import cv2, numpy as np, pandas as pd, pytest
from cardlab.config import Settings
from cardlab.grader import train_grader
from cardlab.score_listing import score_photos
from cardlab.synth import place, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeEncoder
from tests.cardlab.test_grader import _manifest

CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


@pytest.fixture
def env(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    return s, train_grader(_manifest(), s)


def test_grader_output_has_probabilities_and_methods(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198", bundle, s, CARDS)
    assert out["can_tell"] and abs(out["p8"] + out["p9"] + out["p10"] - 1) < 1e-6
    assert out["register_methods"] == ["rules"] and out["trained_range"] == (8.0, 10.0)


def test_measurement_only_grader_never_touches_the_encoder(env):
    s, bundle = env
    assert bundle.variant == "measure"
    enc = FakeEncoder()
    score_photos([place(render_card()).image], "Miraidon ex 253/198", bundle, s, CARDS, encoder=enc)
    assert enc.n_images == 0
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; slice 1's `test_score_listing.py` still PASS, unedited; full suite PASS.
- [ ] **Step 5: Commit** — `git add cardlab tests/cardlab && git commit -m "feat(cardlab): score with the 8/9/10 grader and segmentation fallback"`.

---

### Task 13: Final run, results and the stage 3 recommendation

- [ ] **Step 1: Run**

```bash
.venv/bin/cardlab dataset && .venv/bin/cardlab qc
.venv/bin/cardlab embed --model dinov3 && .venv/bin/cardlab embed --model siglip
.venv/bin/cardlab train-grader
```

- [ ] **Step 2: Score five real listings** and keep each JSON: a bare card, a sleeve or toploader, a PSA 10 slab, a PSA 8 slab, and a single-photo listing.
- [ ] **Step 3: Complete the results file**

| Measure | Slice 1 | Stage 2 |
|---|---|---|
| PSA listings with a usable photo, by grade (8 / 9 / 10) | 3 / 8 / 11 | |
| Registration overall; on focus photos; slabs; slabs by grader | 43.2 %; —; 40.7 % | |
| PSA 8/9/10 listings flagged as another set (Task 5a) | — | |
| Slab benchmark share (Task 5b, 200 real failed slabs) | — | |
| Registration method share (rules / direct / segmentation) | 100 % / 0 % / 0 % | |
| Correctness check (rules v2; segmentation) | — | |
| Centering measurable, registered plain-border photos | | |
| Held-out exact and balanced accuracy, per variant | — | |
| Balanced accuracy, slab vs non-slab test photos (and their n) | — | |
| Confusion table of the saved grader | — | |
| 10-vs-not accuracy; baseline | — | |
| Variant saved, and why | — | |

Add the five scored listings, embedding throughput, and eBay calls used.
- [ ] **Step 4: State plainly whether the network earned its place**, with the two balanced accuracies the keep rule compared. Do not adjust the margin.
- [ ] **Step 5: Stage 3 gate.** Record the number of labelled physical cards, the cards covered, and the per-grade counts against 3,000 / 60 / 500, and recommend either fine-tuning next or more collection first.
- [ ] **Step 6: Commit** — `git add docs && git commit -m "docs(cardlab): stage 2 results"`.
