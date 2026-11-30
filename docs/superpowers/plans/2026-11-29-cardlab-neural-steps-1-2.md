# cardlab neural steps 1–2 (corner network, more data, self-supervised adaptation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a corner-finding network that improves card registration, collect graded listings from more Scarlet & Violet sets (grade 8 first), and adapt DINOv3 to card photos by self-supervised training, all without touching the sv01 test folds.

**Architecture:** Three new subsystems plug into the existing `cardlab` pipeline. (1) The corner network (`cornerbench` → `cornerdata` → `cornernet` → `cornertrain` → `cornerfind`) is trained on synthetic scenes built from real pristine art plus pseudo-labelled real photos. It enters `register_photo` as an optional `corner_finder`, behind the existing gates. (2) Multi-set collection generalises `collect`, `sources` and `dataset` from sv01 to a set registry (`sets.py`, `tcgdex.py`). Other-set rows are marked `train_only`, and the sv01 folds are frozen. (3) `ssl.py` continues DINO-style self-distillation of DINOv3 ConvNeXt-Tiny on non-sv01 region crops, gated by the existing probe.

**Tech Stack:** Python ≥ 3.11, torch, transformers (DINOv3 ConvNeXt-Tiny), OpenCV, pandas/pyarrow, typer, httpx, pytest + respx.

**Spec:** `docs/superpowers/specs/2026-11-29-cardlab-neural-steps-1-2-design.md`. Read it before any task. Background on the existing pipeline: `docs/superpowers/specs/2026-11-17-cardlab-stage-2-design.md` and `README.md`.

**Two refinements of the spec, found while reading the code:**
- Spec §5.2 says other-set rows get `fold = "train_only"`. `fold` is an `Int64` column that the grader iterates over, so a string or a sentinel value would become a fake test fold. Other-set rows instead keep `fold = <NA>` and get a new boolean column `train_only`. The intent is unchanged.
- Spec §5.1 says the 5 GiB disk guard's default is "raised". The guard is a *minimum free space* floor, so raising it would stop fetching sooner. It becomes the setting `free_space_min_gib`, and the default stays 5.0.

## Global Constraints

- Work on branch `cardlab-neural`, created from `cardlab-stage-2` at `7949ad3`.
- eBay: 4,800 calls/day (`ebay_daily_call_cap`), shared across all sets through the one `CallLedger`.
- Tests stay offline: synthetic cards, mocked HTTP (`respx`), no model downloads. Networks in tests are tiny stand-ins (`TinyBackbone`) or fakes.
- Training and inference code picks its device as CUDA → MPS → CPU.
- New dependencies, if any, go in a new optional extra `train` in `pyproject.toml`. Do not add to the core `dependencies`.
- Do not edit existing test files. New behaviour gets new test files. Never loosen a test. The existing 347 tests stay green.
- `register_photo` with no `corner_finder` and `corner_net="off"` behaves byte-for-byte as today.
- The network's quad goes through the existing registration gates, unchanged. It never bypasses them.
- No sv01 test-fold photo may influence a model that is later scored on that fold. Self-supervised training uses **non-sv01 photos only**.
- sv01 keeps 5 folds by physical card, **the same assignments as today** (`dataset/splits.json` of `7949ad3`'s run).
- Never open, print, copy or edit `.env`. Never revert, checkout or stash `docs/superpowers/STEERING.md`.
- Every live result goes in `docs/superpowers/plans/2026-11-29-cardlab-neural-steps-1-2-results.md`, under the task's heading.
- Commit after each green step group. Commit messages are `feat(cardlab): …` / `test(cardlab): …` / `docs(cardlab): …`.

## Review Focus

1. **Re-processing reorders the corpus, so the sv01 folds silently change.** `split_by_card` deals cards in first-seen order. Expect the frozen split to win. Pinned in Task 11 (`test_sv01_folds_survive_row_reordering`).
2. **`read_ebay_raw` re-flags every title naming another SV set as `mismatch`.** That would throw away every new-set row. Expect a Paldea Evolved row from an sv02 search to stay `high`. Pinned in Task 9 (`test_read_ebay_raw_keeps_own_set_titles`).
3. **A photo with two cards, or a card cut off by the frame, given to the network.** Expect `multi_card` / `cut_off`, never a quad. Pinned in Task 5 (`test_net_reports_multi_card`, `test_net_reports_cut_off`).
4. **A grade-8 sweep sharing a sweep-log key with the plain graded sweep**, so pages get skipped or calls spent twice. Expect distinct sweep names. Pinned in Task 9 (`test_grade8_sweep_has_its_own_key`).
5. **The same photo (same sha256) listed under an sv01 card and another set's card** sneaks into self-supervised training. Expect it to be excluded by sha256 as well as by set. Pinned in Task 13 (`test_ssl_crops_exclude_test_set_sha256`).

---

## File structure

| File | Responsibility |
|---|---|
| `cardlab/config.py` (modify) | New settings and paths listed in Task 1 and Task 8 |
| `cardlab/cornerbench.py` (new) | Benchmark sampling, click-label page, label import, corner error in mm, benchmark report |
| `cardlab/cornerdata.py` (new) | Synthetic scene rendering with real art, shards, pseudo-labelled real rows, background crops |
| `cardlab/cornernet.py` (new) | `CornerNet` model, letterbox maps, soft-argmax, losses, backbones |
| `cardlab/cornertrain.py` (new) | Training loop, checkpointing, validation metrics |
| `cardlab/cornerfind.py` (new) | `NetCornerFinder` inference, `quad_gate_reason` |
| `cardlab/register.py`, `cardlab/pipeline.py` (modify) | `corner_finder` hook, `register_method == "net"`, corner cache |
| `cardlab/sets.py` (new) | Set registry and per-set title matching |
| `cardlab/tcgdex.py` (new) | Card lists and pristine URLs for new sets |
| `cardlab/sources.py`, `collect.py`, `fetch.py`, `ingest.py`, `dataset.py` (modify) | Multi-set collection, re-matching, frozen folds, `train_only` |
| `cardlab/ssl.py` (new) | Crop table, defect-safe augmentation, DINO self-distillation, gate |
| `cardlab/embed.py`, `cardlab/cli.py` (modify) | `--model-path`, new commands |
| `tests/cardlab/test_<module>_neural.py` (new) | One new test file per task |

---

# Part A — Step 1: the corner network

### Task 1: Benchmark sampling, click-label page and corner error

The team labels while the network is being built, so this comes first.

**Files:**
- Create: `cardlab/cornerbench.py`
- Modify: `cardlab/config.py` (add `corner_dir` property → `cardlab_dir / "corner"`; `corner_bench_path` → `corner_dir / "bench.parquet"`)
- Modify: `cardlab/cli.py` (commands `corner-label`, `corner-import`)
- Test: `tests/cardlab/test_cornerbench_neural.py`

**Interfaces:**
- Consumes: `measured.parquet` columns `photo_id, local_path, sha256, holder, register_reason, register_method, quad`; `geometry.order_quad`, `geometry.px_per_mm`.
- Produces:
  - `BENCH_STRATA: dict[str, int] = {"slab": 100, "toploader": 70, "sleeve": 70, "none": 60}`
  - `sample_benchmark(measured: pd.DataFrame, strata: dict[str, int] = BENCH_STRATA, failed_share: float = 0.3, seed: int = 0) -> pd.DataFrame` with columns `photo_id, sha256, local_path, holder, register_reason`. A row's holder is `holder`, or for failed rows the `holder_hint`. About `failed_share` of each stratum has `register_reason` not null. It never includes `multi_card` rows, and it is deterministic for a seed.
  - `write_label_page(sample: pd.DataFrame, out_html: Path) -> Path`: one static page. Each photo is shown, the user clicks 4 corners in any order, and the page exports `{"labels": [{"photo_id": str, "points": [[x, y] × 4], "skip": bool}]}` in **source-image pixels**.
  - `import_labels(json_path: Path, sample: pd.DataFrame) -> pd.DataFrame` with columns `photo_id, sha256, holder, quad` (quad = 8 floats, `order_quad` order). It drops `skip` rows. It raises `ValueError` naming the photo for ≠ 4 points or points outside the image.
  - `corner_error_mm(pred: np.ndarray, truth: np.ndarray) -> np.ndarray`: shape (4,), after `order_quad` on both, divided by `px_per_mm(truth)`.
  - `bench_report(bench: pd.DataFrame, predictions: dict[str, np.ndarray | None]) -> dict` → `{holder: {"n", "registered", "median_mm", "p90_mm"}, "all": {...}}`. Unregistered (None) photos count in `n`, not in the errors.

- [ ] **Step 1: Write the failing tests**

```python
def test_sample_benchmark_strata_and_failures(measured_fixture):
    s = sample_benchmark(measured_fixture, {"slab": 10, "none": 10}, failed_share=0.3, seed=0)
    assert (s["holder"] == "slab").sum() == 10 and (s["holder"] == "none").sum() == 10
    assert s.groupby("holder")["register_reason"].apply(lambda r: r.notna().sum()).min() == 3
    assert "multi_card" not in set(s["register_reason"].dropna())
    assert s.equals(sample_benchmark(measured_fixture, {"slab": 10, "none": 10}, failed_share=0.3, seed=0))

def test_import_labels_orders_and_validates(tmp_path, sample_fixture):
    # points clicked BR, TL, BL, TR come back TL, TR, BR, BL
    ...
    assert np.allclose(out.loc[0, "quad"], [10, 10, 110, 12, 108, 150, 8, 148])
    with pytest.raises(ValueError, match="p1"):
        import_labels(bad_json_with_3_points, sample_fixture)

def test_corner_error_mm_on_known_offset():
    truth = np.array([[0, 0], [630, 0], [630, 880], [0, 880]], float)  # 10 px/mm
    pred = truth + [[5, 0], [0, 0], [0, 0], [0, 0]]
    assert np.allclose(corner_error_mm(pred, truth), [0.5, 0, 0, 0])

def test_bench_report_counts_unregistered():
    r = bench_report(bench_two_rows, {"a": truth_a, "b": None})
    assert r["all"]["n"] == 2 and r["all"]["registered"] == 1 and r["all"]["median_mm"] == 0.0

def test_label_page_contains_every_photo(tmp_path, sample_fixture):
    html = write_label_page(sample_fixture, tmp_path / "p.html").read_text()
    assert all(pid in html for pid in sample_fixture["photo_id"])
```

Build `measured_fixture` in the test file: ~200 rows over the four holders, ~40 % failed, a few `multi_card`.

- [ ] **Step 2: Run the tests and confirm they fail**
  Run: `pytest tests/cardlab/test_cornerbench_neural.py -v`. Expected: FAIL (`ModuleNotFoundError: cardlab.cornerbench`).
- [ ] **Step 3: Implement `cardlab/cornerbench.py`**
  The page embeds photos as `file://` paths (local use only) and saves the JSON with a download link. There is no server and no build step.
- [ ] **Step 4: Add the CLI commands**
  `cardlab corner-label [--seed 0]` samples from `measured.parquet` and writes `corner/bench_sample.parquet` + `corner/label.html`, and prints the path. `cardlab corner-import FILE` writes `corner_bench_path`.
- [ ] **Step 5: Run the tests and confirm they pass**
  Run: `pytest tests/cardlab/test_cornerbench_neural.py -v && pytest -q`. Expected: all pass.
- [ ] **Step 6: Live — produce the page for the team**
  Run `cardlab corner-label`. Record the strata counts and the page path in the results file under "Task 1". **Tell the owner the page is ready for labelling, then continue.** Task 6 needs the labels; Tasks 2–5 do not.
- [ ] **Step 7: Commit**

### Task 2: Synthetic scenes with real art, shards, pseudo-labels and backgrounds

**Files:**
- Create: `cardlab/cornerdata.py`
- Modify: `cardlab/cli.py` (command `corner-synth`)
- Test: `tests/cardlab/test_cornerdata_neural.py`

**Interfaces:**
- Consumes: `synth.place`, `synth.place_camera`, `synth.place_in_slab`, `synth.add_glare`, `synth.two_cards` (each returns `Scene` with `image`, `quad` TL,TR,BR,BL float32, `holder`); `pristine.load_pristine(path).canon_bgr` (1024×1430); `settings.back_reference_path`.
- Produces:
  - `@dataclass CornerSample: image: np.ndarray (BGR uint8); quad: np.ndarray (4,2) float32 in order_quad order; holder: str in HOLDERS; n_cards: int; in_frame: np.ndarray (4,) bool`
  - `HOLDERS = ("none", "sleeve", "toploader", "slab")`
  - `ArtPool.from_dirs(pristine_dir: Path, back_path: Path) -> ArtPool`, with `.sample(rng) -> np.ndarray` (fronts 85 %, backs 15 %)
  - `render_sample(rng: np.random.Generator, pool: ArtPool, backgrounds: list[np.ndarray]) -> CornerSample`. Scene mix: bare 25 %, sleeve 20 %, toploader 20 %, slab 30 % (PSA/CGC/BGS), two cards 3 %, cut-off 2 %. Then photometric augmentation: blur σ 0–2 px, JPEG q 40–95, Gaussian noise, white balance ±10 %, exposure ±0.4 EV, optional glare. Long side 1000–2400 px.
  - `write_shards(out_dir: Path, n: int, seed: int, pool: ArtPool, backgrounds: list[np.ndarray], shard_size: int = 500) -> list[Path]`: `.npz` shards with JPEG-encoded images + `quad`, `holder`, `n_cards`, `in_frame` arrays. Shard `k` is seeded `seed + k`, so the output is deterministic.
  - `read_shards(paths: list[Path]) -> Iterator[CornerSample]`
  - `pseudo_label_rows(measured: pd.DataFrame, exclude_photo_ids: set[str], quality_min: float) -> pd.DataFrame` with columns `photo_id, local_path, quad, holder`: `register_quality ≥ quality_min`, `register_method in ("rules", "direct")`, and `identity_score ≥` the median `identity_score` of the rows passing the first two conditions. It excludes benchmark ids. Pseudo rows have `n_cards = 1` and `in_frame` all True.
  - `background_crops(img: np.ndarray, quad: np.ndarray, n: int, size: int, rng) -> list[np.ndarray]`: crops whose box does not touch the quad dilated by 5 %.
- Config: `corner_pseudo_quality_min: float = 0.9`.

- [ ] **Step 1: Write the failing tests**

```python
def test_render_quad_matches_card_corners(pool_fixture):
    s = render_sample(np.random.default_rng(3), pool_fixture, [])
    # the fixture art has a 1-px red outline; red pixels sit within 2 px of the quad's edges
    assert max_red_distance_to_quad(s.image, s.quad) <= 2.0

def test_render_mix_and_flags(pool_fixture):
    xs = [render_sample(np.random.default_rng(i), pool_fixture, []) for i in range(400)]
    assert {x.holder for x in xs} == set(HOLDERS)
    assert any(x.n_cards == 2 for x in xs)
    assert any(not x.in_frame.all() for x in xs)

def test_shards_deterministic_and_roundtrip(tmp_path, pool_fixture):
    a = write_shards(tmp_path / "a", 12, 7, pool_fixture, [], shard_size=5)
    b = write_shards(tmp_path / "b", 12, 7, pool_fixture, [], shard_size=5)
    assert len(a) == 3
    sa, sb = list(read_shards(a)), list(read_shards(b))
    assert len(sa) == 12 and all(np.allclose(x.quad, y.quad) for x, y in zip(sa, sb))

def test_pseudo_label_rows_filters_and_excludes(measured_fixture):
    out = pseudo_label_rows(measured_fixture, {"p_keep_but_bench"}, 0.9)
    assert (out["photo_id"] != "p_keep_but_bench").all()
    assert set(out["photo_id"]) == expected_ids  # quality, method, identity ≥ median

def test_background_crops_avoid_card():
    crops = background_crops(img_with_card, quad, n=5, size=64, rng=np.random.default_rng(0))
    assert len(crops) == 5 and all(not contains_card_colour(c) for c in crops)
```

The fixture art is a 1024×1430 flat card with a 1-px pure red outline. Write the helper functions in the test file.

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `pytest tests/cardlab/test_cornerdata_neural.py -v`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `cardlab/cornerdata.py`.** Reuse the `synth` placement functions. Pass real art where they take `card`. Put any change to `synth.py` behind new keyword arguments with old defaults, so `test_synth*.py` stays green.
- [ ] **Step 4: Add the CLI command.** `cardlab corner-synth --n 50000 --seed 0` loads `ArtPool.from_dirs(settings.pristine_dir, settings.back_reference_path)`, collects backgrounds from `pseudo_label_rows` photos (`background_crops`, 4 per photo, size 512), and writes shards to `corner_dir/synth/`.
- [ ] **Step 5: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_cornerdata_neural.py -v && pytest -q`.
- [ ] **Step 6: Commit.**

### Task 3: The `CornerNet` model

**Files:**
- Create: `cardlab/cornernet.py`
- Test: `tests/cardlab/test_cornernet_neural.py`

**Interfaces:**
- Produces:
  - `class TinyBackbone(nn.Module)`: 4 strided conv stages; `stage_channels = (8, 16, 32, 64)`; `forward(x) -> list[Tensor]` with strides 4, 8, 16, 32.
  - `hf_backbone(model_name: str) -> nn.Module`: wraps `transformers.AutoModel.from_pretrained(model_name)` (default `settings.embed_model`). It returns the 4 ConvNeXt stage outputs at strides 4/8/16/32, and exposes `stage_channels`.
  - `class CornerNet(nn.Module)`, `__init__(self, backbone: nn.Module, decoder_ch: int = 128)`. An FPN merges the 4 stages top-down to stride 4. `forward(x: Tensor[B,3,S,S]) -> dict` with keys `heatmaps [B,4,S/4,S/4]` (logits), `holder_logits [B,4]`, `multi_logit [B,1]`, `inframe_logits [B,4]`. The aux heads use the globally pooled stride-32 features.
  - `letterbox(img: np.ndarray, size: int) -> tuple[Tensor[3,size,size], float, tuple[int, int]]` (scale, (pad_x, pad_y)); ImageNet normalisation, BGR→RGB.
  - `to_letterbox(points: np.ndarray, scale: float, pad) -> np.ndarray` and `from_letterbox(points, scale, pad) -> np.ndarray`. They are exact inverses.
  - `soft_argmax(heatmaps: Tensor[B,4,h,w]) -> Tensor[B,4,2]` (x, y in heatmap pixels; softmax over each map).
  - `corner_loss(out: dict, batch: dict, sigma: float = 2.0, w_aux: float = 0.1) -> tuple[Tensor, dict[str, float]]`. `batch` holds `quad_hm [B,4,2]` (heatmap px), `holder [B]` long, `multi [B]` float, `in_frame [B,4]` float, `weight [B]` float. The loss is the weighted sum of: Gaussian-target heatmap BCE + L1 on `soft_argmax` vs `quad_hm` (in-frame corners only) + `w_aux` × (CE holder + BCE multi + BCE in-frame).

- [ ] **Step 1: Write the failing tests**

```python
def test_shapes_with_tiny_backbone():
    out = CornerNet(TinyBackbone())(torch.zeros(2, 3, 256, 256))
    assert out["heatmaps"].shape == (2, 4, 64, 64)
    assert out["holder_logits"].shape == (2, 4) and out["multi_logit"].shape == (2, 1)

def test_soft_argmax_recovers_peak():
    hm = torch.full((1, 4, 32, 32), -50.0); hm[0, 2, 10, 21] = 50.0
    assert torch.allclose(soft_argmax(hm)[0, 2], torch.tensor([21.0, 10.0]), atol=1e-3)

def test_letterbox_roundtrip():
    img = np.zeros((900, 1600, 3), np.uint8)
    _, scale, pad = letterbox(img, 512)
    pts = np.array([[0, 0], [1599, 0], [1599, 899], [0, 899]], float)
    assert np.allclose(from_letterbox(to_letterbox(pts, scale, pad), scale, pad), pts)

def test_overfits_one_batch():
    torch.manual_seed(0); net = CornerNet(TinyBackbone()); opt = torch.optim.Adam(net.parameters(), 1e-2)
    x, batch = tiny_batch()  # 4 synthetic 128-px images with known corners
    first = corner_loss(net(x), batch)[0].item()
    for _ in range(60):
        opt.zero_grad(); loss, _ = corner_loss(net(x), batch); loss.backward(); opt.step()
    assert loss.item() < 0.3 * first

def test_out_of_frame_corner_excluded_from_l1():
    # in_frame[0,1] = 0: moving that corner's target must not change the L1 part
    ...
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `pytest tests/cardlab/test_cornernet_neural.py -v`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `cardlab/cornernet.py`.** `hf_backbone` is not exercised by tests (no downloads). Check it once by hand in Task 6 Step 1.
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_cornernet_neural.py -v && pytest -q`.
- [ ] **Step 5: Commit.**

### Task 4: Training loop and `corner-train`

**Files:**
- Create: `cardlab/cornertrain.py`
- Modify: `cardlab/cli.py` (command `corner-train`), `cardlab/config.py` (`corner_input_px: int = 512`)
- Test: `tests/cardlab/test_cornertrain_neural.py`

**Interfaces:**
- Consumes: `read_shards`, `CornerSample`, `pseudo_label_rows` (Task 2); `CornerNet`, `letterbox`, `to_letterbox`, `corner_loss`, `TinyBackbone`, `hf_backbone` (Task 3).
- Produces:
  - `select_device() -> str` (`"cuda"` > `"mps"` > `"cpu"`)
  - `train_corner(shards: list[Path], pseudo: pd.DataFrame, out_dir: Path, *, input_px: int, epochs: int, batch_size: int, lr: float = 3e-4, pseudo_weight: float = 0.5, val_frac: float = 0.05, backbone_factory: Callable[[], nn.Module], seed: int = 0) -> Path`. Training is AdamW + cosine schedule, with random 90° rotation, flips **with corner re-ordering** (`order_quad` after the transform), and scale jitter. Validation is a held-out slice of the synthetic data. It returns `out_dir`, containing `model.pt` (state dict), `config.json` (`backbone`, `input_px`, `decoder_ch`, `train_rows`, `seed`, `created_at`) and `metrics.json` (per epoch: `train_loss`, `val_loss`, `val_median_px`).

- [ ] **Step 1: Write the failing tests**

```python
def test_train_two_epochs_writes_bundle(tmp_path, tiny_shards):
    out = train_corner(tiny_shards, empty_pseudo(), tmp_path / "m", input_px=128, epochs=2,
                       batch_size=4, backbone_factory=TinyBackbone)
    cfg = json.loads((out / "config.json").read_text()); m = json.loads((out / "metrics.json").read_text())
    assert (out / "model.pt").exists() and cfg["input_px"] == 128 and len(m) == 2
    assert {"train_loss", "val_loss", "val_median_px"} <= set(m[0])

def test_flip_keeps_corner_order():
    img, quad = flip_sample(sample_with_marked_tl())  # helper from cornertrain
    assert np.allclose(quad, order_quad(quad))

def test_pseudo_rows_get_pseudo_weight(tmp_path, tiny_shards, pseudo_two_rows):
    ds = build_dataset(tiny_shards, pseudo_two_rows, input_px=128, pseudo_weight=0.5)  # public helper
    assert sorted({float(ds[i]["weight"]) for i in range(len(ds))}) == [0.5, 1.0]
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `pytest tests/cardlab/test_cornertrain_neural.py -v`.
- [ ] **Step 3: Implement `cardlab/cornertrain.py`.** It also exposes `flip_sample` and `build_dataset` (a `torch.utils.data.Dataset`), as the tests use them.
- [ ] **Step 4: Add the CLI command.** `cardlab corner-train --epochs 30 --batch-size 32 [--tiny]` reads `corner_dir/synth/*.npz` and pseudo rows (excluding `corner/bench_sample.parquet` ids), and writes `models_dir/cornernet-<UTC date>/`. `--tiny` uses `TinyBackbone`, for smoke runs.
- [ ] **Step 5: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_cornertrain_neural.py -v && pytest -q`.
- [ ] **Step 6: Commit.**

### Task 5: Inference, gates and the registration hook

**Files:**
- Create: `cardlab/cornerfind.py`
- Modify: `cardlab/register.py` (`register_photo` kwarg), `cardlab/pipeline.py` (pass-through + cache), `cardlab/cli.py` (`process` options), `cardlab/config.py` (`corner_net: str = "off"`, `corner_checkpoint: str | None = None`)
- Test: `tests/cardlab/test_cornerfind_neural.py`

**Interfaces:**
- Consumes: `CornerNet`, `letterbox`, `from_letterbox`, `soft_argmax` (Task 3); bundle layout (Task 4); `register._refine_segment_quad`, `register._finalize_registration`, `register._failed`; `geometry.quad_metrics`, `geometry.true_aspect_error`.
- Produces:
  - `@dataclass CornerPrediction: quad: np.ndarray | None; holder: str; n_cards: int; in_frame: np.ndarray; confidence: float` (mean heatmap peak probability)
  - `class NetCornerFinder`, `__init__(self, checkpoint: Path, device: str | None = None)`. It has attributes `name = "cornernet"` and `checkpoint: str` (dir name). `predict(img: np.ndarray) -> CornerPrediction`. It runs at the bundle's `input_px` and maps corners back to source pixels. `n_cards = 2` when `sigmoid(multi_logit) > 0.5`; `in_frame[i] = sigmoid(inframe_logits[i]) > 0.5`.
  - `quad_gate_reason(quad: np.ndarray, image_shape: tuple, settings: Settings) -> str | None`. It applies the rules-v2 order and thresholds exactly (`not_convex`, `cut_off` with `edge_margin_px`, `angle` with `raw_angle_tol_deg`, `area` with `area_ratio_min`/`area_ratio_max_v2`, `aspect` with `true_aspect_error(..., settings.card_aspect, settings.focal_range) <= aspect_tol`). Then it applies the final-angle gate `angle_tol_deg`.
  - `register_photo(img, pristine, holder_hint, settings, grader_hint=None, segmenter=None, corner_finder=None) -> Registration`. The behaviour depends on `settings.corner_net`:
    - `"off"` or `corner_finder is None`: unchanged.
    - `"fallback"`: rules v2 first. If they fail with a reason not in `("multi_card", "cut_off", "no_foreground")`, try the net **before** the segmenter.
    - `"first"`: net first, and rules v2 (then the segmenter) only if the net yields no gated quad.
    - The net's path: `n_cards ≥ 2` → `_failed("multi_card", …)`; any `in_frame` False → `_failed("cut_off", …)`. Otherwise `_refine_segment_quad`, then `quad_gate_reason`. A reason means the net yields nothing (the rules' reason, if any, is kept). Pass → `_finalize_registration(..., holder=pred.holder, register_method="net")`.
  - `pipeline.run(settings, segmenter=None, workers=None, corner_finder=None)`: corner predictions are cached in `cardlab_dir/corner_cache.jsonl` keyed by `(sha256, checkpoint)`, like `sam_cache.jsonl`. The net runs in the single-process second pass, like the segmenter.
  - `cardlab process --corner-net off|fallback|first --corner-checkpoint PATH`.

- [ ] **Step 1: Write the failing tests** (use a `FakeFinder` with `predict` returning a set `CornerPrediction` and counting calls; scenes from `synth.place`)

```python
def test_off_is_unchanged(scene):
    a = register_photo(scene.image, None, "unknown", settings_off())
    b = register_photo(scene.image, None, "unknown", settings_off(), corner_finder=FakeFinder(gt(scene)))
    assert registration_equal(a, b)

def test_fallback_rescues_rules_failure(monkeypatch, scene):
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("aspect", "unknown"))
    r = register_photo(scene.image, None, "unknown", settings_mode("fallback"), corner_finder=FakeFinder(gt(scene)))
    assert r.register_method == "net" and r.register_reason is None and max_corner_px(r.quad, scene.quad) < 1.5

def test_fallback_skips_hard_reasons(monkeypatch, scene):
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("cut_off", "unknown"))
    f = FakeFinder(gt(scene)); register_photo(scene.image, None, "unknown", settings_mode("fallback"), corner_finder=f)
    assert f.calls == 0

def test_net_reports_multi_card(scene):
    r = register_photo(scene.image, None, "unknown", settings_mode("first"), corner_finder=FakeFinder(gt(scene), n_cards=2))
    assert r.register_reason == "multi_card" and r.quad is None

def test_net_reports_cut_off(monkeypatch, scene):
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("aspect", "unknown"))
    r = register_photo(scene.image, None, "unknown", settings_mode("first"),
                       corner_finder=FakeFinder(gt(scene), in_frame=[True, False, True, True]))
    assert r.register_reason == "cut_off" and r.quad is None

def test_net_quad_failing_gate_keeps_rules_result(monkeypatch, scene):
    bad = gt(scene) * [1.0, 0.6]  # squashed: fails aspect
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("area", "unknown"))
    r = register_photo(scene.image, None, "unknown", settings_mode("fallback"), corner_finder=FakeFinder(bad))
    assert r.register_reason == "area"

def test_quad_gate_reason_matches_rules_thresholds():
    assert quad_gate_reason(convex_card_quad, (1800, 1800), Settings()) is None
    assert quad_gate_reason(touching_edge_quad, (1800, 1800), Settings()) == "cut_off"

def test_pipeline_corner_cache_hits(tmp_path, tiny_corpus):
    f = FakeFinder(...); run_twice(tmp_path, tiny_corpus, corner_finder=f, mode="fallback")
    assert f.calls == n_rules_failures_once
```

In `"first"` mode, a net that reports `multi_card` or `cut_off` ends registration with that reason. The rules are not tried, because both are photo-level facts the rules would also refuse.

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `pytest tests/cardlab/test_cornerfind_neural.py -v`.
- [ ] **Step 3: Implement `cardlab/cornerfind.py` and the hooks.** In `"first"` mode the network runs in the worker pool's place only when the pool is skipped. The simplest correct route is to run the whole registration single-process when `corner_finder` is set. Note the throughput in the results file.
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_cornerfind_neural.py -v && pytest -q`. Expected: everything green, existing registration tests untouched.
- [ ] **Step 5: Commit.**

### Task 6: Live — train, benchmark and adopt (owner gate)

**Files:**
- Create: `cardlab/cornerbench.py` addition `run_bench(settings, finder: NetCornerFinder | None, mode: str) -> dict` and CLI `cardlab corner-bench --mode rules|fallback|first [--checkpoint PATH]`. It runs `register_photo` on every benchmark photo and returns `bench_report` plus per-holder identity parity (mean `identity_score` per holder, versus the rules run).
- Test: `tests/cardlab/test_cornerbench_run_neural.py`: `run_bench` with a `FakeFinder` on 6 synthetic benchmark rows returns `all.n == 6` and a `parity` dict keyed by holder.
- Results: `docs/superpowers/plans/2026-11-29-cardlab-neural-steps-1-2-results.md` "Task 6"

- [ ] **Step 1:** Write the test, see it fail, implement `run_bench` + CLI, see it pass, and commit.
- [ ] **Step 2:** Run `python -c "from cardlab.cornernet import hf_backbone; from cardlab.config import Settings; b=hf_backbone(Settings().embed_model); print(b.stage_channels)"`. Expected: four channel counts and no error.
- [ ] **Step 3:** Run `cardlab corner-synth --n 50000`, then `cardlab corner-train --epochs 30`. Record the train/val curve and wall time.
- [ ] **Step 4:** **Wait until `corner/bench.parquet` exists** (the team's labels, Task 1). If it doesn't exist yet, write "waiting for benchmark labels" in the results file and continue with Part B. Come back here when it lands.
- [ ] **Step 5:** Run `cardlab corner-bench --mode rules`, `--mode fallback`, `--mode first` with the new checkpoint. Record: median / p90 mm by holder, registered counts, rescued failures, and identity parity per holder.
- [ ] **Step 6: Adoption rule (spec §4.4).** Adopt the mode with the lower median corner error **only if** all hold:
  - on photos both register, its median mm < the rules' median;
  - it registers ≥ 1 photo the rules reject;
  - per-holder identity parity is within 0.05.

  If no mode passes, **stop and report to the owner.** Don't build the optional local-refinement stage without the owner's go-ahead.
- [ ] **Step 7 (if adopted):** Record the adopted mode and checkpoint path in the results file. They are passed as CLI flags from now on; never write them to `.env`. Run `cardlab process --corner-net <mode> --corner-checkpoint <dir>`, then `cardlab recenter` and `cardlab centering-check`. Report registration share (overall, focus, slab) and front/back centering coverage against 42.9 % / 88.0 %, plus 3 rules-vs-net picture pairs saved under `dataset/corner_pairs/`.
- [ ] **Step 8:** Commit the results file.

---

# Part B — Step 2: more data and self-supervised adaptation

Order: Tasks 7–9 come first, then **Task 10 starts the daily collection**. Tasks 11–13 run while collection accumulates.

### Task 7: Set registry and per-set title matching

**Files:**
- Create: `cardlab/sets.py`
- Modify: `cardlab/config.py` (`collect_sets: tuple[str, ...] = ("sv01",)`, `test_set_id: str = "sv01"`, `free_space_min_gib: float = 5.0`, `cards_extra_path` → `cardlab_dir / "cards_extra.jsonl"`)
- Test: `tests/cardlab/test_sets_neural.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) SetInfo: set_id: str; code: str; names: tuple[str, ...]; printed_total: int; tcgdex_id: str`
  - `SETS: dict[str, SetInfo]`: sv01 (`SVI`, "Scarlet & Violet", 198) and every SV-era English set whose code or name is already in `sources.OTHER_SET`: PAL, OBF, MEW ("151"), PAR, PAF, TEF, TWM, SFA, SCR, SSP, PRE, JTG, DRI, BLK, WHT. The `printed_total` and `tcgdex_id` values are **verified once against tcgdex** (Step 5) and recorded in the results file.
  - `NON_SV_FOREIGN: re.Pattern`: the parts of `OTHER_SET` that are not an SV-era English set (JP/JPN/Japanese, `SV1[VSA]`, `SV-P`, Chinese, Korean, SWSH/Sword & Shield, SVP/Black Star Promo, SVE, MEP, Sun & Moon, XY).
  - `title_set_ids(title: object) -> list[str]`: the `SETS` ids whose code (`\b<CODE>\s*EN\b`) or name appears in the title.
  - `foreign_set_title(title: object, set_id: str) -> bool`: `NON_SV_FOREIGN` matches, or `title_set_ids` names a set ≠ `set_id`.

- [ ] **Step 1: Write the failing tests**

```python
REV3B_FLAGGED = [...]   # the five flagged titles from tests/cardlab/test_sources_rev3b.py, copied
REV3B_CLEAN = [...]     # its two unflagged titles

def test_sv01_matches_old_rule_on_known_titles():
    for t in REV3B_FLAGGED + REV3B_CLEAN + EXTRA_TITLES:
        assert foreign_set_title(t, "sv01") == other_set_title(t)

def test_own_set_not_foreign():
    t = "Iono 254/193 Paldea Evolved PSA 10"
    assert foreign_set_title(t, "sv01") and not foreign_set_title(t, SET_ID_FOR_PAL)

def test_japanese_foreign_everywhere():
    assert all(foreign_set_title("Iono 254/193 PAL JP PSA 10", s) for s in SETS)
```

`EXTRA_TITLES`: one title per set name and per code, plus "SV1V" / "SWSH" / "Korean" titles. `SET_ID_FOR_PAL` is the registry id whose code is `PAL`.

- [ ] **Step 2: Run the tests and confirm they fail.** Run: `pytest tests/cardlab/test_sets_neural.py -v`.
- [ ] **Step 3: Implement `cardlab/sets.py`.** Leave `sources.OTHER_SET` and `other_set_title` unchanged. Existing callers keep them until Task 9 switches them.
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_sets_neural.py -v && pytest -q`.
- [ ] **Step 5: Live check.** For each set, fetch `https://api.tcgdex.net/v2/en/sets/<tcgdex_id>` and confirm `cardCount.official == printed_total`. Fix any mismatch, re-run the tests, and record the table in the results file.
- [ ] **Step 6: Commit.**

### Task 8: Card lists and pristine URLs from tcgdex

**Files:**
- Create: `cardlab/tcgdex.py`
- Modify: `cardlab/sources.py` (add `read_scope_cards`), `cardlab/cli.py` (`cards-sync`; `_scope` uses `read_scope_cards`), `cardlab/fetch.py` (`FREE_SPACE_MIN_BYTES` → `int(settings.free_space_min_gib * 1024**3)`, default unchanged at 5 GiB)
- Test: `tests/cardlab/test_tcgdex_neural.py`

**Interfaces:**
- Consumes: `SETS`, `SetInfo` (Task 7); `sources.CARD_COLUMNS`, `read_cards`, `scope_cards`.
- Produces:
  - `RARITY_RANK: dict[str, int]`: tcgdex rarity → rank. `Common` 0, `Uncommon` 1, every rare-or-above string ≥ 2. Align the exact values with the `rarity_rank` already in B's `silver/cards.jsonl` for sv01 (Step 5).
  - `fetch_set_cards(info: SetInfo, client: httpx.Client) -> pd.DataFrame` with `CARD_COLUMNS`: `card_id = f"{info.set_id}-{localId}"`, `set_id = info.set_id`, `image_url_hi = f"{image}/high.webp"`. Cards without an image get `image_url_hi = None`.
  - `sync_cards(settings: Settings, set_ids: list[str], client: httpx.Client | None = None) -> Path`: it writes or replaces those sets' rows in `settings.cards_extra_path` (JSONL, via `guard_write`).
  - `read_scope_cards(settings: Settings) -> pd.DataFrame`: B's cards plus the extras. B wins on a duplicate `card_id`. Filtered to `settings.collect_sets`, then `scope_cards(..., settings.scope_min_rarity_rank)`.

- [ ] **Step 1: Write the failing tests** (respx-mocked tcgdex)

```python
def test_fetch_set_cards_columns_and_ids(respx_mock):
    mock_set(respx_mock, "sv02", cards=[("001", "Common", "https://x/001"), ("254", "Special illustration rare", "https://x/254")])
    df = fetch_set_cards(SETS[PAL_ID], httpx.Client())
    assert list(df.columns) == CARD_COLUMNS
    assert df.loc[1, "card_id"] == f"{PAL_ID}-254" and df.loc[1, "image_url_hi"] == "https://x/254/high.webp"
    assert df.loc[1, "rarity_rank"] >= 2 and df.loc[0, "rarity_rank"] == 0

def test_read_scope_cards_filters_sets_and_prefers_b(tmp_path, b_cards_sv01, extras_sv01_sv02):
    s = settings_with(tmp_path, collect_sets=("sv01",))
    assert set(read_scope_cards(s)["set_id"]) == {"sv01"}
    s2 = settings_with(tmp_path, collect_sets=("sv01", PAL_ID))
    out = read_scope_cards(s2)
    assert out.loc[out.card_id == "sv01-253", "name"].item() == "name from B"

def test_disk_floor_is_a_setting():
    assert fetch_min_free_bytes(Settings(free_space_min_gib=2.0)) == 2 * 1024**3
```

`fetch_min_free_bytes(settings) -> int` is a small helper in `fetch.py`, used in `_fetch_all`.

- [ ] **Step 2: Run the tests and confirm they fail.**
- [ ] **Step 3: Implement it.** The tcgdex set endpoint lists cards with `localId` and `image`. A card's rarity needs `GET /v2/en/cards/<set>-<localId>`. Fetch those with a small concurrency limit (`download_concurrency`) and the existing `fetch.HEADERS`.
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_tcgdex_neural.py -v && pytest -q`.
- [ ] **Step 5: Live check.** `cardlab cards-sync --set sv01` must give the same in-scope `card_id` set as B (93 cards) once `RARITY_RANK` is aligned. Record any difference. B stays authoritative for sv01 either way.
- [ ] **Step 6: Commit.**

### Task 9: Multi-set collection with grade 8 first

**Files:**
- Modify: `cardlab/collect.py`, `cardlab/cli.py` (`collect --grade 8`, `--sets`)
- Test: `tests/cardlab/test_collect_neural.py`

**Interfaces:**
- Consumes: `SETS`, `foreign_set_title`, `title_set_ids` (Task 7); `read_scope_cards` (Task 8).
- Produces:
  - `raw_name(set_id: str) -> str` → `f"{set_id}.jsonl"`. For sv01 that is `"sv01.jsonl"`, the existing file.
  - `_title_number(title, printed_total: int = 198)`, `_match_confidence(title, local_id, set_id: str = "sv01") -> str`. The same logic as today, with `foreign_set_title(title, set_id)` and the set's `printed_total`. Defaults keep the old behaviour.
  - `_sweep_query(card: dict, graded: bool, grade: float | None = None) -> str`. sv01 queries are unchanged. Other sets: `"<name> <local_id> <set names[0]>"`. Graded: `+ " PSA"`. With a grade: `+ " PSA 8"` (the integer grade).
  - `collect_scope(client, cards, settings, pages=None, graded=False, refresh=False, grade: float | None = None) -> int`. Each card's rows go to `raw_ebay/raw_name(card["set_id"])`. The sweep name is `"general"`, `"graded"`, or `f"graded{int(grade)}"`.
  - `read_ebay_raw(raw_dir)`: the re-flag uses `foreign_set_title(title, card_set_id or "sv01")`, not `other_set_title`.
  - `parse_summary` passes `card["set_id"]` into `_match_confidence`.
  - CLI: `collect [--graded] [--grade 8] [--sets sv01,sv02,…]`. `--sets` overrides `collect_sets` for that run.

- [ ] **Step 1: Write the failing tests** (respx-mocked Browse; reuse `test_collect_stage2.py`'s token/search mocking pattern in the new file)

```python
def test_other_set_rows_go_to_their_own_file(tmp_path, respx_mock):
    collect_scope(client, cards_one_pal_card(), settings(tmp_path))
    assert (raw_dir(tmp_path) / f"{PAL_ID}.jsonl").exists()
    assert not (raw_dir(tmp_path) / "sv01.jsonl").exists()

def test_read_ebay_raw_keeps_own_set_titles(tmp_path):
    write_raw(tmp_path, PAL_ID, title="Iono 254/193 Paldea Evolved PSA 10", card_set_id=PAL_ID, match_confidence="high")
    assert read_ebay_raw(raw_dir(tmp_path)).loc[0, "match_confidence"] == "high"

def test_sv01_row_naming_pal_still_mismatch(tmp_path):
    write_raw(tmp_path, "sv01", title="Iono 254/193 Paldea Evolved PSA 10", card_set_id="sv01", match_confidence="high")
    assert read_ebay_raw(raw_dir(tmp_path)).loc[0, "match_confidence"] == "mismatch"

def test_grade8_sweep_has_its_own_key(tmp_path, respx_mock):
    collect_scope(client, cards, s, graded=True); n1 = calls(respx_mock)
    collect_scope(client, cards, s, graded=True, grade=8.0)
    assert calls(respx_mock) > n1
    assert {r["sweep"] for r in read_sweeps(tmp_path)} == {"graded", "graded8"}
    assert last_query(respx_mock).endswith("PSA 8")

def test_match_confidence_uses_set_total():
    assert _match_confidence("Iono 254/193 Paldea Evolved PSA 10", "254", PAL_ID) == "high"
    assert _match_confidence("Iono 254/193 PSA 10", "254", "sv01") == "mismatch"
```

- [ ] **Step 2: Run the tests and confirm they fail.**
- [ ] **Step 3: Implement it.** Search for every other caller of `other_set_title` (`sources._confidence`, `collect`) and switch the ones that see a set id to `foreign_set_title`. List each changed call in the commit message.
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_collect_neural.py -v && pytest -q`. Expected: all existing collect/sources tests still green.
- [ ] **Step 5: Commit.**

### Task 10: Live — choose the sets and start daily collection

- [ ] **Step 1: Measure volume.** For every SV-era set in `SETS` except sv01, make **one** Browse search per set: `"<set names[0]> PSA 8"` with `graded_search_filter`, `limit=1`. Read `total`. Record a table of set → total in the results file. Pick the **six or more** highest. That's the planner's call; the owner may override it.
- [ ] **Step 2:** Run `cardlab cards-sync --set <each chosen set>`. Then run the existing pristine fetch for the new cards (the same command that fetched sv01's pristine images; see `cardlab fetch --help`). Record cards in scope per set and pristine `ok` counts.
- [ ] **Step 3: The daily routine** (run it now, then once per UTC day until the owner says stop). Stop the routine for the day when `DailyCapReached` is printed:
  ```bash
  cardlab collect --graded --grade 8 --sets <chosen,…>
  cardlab collect --graded --sets <chosen,…>
  cardlab galleries
  cardlab fetch --limit-per-card 25
  ```
  Record calls used, and new PSA 8 / 9 / 10 listings per set, in a dated table in the results file.
- [ ] **Step 4:** Don't run `ingest` / `process` / `dataset` until Task 11 is merged.

### Task 11: Re-matching, `train_only`, frozen sv01 folds and the cross-set leak check

**Files:**
- Modify: `cardlab/sources.py` (`rematch_card`), `cardlab/ingest.py`, `cardlab/dataset.py`, `cardlab/config.py` (`frozen_splits_path` → `dataset_dir / "splits_frozen.json"`)
- Test: `tests/cardlab/test_dataset_neural.py`

**Interfaces:**
- Consumes: `title_set_ids`, `SETS` (Task 7); `read_scope_cards` (Task 8).
- Produces:
  - `rematch_card(title: object, scope: pd.DataFrame) -> str | None`. Exactly one set named by `title_set_ids`, that set's `NNN/<printed_total>` in the title, and that `card_id` in `scope` → the card id. Otherwise `None`.
  - In `ingest`: a row with `match_confidence == "mismatch"` and `rematch_card(...)` not `None` gets `card_id`, `card_set_id`, `card_local_id` replaced and `match_confidence = "rematched"`. `build_labels` treats `"rematched"` like `"high"`. Rows are never dropped.
  - `dataset.run`:
    - If `frozen_splits_path` exists, its `by_card` is the fold map for `test_set_id` cards. Otherwise build it with `split_by_card(<test-set card ids>, 5, 0)` and write it.
    - A test-set card missing from the frozen map raises `ValueError`, naming it.
    - Manifest column `train_only: bool` = `card_set_id != settings.test_set_id`. `fold` is `<NA>` for those rows.
  - `find_cross_set_leaks(manifest: pd.DataFrame, test_set_id: str) -> pd.DataFrame`, with columns `kind, key`. It flags any `group`, `sha256` or `phash_cluster` containing both test-set and `train_only` rows, and any `train_only` row with a non-null `fold`. `dataset.run` raises if it is non-empty.
  - `always9_baseline(manifest: pd.DataFrame) -> dict` → `{"n": int, "exact": float, "per_grade": {8: int, 9: int, 10: int}}`, over test-set physical groups with a point label in (8, 9, 10). It uses the same row selection as `grader.train_grader`, minus the coverage filter: report both with and without it.

- [ ] **Step 1: Write the failing tests**

```python
def test_rematch_card():
    scope = cards(["sv01-254", f"{PAL_ID}-254"])
    assert rematch_card("Iono 254/193 Paldea Evolved PSA 10", scope) == f"{PAL_ID}-254"
    assert rematch_card("Pokemon Miraidon SVP 013 Promo PSA 9", scope) is None
    assert rematch_card("Iono 254/193 Paldea Evolved Obsidian Flames PSA 10", scope) is None

def test_sv01_folds_survive_row_reordering(tmp_path):
    run_dataset(tmp_path, measured_sv01_only()); first = read_splits(tmp_path)
    run_dataset(tmp_path, shuffled(measured_sv01_only() + other_set_rows()))
    assert read_splits(tmp_path) == first

def test_other_set_rows_are_train_only(tmp_path):
    m = run_dataset(tmp_path, measured_sv01_only() + other_set_rows())
    other = m[m.card_set_id != "sv01"]
    assert other.train_only.all() and other.fold.isna().all() and not m[m.card_set_id == "sv01"].train_only.any()

def test_cross_set_leak_detected():
    leaks = find_cross_set_leaks(manifest_with_shared_sha_across_sets(), "sv01")
    assert list(leaks["kind"]) == ["sha256"]

def test_existing_grader_ignores_train_only(tmp_path):
    bundle = train_grader(manifest_sv01_plus_other(), settings(tmp_path))
    assert n_training_rows(bundle) == n_sv01_groups

def test_always9_baseline():
    assert always9_baseline(manifest_grades([8, 9, 9, 10]))["exact"] == 0.5
```

`n_training_rows(bundle)` reads it from the bundle's metrics. If no such field exists, assert on the returned per-grade counts instead.

- [ ] **Step 2: Run the tests and confirm they fail.**
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_dataset_neural.py -v && pytest -q`.
- [ ] **Step 5: Live — freeze the current split first.** Copy `dataset/splits.json` (from the stage-2 run) to `dataset/splits_frozen.json` **before** any re-processing. Record its sha256 and the fold sizes (expected 19/19/19/18/18) in the results file.
- [ ] **Step 6: Live — rebuild.** Run `cardlab ingest && cardlab process && cardlab dataset`, using `--corner-net/--corner-checkpoint` if Task 6 adopted a mode. Record:
  - how many of the 842 PSA listings flagged as other-set were `rematched`, by grade;
  - labelled physical cards per grade, sv01 vs train-only, against 500 per grade;
  - `always9_baseline` on the sv01 test groups;
  - `leak check: PASS` (both checks).
- [ ] **Step 7: Commit.**

### Task 12: `embed --model-path`

**Files:**
- Modify: `cardlab/embed.py`, `cardlab/cli.py`
- Test: `tests/cardlab/test_embed_neural.py`

**Interfaces:**
- Produces: `cardlab embed --model-path DIR`. It builds `DinoV3Encoder(model_name=str(DIR))`, and the embedding cache directory is `_model_dir(settings, str(DIR))`, so adapted and frozen vectors never mix. `--model-path` and `--model` are mutually exclusive.

- [ ] **Step 1: Write the failing test.** With a fake encoder factory injected (follow `test_embed_run.py`'s pattern), `--model-path /x/ssl-dinov3-2026-12-01` writes vectors under a directory whose name contains `ssl-dinov3-2026-12-01`, and not under the frozen model's directory.
- [ ] **Step 2: Run the test and confirm it fails.** Then **Step 3**: implement it. **Step 4**: run the test and confirm it passes, plus `pytest -q`. **Step 5**: commit.

### Task 13: Self-supervised adaptation and its gate

**Files:**
- Create: `cardlab/ssl.py`
- Modify: `cardlab/cli.py` (`ssl-train`, `ssl-gate`)
- Test: `tests/cardlab/test_ssl_neural.py`

**Interfaces:**
- Consumes: `manifest.parquet` with `train_only`, `card_set_id`, `sha256` (Task 11); `register.from_row`, `regions.cut_regions(img, reg, settings) -> list[RegionTile]`, `embed.prepare_tile(tile) -> np.ndarray`; `probe.fit_probe`; `hf_backbone` (Task 3); `--model-path` (Task 12).
- Produces:
  - `ssl_crop_table(manifest: pd.DataFrame, test_set_id: str) -> pd.DataFrame` with columns `photo_id, local_path, tile_name`. It keeps rows with `card_set_id != test_set_id`, minus any row whose `sha256` appears on a test-set row. Gradable tiles only.
  - `defect_safe_augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray`: random resized crop with scale ≥ 0.6 (aspect 3/4–4/3), flips, 90° rotations, brightness/contrast ±15 %, hue ±0.02, and JPEG q ≥ 70. **No** blur, solarise, grayscale, or erasing.
  - `class DinoSSL(nn.Module)`, `__init__(self, backbone_factory: Callable[[], nn.Module], out_dim: int = 4096)`. Student and teacher (same init) each have a 3-layer projection head. `ema_update(momentum: float)`. Loss: DINO cross-entropy with teacher centering (centre momentum 0.9) and temperatures student 0.1 / teacher 0.04, over 2 global (224 px) + 4 local (96 px) views per crop.
  - `ssl_train(crops: pd.DataFrame, out_dir: Path, *, steps: int, batch_size: int, lr: float = 5e-5, backbone_factory, settings: Settings, seed: int = 0) -> Path`. It saves the **teacher backbone** with `save_pretrained(out_dir)` when it is a Hugging Face model (so `AutoModel.from_pretrained(out_dir)` loads it), plus `ssl_config.json` (n_crops, steps, seed, augment list) and `ssl_metrics.json` (loss per 100 steps).
  - `heldout_probe_metrics(table: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> dict` → `{"balanced": float, "log_loss": float, "n": int}`. For each sv01 fold f: `fit_probe` on the other folds' rows, predict fold f. Pool the predictions. It uses sv01 rows only.
  - CLI:
    - `cardlab ssl-train --steps N [--tiny]` writes to `models_dir/ssl-dinov3-<UTC date>/`.
    - `cardlab ssl-gate --model-path DIR` embeds the sv01 tiles with `DIR` (Task 12) and runs `heldout_probe_metrics` for frozen and adapted. It prints both and `ADOPT` only when **both** `balanced` is higher and `log_loss` is lower.

- [ ] **Step 1: Write the failing tests**

```python
def test_ssl_crops_exclude_test_set_sha256():
    m = manifest_rows([("sv01", "sha_a"), (PAL_ID, "sha_a"), (PAL_ID, "sha_b")])
    assert set(ssl_crop_table(m, "sv01")["sha256"]) == {"sha_b"}

def test_augment_keeps_thin_white_edge():
    tile = np.full((128, 128, 3), 120, np.uint8); tile[:, 60:62] = 250   # a 2-px whitening line
    for i in range(50):
        out = defect_safe_augment(tile, np.random.default_rng(i))
        assert line_contrast(out) >= 0.8 * line_contrast(tile)

def test_dino_loss_drops_on_tiny_run(tmp_path):
    out = ssl_train(tiny_crops(tmp_path), tmp_path / "m", steps=30, batch_size=4,
                    backbone_factory=TinyBackbone, settings=settings(tmp_path))
    losses = json.loads((out / "ssl_metrics.json").read_text())
    assert losses[-1]["loss"] < losses[0]["loss"]

def test_ema_update_moves_teacher_toward_student():
    m = DinoSSL(TinyBackbone, out_dim=64); perturb(m.student); before = dist(m)
    m.ema_update(0.9); assert dist(m) < before

def test_heldout_probe_metrics_never_sees_own_fold():
    t, v = separable_by_fold_table()   # fold f's labels are flipped relative to the others
    assert heldout_probe_metrics(t, v, Settings())["balanced"] < 0.2
```

`ssl_crop_table` returns `photo_id, sha256, local_path, tile_name` (the `sha256` column is needed by this test).

- [ ] **Step 2: Run the tests and confirm they fail.**
- [ ] **Step 3: Implement `cardlab/ssl.py`.** If continuing self-distillation on the Hugging Face DINOv3 ConvNeXt port is impractical (e.g. no usable pooled output for the heads), switch the objective to BYOL. Keep the same interfaces and record the reason in `ssl_config.json` and the results file (spec §5.3).
- [ ] **Step 4: Run the tests and confirm they pass.** Run: `pytest tests/cardlab/test_ssl_neural.py -v && pytest -q`.
- [ ] **Step 5: Commit.**
- [ ] **Step 6: Live — train when there is enough data.**
  - Start when `ssl_crop_table` has ≥ 30,000 crops. That's the planner's call; record the count.
  - Run `cardlab ssl-train --steps 20000`.
  - Run `cardlab ssl-gate --model-path <dir>`.
  - Record frozen vs adapted `balanced` / `log_loss` / `n`, the decision, wall time and device.
  - If the decision is not `ADOPT`, record it and stop. The frozen DINOv3 stays the default for step 3.
- [ ] **Step 7: Commit the results file.**

### Task 14: Final verification and hand-off

- [ ] **Step 1:** `pytest -q`. Expected: all pass, with a count ≥ 347 plus the new tests. Record the count.
- [ ] **Step 2:** `cardlab --help` lists `corner-label`, `corner-import`, `corner-synth`, `corner-train`, `corner-bench`, `cards-sync`, `ssl-train`, `ssl-gate`.
- [ ] **Step 3:** At the top of the results file, write a "For the owner" summary in one table:
  - corner error before and after;
  - centering coverage;
  - labelled cards per grade (sv01 vs train-only);
  - the always-9 baseline;
  - the SSL gate result;
  - what step 3 can use: corner mode, SSL model dir or frozen, and the manifest path.
- [ ] **Step 4:** Update `README.md` "Current results" and "Roadmap" with links to the new spec and results. Commit.
