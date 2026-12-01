# cardlab step 3 — GraderNet Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and evaluate `GraderNet`, a trained network that predicts PSA 8 / 9 / 10 for a physical card from all its listing photos. It pairs each region crop with the pristine reference, pools with attention, has an ordinal head, and works on slab and raw cards. Six ablations answer "why this architecture?".

**Architecture:** Five focused modules:
- `gn_data` builds one *bag* of token references per physical-card group from the manifest.
- `gn_tiles` turns a token into encoder-ready photo and reference images (masked, oriented, aligned, augmented), cached on disk.
- `gn_model` is the network: shared DINOv3 encoder → token MLP → gated attention → CORN head, plus a gradient-reversal holder adversary.
- `gn_train` runs the frozen sv01 folds with inner validation, seeds and a decision bias.
- `gn_eval` produces metrics, holder splits, ablations and the adoption verdict.

`gn_viz` renders attention pictures for slides.

**Tech Stack:** Python ≥ 3.11, torch, transformers (DINOv3 ConvNeXt-Tiny), OpenCV, pandas, typer, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-cardlab-grader-net-design.md`. Its evaluation rules come from `docs/superpowers/specs/2026-11-29-cardlab-neural-steps-1-2-design.md` §6. Read both.

**Depends on:** `docs/superpowers/plans/2026-11-30-cardlab-neural-fixes.md` **Task 1** (`HfBackbone(trainable=…)`, `save_pretrained`, `tests/cardlab/tiny_hf.py`). Do not start Task 3 of this plan before that task is merged.

**Two refinements of the spec, found while reading the code:**
- Spec §3.6.1 says outside-card pixels are set to "the tile's mean border colour". `embed.prepare_tile` already masks outside the card to grey 128 and orients every corner and edge the same way. GraderNet reuses it, so frozen and fine-tuned runs see identical crops. The ≤ 0.5 mm ring is added by dilating the tile mask before `prepare_tile`.
- Spec §3.6.3 says the adversary's unlabelled raw tokens exclude "sv01 test photos". Test photos differ per fold, so the adversary excludes **all** sv01 photos, matched by set and by sha256 (the rule the SSL crop table uses). This is stricter and simpler.

## Global Constraints

- Branch `cardlab-neural`. Offline tests only: `TinyBackbone` and `tests/cardlab/tiny_hf.py`, no downloads, no network.
- Don't edit existing test files. Never loosen a test. `pytest -q` is green before every commit.
- Never open, print or edit `.env`. Never revert, checkout or stash `docs/superpowers/STEERING.md`.
- Training code picks its device CUDA → MPS → CPU (`cornertrain.select_device`).
- New dependencies, if any, go in the optional `train` extra.
- Grades are `(8.0, 9.0, 10.0)` (`grader.GRADES`). Labels come from `grader._best_point_label`.
- Folds: `fold` from the manifest (frozen sv01 folds). `train_only` rows join every training split and are **never** scored in sv01 metrics.
- Inner validation fold for outer fold *f* = `(f + 1) % 5`. Outer fold *f* is never used for early stopping or for tuning β.
- Holder type is **never** a model input. Drop `holder_none`, `holder_sleeve`, `holder_toploader` and `holder_slab` from the measurement vector.
- Team bar: exact > always-9 exact on the same rows. Guardrail: balanced ≥ **0.3745**. Adoption also needs exact > the shipped `measure+dinov3` exact on the same rows.
- Every raw-card number is reported with its n and a 95 % Wilson interval.
- Live results go in `docs/superpowers/plans/2026-11-30-cardlab-grader-net-results.md`.

## Review Focus

1. **A group whose tiles are all ungradable, or whose photo file is missing on disk.** Expected: the bag is dropped with a counted reason, and training doesn't crash. Pinned in Task 1 (`test_empty_and_missing_bags_are_counted`) and Task 2 (`test_missing_photo_yields_no_tokens`).
2. **A front whose card has no pristine reference, or a back when `back_reference.png` is missing.** Expected: the token still works with a grey reference and `ref_available = 0`. Pinned in Task 2 (`test_missing_reference_is_flagged_not_fatal`).
3. **Outer-fold leakage through early stopping or β.** Expected: fold *f* rows are never seen by the fit, the early stop or the bias tuning of model *f*. Pinned in Task 4 (`test_outer_fold_never_used_for_selection`).
4. **A bag with only slab photos in the raw-card score.** Expected: it is excluded from raw metrics and counted, and never scored as raw. Pinned in Task 5 (`test_raw_score_excludes_slab_only_bags`).
5. **`train_only` bags appearing in sv01 metrics, or sv01 photos in the adversary's unlabelled pool.** Pinned in Task 1 (`test_unlabelled_pool_excludes_sv01_by_set_and_sha`) and Task 5 (`test_train_only_never_scored`).

---

## File structure

| File | Responsibility |
|---|---|
| `cardlab/gn_data.py` | `TokenRef`, `Bag`, `build_bags`, `unlabelled_raw_bags`, `measure_vector` |
| `cardlab/gn_tiles.py` | Reference tiles, alignment, ring mask, square resize, holder augmentation, token cache |
| `cardlab/gn_model.py` | `GraderNetConfig`, `VARIANTS`, `GraderNet`, `GradReverse`, `corn_loss`, `corn_probs`, `set_trainable_stages` |
| `cardlab/gn_train.py` | Batching, `train_one`, `tune_bias`, `run_cv`, `refit_final` |
| `cardlab/gn_eval.py` | Metrics, Wilson CI, holder splits, other-set raw CV, ablation table, adoption |
| `cardlab/gn_viz.py` | Attention pictures |
| `cardlab/cli.py` (modify) | `gn-cache`, `train-grader-net`, `grader-net-report` |
| `tests/cardlab/test_gn_*.py` (new) | One per task |

---

### Task 1: Bags from the manifest

**Files:**
- Create: `cardlab/gn_data.py`
- Test: `tests/cardlab/test_gn_data.py`

**Interfaces:**
- Consumes: `manifest.parquet` (rows = photo × tile; columns include `photo_id, sha256, local_path, tile_name, gradable, gradable_reason, sharpness, glare_frac, px_per_mm, holder, is_back, card_id, card_set_id, group, fold, train_only, label_lo, label_hi, label_source_rank`); `grader._best_point_label`, `grader.grader_features`, `grader.MEASURE_COLUMNS`; `regions.REGION_NAMES`; `regions.SharpnessRefs` (the per-card, per-region sharpness reference, the same one gradability uses).
- Produces:
  - `@dataclass(frozen=True) TokenRef: photo_id: str; sha256: str; local_path: str; tile_name: str; side: str ("front"|"back"); holder: str; quality: tuple[float, float, float]` (sharpness / reference, glare_frac, px_per_mm; NaN → 0).
  - `@dataclass Bag: group: int; card_id: str; card_set_id: str; grade: float | None; fold: int | None; train_only: bool; tokens: list[TokenRef]; measure: np.ndarray` (float32, `MEASURE_COLUMNS` minus the 4 `holder_*` columns, NaN kept).
  - `MEASURE_KEEP: list[str]`: `MEASURE_COLUMNS` without `holder_none`, `holder_sleeve`, `holder_toploader` and `holder_slab`.
  - `build_bags(manifest: pd.DataFrame, sharp_refs: SharpnessRefs, centering: str = "align") -> tuple[list[Bag], dict[str, int]]`. One bag per `group` with a point label in `GRADES`. Tokens = rows with `gradable` true. Returns the bags and a counter: `{"bags": n, "no_label": n, "no_gradable_tokens": n}`.
  - `unlabelled_raw_bags(manifest: pd.DataFrame, sharp_refs: SharpnessRefs, test_set_id: str) -> list[Bag]`. Groups with **no** label, whose non-slab gradable tokens come from sets ≠ `test_set_id`, excluding any token whose `sha256` appears on a `test_set_id` row. `grade = None`, `fold = None`, `train_only = True`.

- [ ] **Step 1: Write the failing tests** (build a small manifest fixture in the test file: 3 sv01 groups with grades 8/9/10, 1 group with no label, 1 group with all tiles ungradable, 2 other-set groups, one unlabelled other-set group sharing a sha256 with an sv01 row)

```python
def test_one_bag_per_labelled_group():
    bags, counts = build_bags(manifest_fixture(), refs_fixture())
    assert sorted(b.grade for b in bags if not b.train_only) == [8.0, 9.0, 10.0]
    assert counts["no_label"] >= 1 and counts["no_gradable_tokens"] == 1

def test_tokens_are_gradable_and_sided():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    t = bags[0].tokens[0]
    assert t.side in ("front", "back") and t.tile_name in REGION_NAMES and len(t.quality) == 3

def test_measure_vector_has_no_holder_columns():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    assert len(bags[0].measure) == len(MEASURE_KEEP)
    assert not any(c.startswith("holder_") for c in MEASURE_KEEP)

def test_train_only_bags_have_no_fold():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    other = [b for b in bags if b.card_set_id != "sv01"]
    assert other and all(b.train_only and b.fold is None for b in other)

def test_empty_and_missing_bags_are_counted():
    _, counts = build_bags(manifest_fixture(), refs_fixture())
    assert counts["bags"] + counts["no_label"] + counts["no_gradable_tokens"] == n_groups(manifest_fixture())

def test_unlabelled_pool_excludes_sv01_by_set_and_sha():
    pool = unlabelled_raw_bags(manifest_fixture(), refs_fixture(), "sv01")
    shas = {t.sha256 for b in pool for t in b.tokens}
    assert "sha_shared_with_sv01" not in shas and all(b.card_set_id != "sv01" for b in pool)
    assert all(t.holder != "slab" for b in pool for t in b.tokens)
```

- [ ] **Step 2:** Run `pytest tests/cardlab/test_gn_data.py -v`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** Implement `cardlab/gn_data.py`. Build `measure` with `grader.grader_features(rows, with_nn=False, centering=centering)`, then select `MEASURE_KEEP`.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_gn_data.py -v && pytest -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(gradernet): bags of region tokens from the manifest`.

### Task 2: Token images: reference pairing, ring mask, augmentation, cache

**Files:**
- Create: `cardlab/gn_tiles.py`
- Modify: `cardlab/cli.py` (command `gn-cache`)
- Test: `tests/cardlab/test_gn_tiles.py`

**Interfaces:**
- Consumes: `TokenRef`, `Bag` (Task 1); `regions.cut_regions(img, reg, settings) -> list[RegionTile]`; `embed.prepare_tile(tile)`, `embed.edge_chunks(strip)`; `register.from_row`, `embed._join_registration` (adds geometry columns); `pristine.load_pristine(path).canon_bgr` (1024×1430); `settings.back_reference_path`; the `ctr_affine` / `ctr_method` columns written by `cardlab recenter`; `synth.add_glare`.
- Produces:
  - `INPUT_PX = 224`
  - `to_square(img: np.ndarray, size: int = INPUT_PX) -> np.ndarray`: pad to square with grey 128 (centred), then resize to `size`.
  - `ring_px(tile: RegionTile, ring_mm: float) -> int` = `round(ring_mm * tile.px / tile_height_mm)`, where `tile_height_mm` comes from `canonical_box`. Applied by dilating `tile.mask` with an elliptical kernel before `prepare_tile`. Default `RING_MM = 0.5`.
  - `reference_canon(pristine_canon: np.ndarray, affine: np.ndarray | None) -> np.ndarray`: the canon warped so its artwork lands where the photo's artwork is. `None` returns the canon unchanged.
  - `reference_tiles(canon: np.ndarray, settings: Settings) -> dict[str, RegionTile]`: `cut_regions` on `canon`, with a registration whose quad is the canon's own corners.
  - `@dataclass TokenImages: photo: list[np.ndarray]; ref: list[np.ndarray]; ref_available: bool; ref_aligned: bool`. Lists of `INPUT_PX` squares: one entry for corners and `surface_art`, one per `edge_chunks` square for edges, in the same order for `photo` and `ref`.
  - `token_images(token: TokenRef, photo_img: np.ndarray, reg_row: dict, card_canon: np.ndarray | None, back_canon: np.ndarray | None, settings: Settings, ring_mm: float = RING_MM) -> TokenImages | None`. It returns `None` when the tile can't be cut. A missing reference gives grey 128 `ref` images and `ref_available = False`. `ref_aligned` is True only for fronts with `ctr_method == "align"` and a usable affine.
  - `holder_augment(img: np.ndarray, is_slab: bool, rng: np.random.Generator) -> np.ndarray`. Non-slab: with p = 0.3, add slab-like glare streaks (`synth.add_glare`), haze (blend toward white 5–15 %) and contrast × 0.85–0.95. Slab: with p = 0.2, mild unsharp mask (amount 0.3–0.6) and dehaze (contrast × 1.05–1.15). It never changes geometry.
  - `TokenCache(root: Path)`: `.put(photo_id: str, tile_name: str, images: TokenImages)`, `.get(photo_id, tile_name) -> TokenImages | None`. One `.npz` per photo, with JPEG-encoded images (q 95).
  - `build_cache(bags: list[Bag], settings: Settings, root: Path, workers: int | None = None) -> dict[str, int]`. It reads each photo once, writes every token, and returns `{"photos": n, "tokens": n, "missing_photo": n, "uncuttable": n, "no_reference": n}`.
  - CLI `cardlab gn-cache` builds bags from `manifest.parquet` (labelled and unlabelled), then the cache at `cardlab_dir / "gn_cache"`.

- [ ] **Step 1: Write the failing tests** (synthetic photo from `synth.place` with the fixture art as the "pristine" canon; registration from the scene's GT quad)

```python
def test_reference_tile_matches_photo_tile_on_clean_scene():
    ti = token_images(token("corner_tl", "front"), scene.image, reg_row(scene), art_canon, None, settings())
    assert ti.ref_available and np.mean(np.abs(ti.photo[0].astype(int) - ti.ref[0].astype(int))) < 12

def test_alignment_direction():
    # art shifted 20 px right inside the card; the affine from align_to_reference
    shifted_photo, affine = shifted_scene_and_affine(dx=20)
    ref = reference_canon(art_canon, affine)
    assert best_shift_x(ref, canon_of(shifted_photo)) == 0

def test_edge_tokens_have_matching_chunk_lists():
    ti = token_images(token("edge_t", "front"), scene.image, reg_row(scene), art_canon, None, settings())
    assert len(ti.photo) == len(ti.ref) > 1 and ti.photo[0].shape == (INPUT_PX, INPUT_PX, 3)

def test_ring_keeps_half_mm_outside():
    t = corner_tile(scene); r = ring_px(t, 0.5)
    assert r == round(0.5 * t.px / tile_height_mm(t)) and r >= 1

def test_outside_ring_is_grey():
    ti = token_images(token("corner_tl", "front"), slab_scene.image, reg_row(slab_scene), art_canon, None, settings())
    assert (far_outside_pixels(ti.photo[0]) == 128).all()   # slab plastic beyond the ring is gone

def test_missing_reference_is_flagged_not_fatal():
    ti = token_images(token("corner_tl", "front"), scene.image, reg_row(scene), None, None, settings())
    assert not ti.ref_available and (ti.ref[0] == 128).all()

def test_missing_photo_yields_no_tokens(tmp_path):
    counts = build_cache([bag_with_missing_file()], settings(tmp_path), tmp_path / "c")
    assert counts["missing_photo"] == 1 and counts["tokens"] == 0

def test_holder_augment_keeps_shape_and_geometry():
    out = holder_augment(tile_img, False, np.random.default_rng(1))
    assert out.shape == tile_img.shape and edge_position(out) == edge_position(tile_img)

def test_cache_roundtrip(tmp_path):
    c = TokenCache(tmp_path); c.put("p1", "corner_tl", ti)
    got = c.get("p1", "corner_tl")
    assert got.ref_aligned == ti.ref_aligned and np.abs(got.photo[0].astype(int) - ti.photo[0]).max() <= 8
```

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement it. `test_alignment_direction` decides whether `reference_canon` applies `ctr_affine` or its inverse. Pin it with the test, and say which in the docstring.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_gn_tiles.py -v && pytest -q`.
- [ ] **Step 5:** Commit: `feat(gradernet): reference-paired token images with ring mask and cache`.

### Task 3: The network

**Requires:** fix plan Task 1 merged.

**Files:**
- Create: `cardlab/gn_model.py`
- Test: `tests/cardlab/test_gn_model.py`

**Interfaces:**
- Consumes: `HfBackbone(model, trainable)`, `hf_backbone(name, trainable)`, `TinyBackbone` (`cornernet`); `tests/cardlab/tiny_hf.py::tiny_convnext`.
- Produces:
  - `@dataclass(frozen=True) GraderNetConfig: use_reference: bool = True; use_adversary: bool = True; holder_aug: bool = True; use_measure: bool = True; finetune: bool = True; pooling: str = "attention"; d: int = 256; dropout: float = 0.2; trainable_stages: tuple[int, ...] = (2, 3); adv_lambda_max: float = 0.1`
  - `VARIANTS: dict[str, GraderNetConfig]`:
    - `"A"`: defaults
    - `"B"`: `use_reference=False`
    - `"C"`: `use_adversary=False, holder_aug=False`
    - `"D"`: `use_measure=False`
    - `"E"`: `finetune=False`
    - `"F"`: `pooling="mean"`
  - `set_trainable_stages(backbone: nn.Module, stages: tuple[int, ...]) -> int`. It enables `requires_grad` only for parameters whose name matches `stages\.(\d+)\.` with that index in `stages`, freezes everything else (stem/embeddings included), and returns the number of trainable tensors. `finetune=False` → `stages=()`.
  - `class GradReverse(torch.autograd.Function)` and `grad_reverse(x: Tensor, lam: float) -> Tensor`.
  - `class GraderNet(nn.Module)`, `__init__(self, backbone: nn.Module, cfg: GraderNetConfig, n_measure: int)`. `forward(batch: dict, adv_lambda: float = 0.0) -> dict`.
    - **Batch keys:**
      - `photo [N,3,S,S]` and `ref [N,3,S,S]`: every image of every token in the batch, flattened.
      - `img_token [N]`: the token index of each image (edge chunks share a token).
      - `token_bag [T]`, `region [T]` (0–8), `side [T]` (0/1), `quality [T,4]` (3 from `TokenRef.quality` + `ref_aligned`), `ref_available [T]`.
      - `measure [B,n_measure]`, with NaN replaced by 0 and a missing-mask concatenated (so the input width is `2·n_measure`).
    - **Token features:** `f = mean over the token's images of GAP(last stage)`. With the reference, the token MLP input is `[f_p, f_p − f_r]`; without it, `f_p`. Then `+ region_emb + side_emb + Linear(quality)` → `h_i ∈ ℝ^d`.
    - **Pooling:** gated attention (Ilse et al. 2018) per bag → `b`, or the mean for `pooling="mean"`.
    - **Head input:** `[b, MLP(measure)]` when `use_measure`.
    - **Outputs:** `logits [B,2]` (CORN), `attention [T]` (zeros for mean pooling), `adv_logit [T]` (only when `use_adversary`; computed on `grad_reverse(h_i, adv_lambda)`).
  - `corn_loss(logits: Tensor[B,2], grade: Tensor[B] in {8,9,10}, class_weight: Tensor[3]) -> Tensor`: task 0 = P(>8) on all rows; task 1 = P(>9 | >8) on rows with grade > 8. Each row is weighted by `class_weight[grade]`.
  - `corn_probs(logits: Tensor[B,2]) -> Tensor[B,3]`: `p8 = 1 − σ0`, `p9 = σ0·(1 − σ1)`, `p10 = σ0·σ1`.
  - `class_weights(grades: np.ndarray) -> Tensor[3]` ∝ `1/sqrt(freq)`, normalised to mean 1.

- [ ] **Step 1: Write the failing tests**

```python
def test_forward_shapes_tiny():
    net = GraderNet(TinyBackbone(), VARIANTS["A"], n_measure=5)
    out = net(tiny_batch(bags=2, tokens=[3, 4], chunks=[1, 3, 1, 1, 2, 1, 1], measure=5), adv_lambda=0.05)
    assert out["logits"].shape == (2, 2) and out["attention"].shape == (7,) and out["adv_logit"].shape == (7,)

def test_attention_sums_to_one_per_bag():
    out = GraderNet(TinyBackbone(), VARIANTS["A"], 5)(tiny_batch(...))
    assert torch.allclose(scatter_sum(out["attention"], token_bag), torch.ones(2), atol=1e-5)

def test_corn_probs_sum_to_one_and_loss_drops():
    p = corn_probs(torch.randn(6, 2)); assert torch.allclose(p.sum(1), torch.ones(6), atol=1e-6)
    assert overfit_steps(GraderNet(TinyBackbone(), VARIANTS["A"], 5), steps=60) < 0.3  # final / first loss

def test_grad_reverse_flips_gradient():
    x = torch.ones(3, requires_grad=True); grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))

def test_set_trainable_stages_on_tiny_hf():
    b = HfBackbone(tiny_convnext(), trainable=True); set_trainable_stages(b, (2, 3))
    names = {n for n, p in b.named_parameters() if p.requires_grad}
    assert names and all(re.search(r"stages\.(2|3)\.", n) for n in names)
    assert set_trainable_stages(b, ()) == 0

def test_variant_B_ignores_reference():
    net = GraderNet(TinyBackbone(), VARIANTS["B"], 5); batch = tiny_batch(...)
    a = net(batch)["logits"]; batch["ref"] = torch.randn_like(batch["ref"])
    assert torch.allclose(a, net(batch)["logits"])

def test_holder_is_not_an_input():
    assert "holder" not in inspect.signature(GraderNet.forward).parameters
    assert not any("holder" in k for k in tiny_batch(...).keys())
```

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `cardlab/gn_model.py`. Put the net in `eval()` mode in `test_variant_B_ignores_reference`, so dropout doesn't affect the comparison.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_gn_model.py -v && pytest -q`.
- [ ] **Step 5:** Commit: `feat(gradernet): GraderNet with reference pairing, attention, CORN and holder adversary`.

### Task 4: Training: folds, inner validation, seeds, decision bias, refit

**Files:**
- Create: `cardlab/gn_train.py`
- Modify: `cardlab/cli.py` (command `train-grader-net`)
- Test: `tests/cardlab/test_gn_train.py`

**Interfaces:**
- Consumes: Tasks 1–3; `cornertrain.select_device`; `grader.exact_metrics(y_true, y_pred)` (for `exact`, `balanced`, …).
- Produces:
  - `collate(bags: list[Bag], cache: TokenCache, cfg: GraderNetConfig, rng: np.random.Generator | None, max_tokens: int = 64, max_chunks: int = 4) -> dict`. It builds a `GraderNet` batch. With `rng` (training), it samples ≤ `max_tokens` tokens per bag and ≤ `max_chunks` chunks per edge token, and applies `holder_augment` when `cfg.holder_aug`. Without `rng` (evaluation), it takes all tokens and chunks, with no augmentation. Tokens missing from the cache are skipped.
  - `@dataclass TrainResult: state_dict: dict; best_epoch: int; history: list[dict]; val_probs: np.ndarray; val_groups: list[int]`
  - `train_one(train: list[Bag], val: list[Bag], unlabelled: list[Bag], cache: TokenCache, cfg: GraderNetConfig, backbone_factory: Callable[[], nn.Module], *, seed: int, max_epochs: int = 40, patience: int = 5, bags_per_step: int = 8, lr: float = 3e-4, backbone_lr_mult: float = 0.1, warmup_epochs: int = 1, device: str | None = None) -> TrainResult`.
    - Early stopping on `val` log loss.
    - The adversary sees labelled tokens plus `unlabelled` bags (one unlabelled bag per labelled bag per step). Its target is `holder == "slab"`. λ ramps linearly 0 → `cfg.adv_lambda_max` over the first half of `max_epochs`.
    - The backbone is frozen for `warmup_epochs`, then `set_trainable_stages(cfg.trainable_stages if cfg.finetune else ())`.
  - `predict(state_dict: dict, bags: list[Bag], cache: TokenCache, cfg: GraderNetConfig, backbone_factory, device=None) -> tuple[np.ndarray [n,3], list[np.ndarray]]` returns probs and per-bag attention.
  - `tune_bias(probs: np.ndarray, y: np.ndarray, guard: float = 0.3745, step: float = 0.02, span: float = 0.6) -> np.ndarray`. β = (β8, 0, β10) on a grid over `[-span, span]`. It maximises exact accuracy of `argmax(probs + β)` subject to balanced ≥ `guard`. If no grid point meets the guard, it maximises balanced. Ties go to the smallest ‖β‖.
  - `run_cv(bags: list[Bag], unlabelled: list[Bag], cache: TokenCache, cfg: GraderNetConfig, backbone_factory, seeds: tuple[int, ...], out_dir: Path, **train_kw) -> pd.DataFrame`. For each outer fold *f* in 0–4:
    - train = every bag with `fold ∉ {f, (f+1)%5}` plus all `train_only`; val = fold `(f+1)%5`; test = fold *f*;
    - per seed, `train_one`; average the seeds' test probs; β from the **val** probs (seed-averaged);
    - also score that fold's **training** bags (for the seen-vs-unseen gap).

    It writes `out_dir/oof.parquet` (columns `group, fold, grade, p8, p9, p10, pred, beta8, beta10, split ∈ {test, train_seen}, holder_mix`), `out_dir/folds/f{f}_s{seed}.pt` and `out_dir/history.json`. It returns the oof frame. `holder_mix` is `"slab"`, `"raw"` or `"mixed"`, from the bag's token holders.
  - `refit_final(bags, unlabelled, cache, cfg, backbone_factory, epochs: int, seed: int, out_dir: Path) -> Path`. It trains on every sv01 fold plus `train_only` for exactly `epochs` (the median of the CV `best_epoch`s), with no early stopping. It writes `out_dir/final.pt` and `out_dir/config.json` (cfg, variant, epochs, backbone name, seeds, created_at, β = mean of the fold βs).
  - CLI: `cardlab train-grader-net --variant A --seeds 0,1,2 [--tiny] [--max-epochs 40]`. It writes `models_dir/grader-net-<variant>-<UTC date>/`. The backbone is `hf_backbone(<ssl dir if --ssl-model given, else settings.embed_model>, trainable=True)`, or `TinyBackbone` with `--tiny`.

- [ ] **Step 1: Write the failing tests** (tiny bags, `TinyBackbone`, a cache filled with synthetic token images, `max_epochs=2`)

```python
def test_tune_bias_respects_guard():
    probs, y = skewed_probs_fixture()     # argmax predicts 9 for everything
    beta = tune_bias(probs, y, guard=0.40)
    pred = np.array([8, 9, 10])[np.argmax(probs + beta, 1)]
    assert balanced(y, pred) >= 0.40

def test_tune_bias_prefers_exact_when_guard_met():
    probs, y = fixture_where_shifting_10_helps()
    assert exact(y, pred_with(tune_bias(probs, y, guard=0.0))) > exact(y, pred_with(np.zeros(3)))

def test_outer_fold_never_used_for_selection(tmp_path, monkeypatch):
    seen = spy_on_train_one(monkeypatch)   # records group ids passed as train / val
    run_cv(bags_5_folds(), [], cache(tmp_path), VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", max_epochs=1)
    for f, call in enumerate(seen):
        assert not ({g for g in call.train + call.val} & groups_in_fold(f))
        assert set(call.val) == groups_in_fold((f + 1) % 5)

def test_train_only_always_in_train(tmp_path, monkeypatch):
    seen = spy_on_train_one(monkeypatch)
    run_cv(bags_with_train_only(), [], cache(tmp_path), VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", max_epochs=1)
    assert all(train_only_groups() <= set(call.train) for call in seen)

def test_collate_eval_takes_everything_train_samples(tmp_path):
    b = big_bag(tokens=100)
    assert collate([b], cache(tmp_path), VARIANTS["A"], None)["token_bag"].shape[0] == 100
    assert collate([b], cache(tmp_path), VARIANTS["A"], np.random.default_rng(0))["token_bag"].shape[0] == 64

def test_run_cv_writes_oof_with_seen_rows(tmp_path):
    oof = run_cv(bags_5_folds(), [], cache(tmp_path), VARIANTS["A"], TinyBackbone, (0, 1), tmp_path / "cv", max_epochs=1)
    assert set(oof["split"]) == {"test", "train_seen"} and oof[oof.split == "test"]["group"].is_unique
    assert (tmp_path / "cv" / "oof.parquet").exists()

def test_refit_writes_bundle(tmp_path):
    out = refit_final(bags_5_folds(), [], cache(tmp_path), VARIANTS["A"], TinyBackbone, 1, 0, tmp_path / "m")
    cfg = json.loads((out / "config.json").read_text())
    assert (out / "final.pt").exists() and cfg["epochs"] == 1 and len(cfg["beta"]) == 3
```

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `cardlab/gn_train.py` and the CLI.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_gn_train.py -v && pytest -q`.
- [ ] **Step 5:** Commit: `feat(gradernet): fold training with inner validation, seeds, decision bias and refit`.

### Task 5: Evaluation, holder splits, other-set raw CV, ablations, adoption

**Files:**
- Create: `cardlab/gn_eval.py`
- Modify: `cardlab/cli.py` (command `grader-net-report`)
- Test: `tests/cardlab/test_gn_eval.py`

**Interfaces:**
- Consumes: `oof.parquet` (Task 4); `grader.exact_metrics`; `dataset.always9_baseline`; `dataset.split_by_card`; `run_cv`, `train_one`, `predict` (Task 4).
- Produces:
  - `wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]`
  - `log_loss3(y: np.ndarray, probs: np.ndarray) -> float` (probs clipped to [1e-7, 1]).
  - `score(oof: pd.DataFrame) -> dict`. On `split == "test"` rows only, it reports:
    - `n`, `exact`, `balanced`, `within_one`, `ten_vs_not`, `log_loss`, `confusion`;
    - `always9_exact` on the same rows;
    - `seen_exact` (on `train_seen`) and `gap = seen_exact − exact`;
    - `by_holder: {"slab": {...}, "raw": {..., "exact_ci": (lo, hi)}, "mixed": {...}}`.
  - Holder scoring for raw cards: `oof` rows carry `holder_mix`. For the raw metric, the test bags are **re-predicted with only their non-slab tokens**, using `predict` on bags filtered by `raw_view(bag) -> Bag | None` (`None` when no non-slab tokens). This happens in `run_cv`'s scoring pass: add an `oof_raw.parquet` from Task 4's fold models. **This is a Task 4 amendment, owned here**: extend `run_cv` to write `oof_raw.parquet`, with one test below.
  - `other_set_raw_cv(bags: list[Bag], unlabelled, cache, cfg, backbone_factory, seed: int, out_dir: Path, **train_kw) -> dict`. Split `train_only` cards with `split_by_card(<their card ids>, 5, 0)`. For each other-set fold *g*: train on every sv01 bag plus the other folds; validate on sv01 fold 0 for early stopping; score fold *g*'s `raw_view` bags. Returns `{"n", "exact", "exact_ci", "balanced", "always9_exact"}`. Reporting only.
  - `compare_shipped(oof: pd.DataFrame, shipped_oof: pd.DataFrame) -> dict`. It joins on `group` and returns `{"n_common", "net_exact", "shipped_exact", "always9_exact"}` on the shared groups. `shipped_oof` holds the held-out predictions of the current `measure+dinov3` grader (columns `group, pred`). Obtain them by re-running `grader.train_grader` on the same manifest. If the bundle doesn't expose per-group held-out predictions, add `heldout: pd.DataFrame` to `GraderBundle` and fill it inside `train_grader`'s existing fold loop, behind a new test file. Existing outputs stay unchanged.
  - `adopt(s: dict, shipped: dict, guard: float = 0.3745) -> tuple[bool, list[str]]`. True only if `exact > always9_exact`, `balanced ≥ guard` and `net_exact > shipped_exact`. Otherwise it returns the failed rule names.
  - `ablation_table(runs: dict[str, dict]) -> pd.DataFrame`. Rows A–F; columns `exact, balanced, log_loss, slab_exact, raw_exact, raw_ci, gap`, plus the question each run answers (spec §4.5 table).
  - CLI `cardlab grader-net-report --runs DIR [DIR …]` writes `dataset/grader_net_report.json` + `.html` (ablation table, adoption verdict and confusion tables). It prints `ADOPT` or the failed rules.

- [ ] **Step 1: Write the failing tests**

```python
def test_wilson_known_value():
    lo, hi = wilson(20, 40); assert abs(lo - 0.352) < 0.005 and abs(hi - 0.648) < 0.005

def test_score_uses_only_test_rows_and_same_rows_baseline():
    s = score(oof_fixture())   # test rows grades [9,9,8,10], preds [9,9,9,10]; train_seen rows all right
    assert s["n"] == 4 and s["exact"] == 0.75 and s["always9_exact"] == 0.5 and s["gap"] == 0.25

def test_train_only_never_scored():
    assert score(oof_with_train_only_rows())["n"] == n_sv01_test_rows

def test_raw_score_excludes_slab_only_bags(tmp_path):
    assert raw_view(slab_only_bag()) is None
    raw = raw_view(mixed_bag()); assert raw and all(t.holder != "slab" for t in raw.tokens)

def test_run_cv_writes_oof_raw(tmp_path):
    run_cv(bags_5_folds_mixed_holders(), [], cache(tmp_path), VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", max_epochs=1)
    raw = pd.read_parquet(tmp_path / "cv" / "oof_raw.parquet")
    assert set(raw["group"]) == groups_with_non_slab_tokens()

def test_adopt_rules():
    ok, why = adopt({"exact": 0.56, "always9_exact": 0.54, "balanced": 0.38}, {"net_exact": 0.56, "shipped_exact": 0.45})
    assert ok and why == []
    ok, why = adopt({"exact": 0.55, "always9_exact": 0.54, "balanced": 0.36}, {"net_exact": 0.55, "shipped_exact": 0.45})
    assert not ok and why == ["balanced_guard"]

def test_compare_shipped_on_common_groups():
    r = compare_shipped(oof_fixture(), pd.DataFrame({"group": [1, 2, 99], "pred": [9, 8, 9]}))
    assert r["n_common"] == 2

def test_ablation_table_rows():
    t = ablation_table({k: fake_scores() for k in "ABCDEF"})
    assert list(t.index) == list("ABCDEF") and "question" in t.columns
```

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement `cardlab/gn_eval.py`, the `run_cv` extension, the `GraderBundle.heldout` addition if needed, and the CLI.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_gn_eval.py -v && pytest -q`.
- [ ] **Step 5:** Commit: `feat(gradernet): evaluation, raw-card scoring, ablations and adoption`.

### Task 6: Attention pictures for slides

**Files:**
- Create: `cardlab/gn_viz.py`
- Modify: `cardlab/cli.py` (`grader-net-report --pictures N`)
- Test: `tests/cardlab/test_gn_viz.py`

**Interfaces:**
- Produces: `attention_sheet(bag: Bag, attention: np.ndarray, cache: TokenCache, grade: float, probs: np.ndarray, top_k: int = 6) -> np.ndarray` (BGR image). It lays out the top-`k` tokens by attention, each as a photo crop | reference crop pair, with region name, side, holder and attention weight, plus a header line: true grade, P(8/9/10). `grader-net-report --pictures 12` writes `dataset/grader_net_pictures/<group>.png` for 4 correct and 4 wrong predictions per grade from variant A's test predictions (or fewer if unavailable).

- [ ] **Step 1: Write the failing test**

```python
def test_attention_sheet_orders_by_weight(tmp_path):
    img = attention_sheet(bag3(), np.array([0.1, 0.7, 0.2]), cache(tmp_path), 9.0, np.array([.1, .6, .3]), top_k=2)
    assert img.ndim == 3 and first_panel_region(img) == bag3().tokens[1].tile_name   # read back via a returned layout
```

Have `attention_sheet` also set `attention_sheet.last_layout: list[str]` (token names in panel order) so the test can read the order without OCR. Assert `attention_sheet.last_layout[0] == bag3().tokens[1].tile_name`.

- [ ] **Step 2:** Run the test and confirm it fails. **Step 3:** Implement it. **Step 4:** Run `pytest tests/cardlab/test_gn_viz.py -v && pytest -q`. **Step 5:** Commit.

### Task 7: Live runs (after the data rebuild, main plan Task 11 Step 6)

Record everything in `docs/superpowers/plans/2026-11-30-cardlab-grader-net-results.md`.

- [ ] **Step 1:** Check that `manifest.parquet` has the `train_only` column and that sv01 folds match `splits_frozen.json`. Record `dataset.always9_baseline(manifest)`. If the corner network or the SSL encoder was adopted, say which.
- [ ] **Step 2:** Run `cardlab gn-cache`. Record its counts.
- [ ] **Step 3 (smoke):** Run `cardlab train-grader-net --variant A --seeds 0 --max-epochs 2`. Confirm it finishes on the real data and record the wall time per fold.
- [ ] **Step 4:** Run `cardlab train-grader-net --variant A --seeds 0,1,2`, then variants B–F with `--seeds 0`. Then run variant A's `other_set_raw_cv` (exposed as `train-grader-net --variant A --other-set-raw`).
- [ ] **Step 5:** Run `cardlab grader-net-report --runs <all six dirs> --pictures 12`. Record:
  - the ablation table;
  - variant A's full `score` (confusion, slab vs raw with intervals, gap);
  - `compare_shipped`;
  - the adoption verdict.
- [ ] **Step 6: Adoption.**
  - If `ADOPT`: record the final bundle path. **Don't** wire it into `score` or the service; that's a separate follow-up.
  - If not: record the failed rules and **stop and report to the owner** with the ablation table, which shows what helped and what didn't.
- [ ] **Step 7:** At the top of the results file, add a "For the presentation" section: the ablation table, three attention pictures (paths), and one sentence per row answering its question with the numbers. Commit.

---

## Self-review notes

- **Spec coverage:**

  | Spec | Task |
  |---|---|
  | §3.1 tokens | 1, 2 |
  | §3.2 reference pairing and alignment | 2, 3 |
  | §3.3 encoder stages and warm-up | 3, 4 |
  | §3.4 gated attention and quality scalars | 3 |
  | §3.5 CORN and class weights | 3 |
  | §3.6 ring, holder augmentation, adversary, no holder input | 2, 3, 4 |
  | §4.1 folds and inner validation | 4 |
  | §4.2 seeds and refit | 4 |
  | §4.3 β | 4 |
  | §4.4 metrics and raw CV | 5 |
  | §4.5 ablations | 3 (`VARIANTS`), 5, 7 |
  | §4.6 adoption | 5, 7 |
  | Slides | 6, 7 |

- `GraderNetConfig` fields, `VARIANTS` keys, `TokenRef.quality` (3) + `ref_aligned` (= 4 quality inputs), and the `oof` column names are used consistently in Tasks 3–6.
