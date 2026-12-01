# cardlab neural fixes: trainable DINOv3 backbone, fine-tuned corner network, DINO self-distillation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the real DINOv3 backbone trainable and saveable, fine-tune it inside the corner network (with a frozen run kept as an ablation), restore DINO self-distillation so that `ssl-train` actually adapts the backbone and `ssl-gate` can load the result, and fix slab centering (guarded edge fallback, per-holder reporting and thresholds).

**Architecture:** `HfBackbone` (`cardlab/cornernet.py`) gains `trainable` and `save_pretrained`. `train_corner` uses two parameter groups (backbone at `lr × backbone_lr_mult`, everything else at `lr`), and keeps the backbone frozen for `warmup_epochs` first. `ssl_train` goes back to `DinoSSL.ssl_loss`, the "BYOL" path is removed, and it logs a collapse check. One offline end-to-end test uses a tiny, randomly initialised Hugging Face ConvNeXt, so the real code path is tested without downloads.

**Tech Stack:** torch, transformers (`ConvNextConfig`, `ConvNextModel` for tests), pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-cardlab-neural-steps-1-2-design.md` (§4.2, §5.3). Prior plan: `docs/superpowers/plans/2026-11-29-cardlab-neural-steps-1-2.md`.

## Why (review findings, 2026-11-30)

1. `HfBackbone.__init__` sets `requires_grad_(False)` on every weight, and `train()` forces eval mode. So `ssl-train` only trains the projection head, and the saved "adapted" backbone equals DINOv3.
2. `HfBackbone` has no `save_pretrained`, so `ssl_train` writes only `teacher.pt`. `ssl-gate` → `DinoV3Encoder(model_path)` → `AutoModel.from_pretrained` then fails with no `config.json`.
3. `byol_loss` has no predictor head, so student and EMA teacher can collapse to a constant output. Its "decreasing loss" proves nothing. DINO was dropped because its loss rose in a 30-step smoke test, which is normal for DINO.
4. Owner decision: **fine-tune** the backbone in the corner network. Keep a frozen run as an ablation for the presentation.

## Global Constraints

- Same as the prior plan's Global Constraints. In particular: offline tests only, no editing existing test files, never touch `.env` or `STEERING.md`.
- `hf_backbone`'s default stays **frozen** (`trainable=False`), so the existing callers and tests keep their behaviour. Training code passes `trainable=True` explicitly.
- `NetCornerFinder` inference loads a fine-tuned checkpoint correctly: `CornerNet.state_dict()` already includes the backbone weights. Do not change the bundle layout except the new `config.json` keys below.

## Review Focus

1. **A fine-tuned corner checkpoint loaded by `NetCornerFinder` silently uses the original DINOv3 weights.** That happens if `load_state_dict` is called before the backbone is built, or with `strict=False`. Pinned in Task 2 (`test_finder_loads_finetuned_backbone_weights`).
2. **`model.eval()` / `train()` mode.** A trainable `HfBackbone` must follow `net.train()` / `net.eval()` (drop-path and LayerNorm behaviour), while a frozen one stays in eval. Pinned in Task 1 (`test_train_mode_follows_trainable`).
3. **The DINO teacher collapses** (every output the same) but the run still writes a model the gate could adopt. Pinned in Task 3 (`test_ssl_metrics_report_teacher_std`); the gate prints the final `teacher_std`.
4. **The adapted backbone is saved, but the pooled vector `ssl-gate` embeds comes from layers the run never trained.** It must at least differ from the frozen model's vector on the same crop. Pinned in Task 3 (`test_ssl_end_to_end_tiny_hf`).
5. **The warmup frozen-epoch path leaves the backbone frozen for the whole run.** Pinned in Task 2 (`test_warmup_then_unfreeze`).
6. **A card back registered as a front gets a confident edge-fallback centering number.** Pinned in Task 4 (`test_edge_rejected_when_photo_is_really_a_back`).

## Shared test fixture

Create `tests/cardlab/tiny_hf.py` (not a test file; a helper imported by the new tests):

```python
def tiny_convnext():
    from transformers import ConvNextConfig, ConvNextModel
    torch.manual_seed(0)
    return ConvNextModel(ConvNextConfig(num_channels=3, hidden_sizes=[8, 16, 32, 64],
                                        depths=[1, 1, 1, 1], image_size=64))
```

---

### Task 1: `HfBackbone(trainable=…)` and `save_pretrained`

**Files:**
- Modify: `cardlab/cornernet.py` (`HfBackbone`, `hf_backbone`)
- Create: `tests/cardlab/tiny_hf.py`, `tests/cardlab/test_hfbackbone_fix.py`

**Interfaces:**
- Produces:
  - `HfBackbone(model, trainable: bool = False)`. When `trainable` is True, the weights keep `requires_grad=True` and `train(mode)` passes `mode` through to the wrapped model. When False, today's behaviour is unchanged.
  - `HfBackbone.save_pretrained(path: Path) -> None`: delegates to `self.model.save_pretrained(path)`.
  - `hf_backbone(model_name: str, trainable: bool = False) -> HfBackbone`

- [ ] **Step 1: Write the failing tests**

```python
def test_trainable_flag_controls_grads():
    assert all(p.requires_grad for p in HfBackbone(tiny_convnext(), trainable=True).parameters())
    assert not any(p.requires_grad for p in HfBackbone(tiny_convnext()).parameters())

def test_train_mode_follows_trainable():
    b = HfBackbone(tiny_convnext(), trainable=True); b.train(); assert b.model.training
    f = HfBackbone(tiny_convnext()); f.train(); assert not f.model.training

def test_save_pretrained_roundtrip(tmp_path):
    from transformers import AutoModel
    b = HfBackbone(tiny_convnext(), trainable=True); b.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(loaded(pixel_values=x).pooler_output, b.model.eval()(pixel_values=x).pooler_output, atol=1e-6)

def test_stage_outputs_strides():
    feats = HfBackbone(tiny_convnext())(torch.zeros(1, 3, 128, 128))
    assert [f.shape[-1] for f in feats] == [32, 16, 8, 4]
```

- [ ] **Step 2:** Run `pytest tests/cardlab/test_hfbackbone_fix.py -v`. Expected: FAIL (`unexpected keyword 'trainable'`).
- [ ] **Step 3:** Implement it.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_hfbackbone_fix.py -v && pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: `fix(cardlab): HfBackbone can be trained and saved`.

### Task 2: Fine-tune the backbone in the corner network, with a frozen ablation

**Files:**
- Modify: `cardlab/cornertrain.py` (`train_corner`), `cardlab/cli.py` (`corner-train`), `cardlab/cornerfind.py` (`_build_backbone`, only if needed for loading)
- Test: `tests/cardlab/test_cornertrain_finetune_fix.py`

**Interfaces:**
- Consumes: `HfBackbone(trainable=…)` (Task 1).
- Produces:
  - `train_corner(..., backbone_lr_mult: float = 0.1, freeze_backbone: bool = False, warmup_epochs: int = 1)`.
    - Optimizer param groups: `{"params": backbone params, "lr": lr * backbone_lr_mult}` and `{"params": every other param, "lr": lr}`.
    - For `epoch < warmup_epochs`, the backbone params have `requires_grad=False`; they are switched back on after that.
    - `freeze_backbone=True` keeps them off for the whole run (the ablation).
    - `config.json` gains `backbone_trainable: bool`, `backbone_lr_mult: float` and `warmup_epochs: int`.
  - `corner-train` builds the backbone with `hf_backbone(settings.embed_model, trainable=not freeze_backbone)` and adds `--backbone-lr-mult 0.1`, `--warmup-epochs 1`, `--freeze-backbone`. The output directory name gets the suffix `-frozen` when frozen.

- [ ] **Step 1: Write the failing tests** (backbone factory `lambda: HfBackbone(tiny_convnext(), trainable=True)`, the 8 tiny shards from the prior plan's Task 4 fixtures, `input_px=64`)

```python
def test_backbone_changes_when_finetuned(tmp_path, tiny_shards):
    before = snapshot(tiny_convnext())
    out = train_corner(tiny_shards, empty_pseudo(), tmp_path / "m", input_px=64, epochs=2, batch_size=4,
                       backbone_factory=trainable_tiny, warmup_epochs=0)
    assert backbone_delta(out, before) > 0

def test_freeze_backbone_keeps_weights(tmp_path, tiny_shards):
    before = snapshot(tiny_convnext())
    out = train_corner(..., freeze_backbone=True)
    assert backbone_delta(out, before) == 0
    assert json.loads((out / "config.json").read_text())["backbone_trainable"] is False

def test_warmup_then_unfreeze(tmp_path, tiny_shards):
    out1 = train_corner(..., epochs=1, warmup_epochs=1); assert backbone_delta(out1, before) == 0
    out2 = train_corner(..., epochs=2, warmup_epochs=1); assert backbone_delta(out2, before) > 0

def test_param_group_lrs(tmp_path, tiny_shards, monkeypatch):
    seen = capture_optimizer(monkeypatch)   # wraps torch.optim.AdamW to record param_groups
    train_corner(..., lr=1e-3, backbone_lr_mult=0.1, epochs=1, warmup_epochs=0)
    assert sorted(g["lr"] for g in seen.param_groups) == [1e-4, 1e-3]

def test_finder_loads_finetuned_backbone_weights(tmp_path, tiny_shards, monkeypatch):
    out = train_corner(..., warmup_epochs=0, epochs=2)
    monkeypatch.setattr(cornerfind, "_build_backbone", lambda name: HfBackbone(tiny_convnext()))
    finder = NetCornerFinder(out)
    assert backbone_state_equal(finder.net.backbone, torch.load(out / "model.pt"), prefix="backbone.")
```

`snapshot`, `backbone_delta` (sum of absolute weight differences between `model.pt`'s `backbone.*` tensors and the snapshot) and `capture_optimizer` are helpers in the test file.

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement it. When the warmup switches the backbone back on, the optimizer already holds those params, so they need no re-registration.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_cornertrain_finetune_fix.py -v && pytest -q`.
- [ ] **Step 5:** Commit: `feat(cardlab): fine-tune the corner network backbone (frozen run kept as ablation)`.
- [ ] **Step 6 (live, when Task 6 of the prior plan runs):** train both `cardlab corner-train --epochs 30` and `cardlab corner-train --epochs 30 --freeze-backbone`. Benchmark both with `corner-bench`. Record median / p90 mm by holder, side by side, in the results file under "Ablation: frozen vs fine-tuned backbone". Apply the adoption rule to the better of the two.

### Task 3: DINO self-distillation, collapse check, end-to-end with a real Hugging Face model

**Files:**
- Modify: `cardlab/ssl.py` (`ssl_train`, delete `byol_loss`), `cardlab/cli.py` (`ssl-train` uses `trainable=True`; `ssl-gate` prints `teacher_std` from `ssl_metrics.json`)
- Test: `tests/cardlab/test_ssl_dino_fix.py`

**Interfaces:**
- Consumes: `HfBackbone(trainable=True)`, `HfBackbone.save_pretrained` (Task 1); `DinoSSL.ssl_loss` (exists); `embed.DinoV3Encoder`.
- Produces:
  - `ssl_train(...)` optimizes `model.ssl_loss(...)`. It always calls `model.teacher.backbone.save_pretrained(out_dir)` and raises `TypeError` if the backbone has none (no silent `teacher.pt`-only output). `teacher.pt` is kept as well.
  - `ssl_config.json`: `"objective": "dino"`. The `objective_reason` key is removed.
  - Each `ssl_metrics.json` entry is `{"step", "loss", "teacher_std", "teacher_entropy"}`. `teacher_std` is the mean over output dims of the std across the batch of the teacher's softmax targets; `teacher_entropy` is the mean entropy of those targets.
  - `ssl-gate` prints `ADOPT` only if, in addition to the existing rule, the last logged `teacher_std > 1e-4`. Otherwise it prints `COLLAPSED`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ssl_end_to_end_tiny_hf(tmp_path):
    crops = tiny_crop_table(tmp_path, n=16)           # 16 random 96-px PNG crops on disk
    out = ssl_train(crops, tmp_path / "ssl", steps=8, batch_size=4,
                    backbone_factory=lambda: HfBackbone(tiny_convnext(), trainable=True),
                    settings=settings(tmp_path))
    assert (out / "config.json").exists()
    enc_new, enc_old = DinoV3Encoder(str(out)), FrozenTinyEncoder()   # same tiny init, untrained
    crop = read_one_crop(crops)
    assert not np.allclose(enc_new.embed([crop]), enc_old.embed([crop]), atol=1e-6)

def test_ssl_metrics_report_teacher_std(tmp_path):
    out = ssl_train(... steps=8 ...)
    m = json.loads((out / "ssl_metrics.json").read_text())
    assert {"loss", "teacher_std", "teacher_entropy"} <= set(m[-1]) and np.isfinite(m[-1]["loss"])
    assert json.loads((out / "ssl_config.json").read_text())["objective"] == "dino"

def test_ssl_train_refuses_unsaveable_backbone(tmp_path):
    with pytest.raises(TypeError, match="save_pretrained"):
        ssl_train(..., backbone_factory=TinyBackbone, ...)

def test_gate_flags_collapse(tmp_path, capsys):
    write_bundle_with_metrics(tmp_path, teacher_std=0.0)
    run_gate_with_fake_encoders(tmp_path, adapted_better=True)
    assert "COLLAPSED" in capsys.readouterr().out
```

`FrozenTinyEncoder` wraps a second `tiny_convnext()` (same seed, so the same init) with `DinoV3Encoder`'s pooling. Because `tiny_convnext()` seeds itself, the "before" weights are reproducible.

**Owner ruling (2026-11-30): delete `test_dino_loss_drops_on_tiny_run` from `tests/cardlab/test_ssl_neural.py`.** This is the one approved exception to "do not edit existing test files". Its premise was wrong: DINO's loss can rise in the first steps. `test_ssl_end_to_end_tiny_hf` replaces it. Touch nothing else in that file. Name the deletion in the commit message.

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement it, and delete `test_dino_loss_drops_on_tiny_run` (owner ruling above).
- [ ] **Step 4:** Run `pytest tests/cardlab/test_ssl_dino_fix.py -v && pytest -q`. Expected: all pass, with the deleted test gone.
- [ ] **Step 5:** Commit: `fix(cardlab): ssl-train uses DINO on a trainable, saveable backbone`.
- [ ] **Step 6:** Under Task 13 in `2026-11-29-cardlab-neural-steps-1-2-results.md`, replace the BYOL note with: what was wrong (findings 1–3 above), what changed, and that the live SSL run is still pending.

---

### Task 4: Slab centering — guard the edge fallback, report by holder, recalibrate per holder

Owner decisions (2026-11-30): fix centering for slabs. **Guard** the edge fallback, don't disable it. Recalibrate the alignment threshold **per holder, after** the corner network is adopted. Evidence: `plans/2026-11-18-cardlab-centering-results.md`. The edge fallback measured 181 of 202 PSA 10 outliers, with no plausibility check (a ratio of −0.355, a negative border, and once a back labelled as a front). The right-card alignment median is 0.5335 against the 0.50 cutoff, and `suggest_align_min` has a hard floor of 0.5.

**Files:**
- Modify: `cardlab/centering.py` (`measure_centering`, step 8), `cardlab/config.py`, `cardlab/centering_check.py` (calibration + report), `cardlab/cli.py` (`centering-check` options)
- Create: `cardlab/centering_holders.py`
- Test: `tests/cardlab/test_centering_slab_fix.py`

**Interfaces:**
- `measure_centering` step 8: the edge result is returned **only if** it passes the same checks the align path uses:
  - every border > 0.1 mm;
  - every `|border − frame| ≤ settings.centering_max_shift_mm`;
  - `lr` and `tb` within [0, 1];
  - **and** the back reference does not align to the photo with `confidence ≥ settings.centering_align_min` (one extra `align_to_reference` against `refs.back_canon`, run only on this fallback path).

  Otherwise it returns `reason="implausible_edge"` (a new reason) with no measurement.
- `centering_by_holder(rows: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame`, in `centering_holders.py`. Input columns: `holder`, `ctr_side`, `ctr_lr`, `ctr_tb`, `ctr_method`, `ctr_reason`, `photo_id`, plus the grade from `labels` when given. One row per holder with columns `eligible_fronts, coverage_front, eligible_backs, coverage_back, n_align, n_edge, psa10_n, psa10_worse_than_60`. `psa10_worse_than_60` uses the **same definition** as the existing `centering-check` target (import it, don't re-implement it).
- `centering-check` writes the holder table into its HTML report and as `dataset/centering_by_holder.json`.
- Config: `centering_align_min_by_holder: dict[str, float] = {}`. Empty means `centering_align_min` for every holder (today's behaviour). `measure_centering` uses `settings.centering_align_min_by_holder.get(reg.holder, settings.centering_align_min)`.
- `centering-check --calibrate --by-holder` samples right-card and wrong-card pairs **per holder** (n = 300 each where available; fewer is recorded). It prints per-holder p50/p90/p99. It suggests `ceil(100 · wrong_p99) / 100 + 0.03`, clamped to [0.40, 0.50] (never stricter than today). Calibration output only prints; it never edits config.

- [ ] **Step 1: Write the failing tests**

```python
def test_edge_negative_border_rejected(monkeypatch, front_photo_failing_align):
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([-0.4, 2.4, 2.3, 2.3], None, 0.9))
    r = measure_centering(*front_photo_failing_align)
    assert r.method is None and r.reason == "implausible_edge"

def test_edge_ratio_out_of_range_rejected(monkeypatch, front_photo_failing_align):
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([9.0, 0.05, 2.3, 2.3], None, 0.9))
    assert measure_centering(*front_photo_failing_align).reason == "implausible_edge"

def test_edge_rejected_when_photo_is_really_a_back(back_photo_labelled_front):
    r = measure_centering(*back_photo_labelled_front)
    assert r.method != "edge" and r.reason == "implausible_edge"

def test_plausible_edge_still_measures(monkeypatch, front_photo_failing_align):
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([2.6, 2.1, 2.4, 2.3], None, 0.9))
    r = measure_centering(*front_photo_failing_align)
    assert r.method == "edge" and 0 < r.lr < 1

def test_holder_threshold_used(front_photo_conf_045_slab):
    s = settings(centering_align_min_by_holder={"slab": 0.44})
    assert measure_centering(*front_photo_conf_045_slab, settings=s).method == "align"
    assert measure_centering(*front_photo_conf_045_slab, settings=settings()).reason == "low_alignment"

def test_centering_by_holder_table():
    t = centering_by_holder(rows_fixture(), labels_fixture())
    slab = t.set_index("holder").loc["slab"]
    assert slab.eligible_fronts == 4 and slab.coverage_front == 0.5 and slab.psa10_n == 2

def test_suggest_threshold_by_holder():
    assert suggest_align_min_by_holder({"slab": 0.355, "sleeve": 0.49}) == {"slab": 0.39, "sleeve": 0.50}
```

Build the photo fixtures with `centering_fakes.py` (`tests/cardlab/centering_fakes.py`). For "failing align", use a fixture whose alignment confidence is below 0.5. For the back fixture, use the back reference image registered with `is_back=False`.

- [ ] **Step 2:** Run the tests and confirm they fail.
- [ ] **Step 3:** Implement it.
- [ ] **Step 4:** Run `pytest tests/cardlab/test_centering_slab_fix.py -v && pytest -q`.
- [ ] **Step 5:** Commit: `fix(centering): guard the edge fallback; per-holder report and thresholds`.
- [ ] **Step 6 (live, now):** Run `cardlab recenter && cardlab centering-check` with the guard and **no** threshold change. Record the old vs new targets table, the holder table, and how many rows became `implausible_edge`.
- [ ] **Step 7 (live, after the main plan's Task 6 adopts a corner mode):**
  1. Re-run `process` with the corner net, then `recenter`.
  2. Run `centering-check --calibrate --by-holder`.
  3. Record the suggested per-holder thresholds. **Ask the owner before setting them.**
  4. Then run `recenter && centering-check` again.

  Record slab front coverage and slab `psa10_worse_than_60` at each stage: baseline → guard → corner net → per-holder thresholds.
