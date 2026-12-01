"""Acceptance: shard by fold and seed, merge, and it equals an unsharded ``run_cv``.

Runbook §8.2 binding test. Offline only: ``TinyBackbone``, a cache of synthetic 32 px
squares, one epoch on CPU. ``test_shard_then_merge_equals_unsharded_run_cv`` runs the full
CV once, then again as fold shards, seed shards and a fold×seed grid, merges each, and
asserts the merged oof rows, probs, β, ``oof_raw.parquet`` and ``history.json`` all match
the unsharded run. ``test_amp_is_disabled_off_cuda`` pins the ``--amp`` contract without a
GPU: on CPU, ``amp=True`` reproduces ``amp=False`` bit-for-bit, and the ``amp_plan`` tests
pin that CUDA picks bf16 (A40/Ampere) with no scaler, fp16 with a scaler otherwise, and
that autocast is never entered off CUDA.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import amp_plan, merge_shards, run_cv, train_one

TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)

#: the columns that must match exactly (probs are compared with allclose).
STRUCTURAL = ["group", "fold", "grade", "pred", "beta8", "beta10", "split", "holder_mix"]


# ---------------------------------------------------------------- fixtures


def token(photo_id: str, tile_name: str, holder: str = "slab", side: str = "front") -> TokenRef:
    return TokenRef(
        photo_id=photo_id,
        sha256=f"sha_{photo_id}",
        local_path=f"/offline/photos/{photo_id}.png",
        tile_name=tile_name,
        side=side,
        holder=holder,
        quality=(0.9, 0.0, 14.0),
    )


def images(seed: int, chunks: int = 1) -> TokenImages:
    gen = np.random.default_rng(seed)
    photo = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8) for _ in range(chunks)]
    ref = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8) for _ in range(chunks)]
    return TokenImages(photo=photo, ref=ref, ref_available=True, ref_aligned=False)


def make_bag(
    group: int,
    grade: float | None,
    fold: int | None,
    holders: tuple[str, ...] = ("slab", "raw"),
    train_only: bool = False,
    card_set_id: str = "sv01",
) -> Bag:
    tokens = [
        token(f"p{group}_{i}", region, holder=holder)
        for i, (region, holder) in enumerate(zip(("corner_tl", "surface_art"), holders))
    ]
    return Bag(
        group=group,
        card_id=f"{card_set_id}-{group:03d}",
        card_set_id=card_set_id,
        grade=grade,
        fold=fold,
        train_only=train_only,
        tokens=tokens,
        measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )


def bags_5_folds() -> list[Bag]:
    """Three sv01 bags per fold (one 8, one 9, one 10), holder mixes slab/raw/mixed."""
    bags: list[Bag] = []
    group = 1
    for fold in range(5):
        holders = (
            ("slab", "slab") if fold == 0 else ("raw", "raw") if fold == 1 else ("slab", "raw")
        )
        for grade in GRADES:
            bags.append(make_bag(group, grade, fold, holders=holders))
            group += 1
    return bags


def filled_cache(tmp_path, bags: list[Bag]) -> TokenCache:
    cache = TokenCache(tmp_path / "cache")
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    return cache


def cv_kwargs() -> dict:
    return {"max_epochs": 1, "device": "cpu"}


# ---------------------------------------------------------------- comparison


def assert_oof_equal(a: pd.DataFrame, b: pd.DataFrame) -> None:
    a = a.sort_values(["fold", "split", "group"]).reset_index(drop=True)
    b = b.sort_values(["fold", "split", "group"]).reset_index(drop=True)
    assert list(a.columns) == list(b.columns)
    pd.testing.assert_frame_equal(a[STRUCTURAL], b[STRUCTURAL])
    for column in ("p8", "p9", "p10"):
        assert np.allclose(
            a[column].to_numpy(dtype=np.float64), b[column].to_numpy(dtype=np.float64),
            atol=1e-6, rtol=1e-6,
        )


def _norm(value):
    """NaN-tolerant deep normalisation, so a JSON history with NaN still compares equal."""
    if isinstance(value, float):
        return "NaN" if math.isnan(value) else value
    if isinstance(value, dict):
        return {key: _norm(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_norm(item) for item in value]
    return value


def assert_merged_matches(merged_dir: Path, full_dir: Path) -> None:
    assert_oof_equal(
        pd.read_parquet(merged_dir / "oof.parquet"), pd.read_parquet(full_dir / "oof.parquet")
    )
    assert_oof_equal(
        pd.read_parquet(merged_dir / "oof_raw.parquet"),
        pd.read_parquet(full_dir / "oof_raw.parquet"),
    )
    merged_history = json.loads((merged_dir / "history.json").read_text())
    full_history = json.loads((full_dir / "history.json").read_text())
    assert _norm(merged_history) == _norm(full_history)


# ---------------------------------------------------------------- the binding test


def test_shard_then_merge_equals_unsharded_run_cv(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    seeds = (0, 1)

    full_dir = tmp_path / "full"
    run_cv(bags, [], cache, VARIANTS["A"], TinyBackbone, seeds, full_dir, **cv_kwargs())

    # (a) fold shards: one shard per fold, all seeds.
    fold_shards = []
    for fold in range(5):
        shard_dir = tmp_path / f"shard_fold_{fold}"
        run_cv(
            bags, [], cache, VARIANTS["A"], TinyBackbone, seeds, shard_dir,
            folds=(fold,), shard=True, **cv_kwargs(),
        )
        fold_shards.append(shard_dir)
    merge_shards(fold_shards, tmp_path / "merged_fold", bags)
    assert_merged_matches(tmp_path / "merged_fold", full_dir)

    # (b) seed shards: one shard per seed, all folds.
    seed_shards = []
    for seed in seeds:
        shard_dir = tmp_path / f"shard_seed_{seed}"
        run_cv(
            bags, [], cache, VARIANTS["A"], TinyBackbone, (seed,), shard_dir,
            shard=True, **cv_kwargs(),
        )
        seed_shards.append(shard_dir)
    merge_shards(seed_shards, tmp_path / "merged_seed", bags)
    assert_merged_matches(tmp_path / "merged_seed", full_dir)

    # (c) fold×seed grid: two fold groups × two seed groups = four shards.
    grid_shards = []
    for fold_group, seed_group in (((0, 1, 2), (0,)), ((3, 4), (0,)), ((0, 1, 2), (1,)), ((3, 4), (1,))):
        shard_dir = tmp_path / f"shard_f{fold_group[0]}_s{seed_group[0]}"
        run_cv(
            bags, [], cache, VARIANTS["A"], TinyBackbone, seed_group, shard_dir,
            folds=fold_group, shard=True, **cv_kwargs(),
        )
        grid_shards.append(shard_dir)
    merge_shards(grid_shards, tmp_path / "merged_grid", bags)
    assert_merged_matches(tmp_path / "merged_grid", full_dir)


# ---------------------------------------------------------------- amp (no GPU)


def test_amp_plan_is_off_without_amp_or_without_cuda():
    # amp=False never enters autocast, whatever the device.
    assert amp_plan("cuda", False) == (False, None, False)
    # a non-CUDA device stays off even when amp=True: the CPU path is unchanged.
    assert amp_plan("cpu", True) == (False, None, False)
    assert amp_plan("mps", True) == (False, None, False)


def test_amp_plan_prefers_bf16_without_a_scaler_on_ampere(monkeypatch):
    # The pod is an NVIDIA A40 (Ampere, bf16-capable): bf16, no GradScaler.
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert amp_plan("cuda", True) == (True, torch.bfloat16, False)


def test_amp_plan_falls_back_to_fp16_with_a_scaler_pre_ampere(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert amp_plan("cuda", True) == (True, torch.float16, True)


def test_amp_is_disabled_off_cuda(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = bags[:11], bags[11:]
    plain = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=2, device="cpu"
    )
    amped = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=2,
        device="cpu", amp=True,
    )
    assert amped.val_groups == plain.val_groups
    assert amped.best_epoch == plain.best_epoch
    # autocast is disabled off CUDA, so the CPU path is bit-identical.
    assert np.array_equal(amped.val_probs, plain.val_probs)


# ---------------------------------------------------------------- the CLI flags


def test_train_grader_net_shard_flags_without_a_manifest_exit_cleanly(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cardlab import cli
    from cardlab.config import Settings

    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, data_root=tmp_path))
    result = CliRunner().invoke(
        cli.app,
        ["train-grader-net", "--tiny", "--max-epochs", "1", "--shard",
         "--folds", "0", "--seeds", "1", "--amp"],
    )
    assert result.exit_code == 1 and "run `cardlab dataset` first" in result.output


def test_grader_net_merge_without_a_manifest_exits_cleanly(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cardlab import cli
    from cardlab.config import Settings

    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, data_root=tmp_path))
    result = CliRunner().invoke(
        cli.app, ["grader-net-merge", "--shards", "some/shard", "--out", "some/out"]
    )
    assert result.exit_code == 1 and "run `cardlab dataset` first" in result.output


def test_merge_rejects_a_shard_that_is_not_a_partial_dir(tmp_path):
    bags = bags_5_folds()
    not_a_shard = tmp_path / "not_a_shard"
    not_a_shard.mkdir()
    with pytest.raises(ValueError) as raised:
        merge_shards([not_a_shard], tmp_path / "out", bags)
    assert "no shard.json" in str(raised.value)


def test_merge_rejects_folds_averaged_over_different_seed_sets(tmp_path):
    """A shard that dies mid-run (fold 1 loses seed 1) must not merge silently."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    shards = []
    for fold in range(5):
        shard_dir = tmp_path / f"shard_fold_{fold}"
        run_cv(
            bags, [], cache, VARIANTS["A"], TinyBackbone, (0,) if fold == 1 else (0, 1),
            shard_dir, folds=(fold,), shard=True, **cv_kwargs(),
        )
        shards.append(shard_dir)
    with pytest.raises(ValueError) as raised:
        merge_shards(shards, tmp_path / "out", bags)
    message = str(raised.value)
    assert "fold 1" in message
    assert "[0]" in message and "[0, 1]" in message


def test_merge_requires_all_five_folds(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    shard_dir = tmp_path / "shard"
    run_cv(
        bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), shard_dir,
        folds=(0, 1), shard=True, **cv_kwargs(),
    )
    with pytest.raises(ValueError) as raised:
        merge_shards([shard_dir], tmp_path / "out", bags)
    assert "do not cover folds" in str(raised.value)
