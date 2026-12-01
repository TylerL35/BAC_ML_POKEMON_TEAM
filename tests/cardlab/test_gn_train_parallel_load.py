"""Parallel batch assembly: ``load_workers`` must not move a single random number.

The trainer's token assembly (``gn_train.collate``) is what leaves the GPU idle: every
batch re-reads its tokens' npz files through ``TokenCache`` and JPEG-decodes them on the
main thread. ``load_workers = k`` decodes those images on ``torch.utils.data.DataLoader``
workers (each worker reads its own npz) and hands them back to the parent, which still
does every random decision -- which tokens, which chunks, the holder augmentation -- in
exactly the sequential order. So the seed stream cannot fork:

- ``test_load_workers_two_matches_zero_for_the_same_seed`` runs the whole 5-fold CV with
  ``load_workers=0`` and ``load_workers=2`` and pins oof rows, probs, ``oof_raw.parquet``,
  β and the entire loss sequence in ``history.json`` to be identical;
- ``test_load_workers_two_is_deterministic`` pins two ``load_workers=2`` runs to be
  identical to each other;
- ``test_load_workers_really_assembles_off_the_main_thread`` proves the image reads happen
  in k separate non-main processes, and that the training loop builds its DataLoader with
  that worker count;
- ``test_default_load_workers_reproduces_recorded_behaviour`` pins ``load_workers=0`` (and
  the default) to the exact numbers the sequential trainer produced **before** this
  keyword existed, so the new option cannot quietly change today's run.

Offline only: ``TinyBackbone``, synthetic 32 px squares under ``tmp_path``, one epoch on
CPU. ``DataLoader``'s default start method on macOS is ``spawn``, which re-imports torch
and pytest per worker (~11 s each, measured); the pod is Linux, where ``fork`` is the
default, so the tests start the real worker processes with ``fork`` to stay fast. Nothing
else about the workers -- pickling, npz reads, decode -- is stubbed.
"""
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from cardlab import gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import prefetch_step, run_cv, train_one

TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)

#: the columns that must match exactly (probs are compared with allclose).
STRUCTURAL = ["group", "fold", "grade", "pred", "beta8", "beta10", "split", "holder_mix"]

#: ``train_one(bags[:11], bags[11:], ..., seed=0, max_epochs=2)`` recorded from the
#: sequential trainer BEFORE ``load_workers`` existed (see the last test).
RECORDED = {
    "best_epoch": 1,
    "val_groups": [12, 13, 14, 15],
    "val_probs": [
        0.5084378719329834,
        0.21337072551250458,
        0.27819138765335083,
        0.5084472894668579,
        0.2133510708808899,
        0.2782016694545746,
        0.5084472894668579,
        0.21335622668266296,
        0.27819645404815674,
        0.5084279775619507,
        0.21336108446121216,
        0.27821096777915955,
    ],
    "train_loss": [0.8783025443553925, 0.8624198138713837],
    "val_loss": [1.306395032554394, 1.1950018364413468],
}


# ---------------------------------------------------------------- fixtures


@pytest.fixture
def fast_workers(monkeypatch):
    """Start the real DataLoader workers with ``fork`` (the pod's default) instead of macOS's
    ``spawn``, which re-imports torch and pytest in every worker and costs ~11 s each."""
    real = DataLoader

    def loader(*args, **kwargs):
        kwargs.setdefault("multiprocessing_context", "fork")
        return real(*args, **kwargs)

    monkeypatch.setattr(gn_train, "DataLoader", loader)
    with warnings.catch_warnings():
        # fork in a threaded test process is the point here (the pod does exactly that),
        # so the interpreter's advisory is noise rather than a finding.
        warnings.filterwarnings(
            "ignore", message="This process .* is multi-threaded.*", category=DeprecationWarning
        )
        yield loader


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
        train_only=False,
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


def assert_run_equal(left, right) -> None:
    """Two run dirs: same oof rows, probs, β, skipped bags and loss sequences."""
    assert_oof_equal(
        pd.read_parquet(left / "oof.parquet"), pd.read_parquet(right / "oof.parquet")
    )
    assert_oof_equal(
        pd.read_parquet(left / "oof_raw.parquet"),
        pd.read_parquet(right / "oof_raw.parquet"),
    )
    assert _norm(json.loads((left / "history.json").read_text())) == _norm(
        json.loads((right / "history.json").read_text())
    )


def cv_kwargs() -> dict:
    return {"max_epochs": 1, "device": "cpu"}


# ---------------------------------------------------------------- the tests


def test_load_workers_two_matches_zero_for_the_same_seed(tmp_path, fast_workers):
    """``load_workers`` only moves where the images are read: same seed, same run."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    plain_dir, worker_dir = tmp_path / "plain", tmp_path / "workers"

    run_cv(
        bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), plain_dir,
        load_workers=0, **cv_kwargs(),
    )
    run_cv(
        bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), worker_dir,
        load_workers=2, **cv_kwargs(),
    )

    assert_run_equal(worker_dir, plain_dir)
    history = json.loads((worker_dir / "history.json").read_text())
    assert len(history["folds"]) == 5 and set(history["betas"]) == {f"f{fold}" for fold in range(5)}


def test_load_workers_two_is_deterministic(tmp_path, fast_workers):
    """Two ``load_workers=2`` runs with the same seed are the same run."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        run_cv(
            bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), out,
            folds=(0, 1), load_workers=2, **cv_kwargs(),
        )
    assert_run_equal(first, second)


def test_load_workers_really_assembles_off_the_main_thread(tmp_path, fast_workers, monkeypatch):
    """The reads happen in k worker processes, and training asks for exactly that many."""
    bags = bags_5_folds()[:4]
    cache = filled_cache(tmp_path, bags)
    keys = [(tok.photo_id, tok.tile_name) for bag in bags for tok in bag.tokens]

    images_by_key, pids = prefetch_step(keys, cache, 2)
    assert len(pids) == 2, f"expected 2 worker processes, saw {pids}"
    assert os.getpid() not in pids
    assert set(keys) <= set(images_by_key)
    for bag in bags:
        for tok in bag.tokens:
            loaded = images_by_key[(tok.photo_id, tok.tile_name)]
            expected = cache.get(tok.photo_id, tok.tile_name)
            assert loaded is not None and expected is not None
            np.testing.assert_array_equal(loaded.photo[0], expected.photo[0])
            np.testing.assert_array_equal(loaded.ref[0], expected.ref[0])

    # the training loop asks the DataLoader for that worker count, not just somewhere else
    inner = gn_train.DataLoader
    seen: list[int] = []

    def spy(*args, **kwargs):
        seen.append(kwargs.get("num_workers"))
        return inner(*args, **kwargs)

    monkeypatch.setattr(gn_train, "DataLoader", spy)
    train, val = bags[:3], bags[3:]
    train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=1, device="cpu", load_workers=2,
    )
    assert seen and set(seen) == {2}, f"DataLoader built with num_workers={seen}"


def test_default_load_workers_reproduces_recorded_behaviour(tmp_path):
    """``load_workers=0`` (and the untouched default) is the sequential trainer, to the bit."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = bags[:11], bags[11:]
    runs = {
        "default": dict(),
        "zero": dict(load_workers=0),
    }
    for name, extra in runs.items():
        result = train_one(
            train, val, [], cache, VARIANTS["A"], TinyBackbone,
            seed=0, max_epochs=2, device="cpu", **extra,
        )
        assert result.best_epoch == RECORDED["best_epoch"], name
        assert result.val_groups == RECORDED["val_groups"], name
        np.testing.assert_array_equal(
            result.val_probs,
            np.asarray(RECORDED["val_probs"], dtype=np.float32).reshape(result.val_probs.shape),
            err_msg=name,
        )
        assert [row["train_loss"] for row in result.history] == RECORDED["train_loss"], name
        assert [row["val_loss"] for row in result.history] == RECORDED["val_loss"], name
        assert all(row["backbone_trainable"] == result.history[0]["backbone_trainable"]
                   for row in result.history), name


def test_cli_passes_load_workers_to_the_training_calls(tmp_path, monkeypatch):
    """``train-grader-net --load-workers k`` reaches ``run_cv`` (CV) and ``refit_final``."""
    from typer.testing import CliRunner

    from cardlab import cli, gn_data, gn_train, regions
    from cardlab.config import Settings

    settings = Settings(_env_file=None, data_root=tmp_path)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"photo_id": ["a"]}).to_parquet(settings.dataset_dir / "manifest.parquet")
    (settings.cardlab_dir / "gn_cache").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gn_data, "build_bags", lambda manifest, refs: ([], {}))
    monkeypatch.setattr(gn_data, "unlabelled_raw_bags", lambda manifest, refs, set_id: [])
    monkeypatch.setattr(regions, "build_sharpness_refs", lambda frame, name: None)

    seen: dict[str, dict] = {}

    def fake_run_cv(*args, **kwargs):
        seen["run_cv"] = kwargs
        cv_dir = Path(args[6])
        cv_dir.mkdir(parents=True, exist_ok=True)
        (cv_dir / "history.json").write_text(json.dumps({"folds": {"f0_s0": {"best_epoch": 1}}}))
        return pd.DataFrame({"split": ["test"]})

    def fake_refit(*args, **kwargs):
        seen["refit_final"] = kwargs
        return Path(args[7])

    monkeypatch.setattr(gn_train, "run_cv", fake_run_cv)
    monkeypatch.setattr(gn_train, "refit_final", fake_refit)
    result = CliRunner().invoke(
        cli.app,
        ["train-grader-net", "--tiny", "--seeds", "0", "--max-epochs", "1", "--load-workers", "2"],
    )
    assert result.exit_code == 0, result.output
    assert seen["run_cv"]["load_workers"] == 2
    assert seen["refit_final"]["load_workers"] == 2


    # and the default stays today's: no flag means 0 workers everywhere
    seen.clear()
    result = CliRunner().invoke(
        cli.app, ["train-grader-net", "--tiny", "--seeds", "0", "--max-epochs", "1"]
    )
    assert result.exit_code == 0, result.output
    assert seen["run_cv"]["load_workers"] == 0
    assert seen["refit_final"]["load_workers"] == 0
