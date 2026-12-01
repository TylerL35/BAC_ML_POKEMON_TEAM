"""Resume a GraderNet run from a checkpoint, and checkpoint after every epoch.

A stopped fold used to lose everything: a run always started at epoch 0 (warm-up epoch,
λ ramping from 0) and nothing was written per epoch. These tests pin the new contract:

- **nothing changes without the new keywords** -- same history, same best epoch, same
  weights as the trainer recorded before they existed (see ``RECORDED``);
- ``checkpoint`` writes one overwritten file per epoch, with the current weights, the
  best-so-far weights, the AdamW state, the epoch/best epoch/best loss and the history;
- resuming loads the weights, continues the absolute epoch counter, skips the warm-up,
  holds λ at its maximum (the ramp is treated as finished), resets AdamW (recorded as
  ``"resumed": true`` / ``optimizer_state: "reset at epoch N"``) and keeps patience 5;
- ``--resume-from`` takes a run dir (resolving ``folds/f{fold}_s{seed}.pt``, preferring
  a ``.epoch.pt``) or a checkpoint file, and writes its own run dir.

Offline only: ``TinyBackbone`` (or ``tiny_convnext`` inside ``HfBackbone``), a token
cache of synthetic 32 px squares under ``tmp_path``, a handful of bags, CPU.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from cardlab.cornernet import HfBackbone, TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import train_one
from tests.cardlab.tiny_hf import tiny_convnext

TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)

#: ``train_one(bags[:11], bags[11:], [], ..., seed=0, max_epochs=2, device="cpu")`` as
#: recorded from the trainer BEFORE the checkpoint/resume keywords existed. ``weights``
#: is the sha256 of the best state dict's names and tensor bytes.
RECORDED = {
    "best_epoch": 1,
    "epochs": [0, 1],
    "train_loss": [0.8783025443553925, 0.8624198138713837],
    "val_loss": [1.306395032554394, 1.1950018364413468],
    "weights": "51e5944290ecafde619245a3b270135caa4aeea560330dcf55586ef156955992",
}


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


def split_bags(bags: list[Bag]) -> tuple[list[Bag], list[Bag]]:
    return bags[:11], bags[11:]


def weights_digest(state_dict: dict) -> str:
    digest = hashlib.sha256()
    for key, value in state_dict.items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def assert_tensors_equal(left: dict, right: dict) -> None:
    assert set(left) == set(right)
    for key in left:
        assert torch.equal(
            left[key].detach().cpu(), right[key].detach().cpu()
        ), f"tensor {key} differs"


# ---------------------------------------------------------------- defaults


def test_defaults_are_unchanged_and_write_nothing(tmp_path):
    """The new keywords unset reproduce the recorded history, best epoch and weights."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    empty = tmp_path / "nothing_here"
    result = train_one(
        bags[:11], bags[11:], [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=2, device="cpu", checkpoint=None, resume_from=None,
    )

    assert result.best_epoch == RECORDED["best_epoch"]
    assert [entry["epoch"] for entry in result.history] == RECORDED["epochs"]
    assert [entry["train_loss"] for entry in result.history] == RECORDED["train_loss"]
    assert [entry["val_loss"] for entry in result.history] == RECORDED["val_loss"]
    assert weights_digest(result.state_dict) == RECORDED["weights"]
    assert all("resumed" not in entry for entry in result.history)
    assert not empty.exists() and list(tmp_path.glob("*.pt")) == []


# ---------------------------------------------------------------- epoch counter


def test_resume_continues_the_absolute_epoch_counter(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = split_bags(bags)
    checkpoint = tmp_path / "run" / "folds" / "f0_s0.epoch.pt"
    train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=2, device="cpu", checkpoint=checkpoint,
    )

    resumed = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=4, device="cpu", resume_from=checkpoint,
    )
    assert [entry["epoch"] for entry in resumed.history] == [2, 3]
    assert resumed.best_epoch in {2, 3}
    assert all(entry.get("resumed") is True for entry in resumed.history)

    # A bare state dict (no metadata) falls back to ``resume_epoch``: 2 epochs completed.
    bare = tmp_path / "bare.pt"
    torch.save(
        train_one(
            train, val, [], cache, VARIANTS["A"], TinyBackbone,
            seed=0, max_epochs=2, device="cpu",
        ).state_dict,
        bare,
    )
    plain = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=4, device="cpu", resume_from=bare, resume_epoch=2,
    )
    assert [entry["epoch"] for entry in plain.history] == [2, 3]
    assert plain.best_epoch in {2, 3}


# ---------------------------------------------------------------- weights loaded


def test_resume_loads_the_saved_weights_before_the_first_step(tmp_path):
    cache = filled_cache(tmp_path, bags_5_folds())
    train, val = split_bags(bags_5_folds())
    checkpoint = tmp_path / "folds" / "f0_s0.epoch.pt"
    first = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=2, device="cpu", checkpoint=checkpoint,
    )
    saved = torch.load(checkpoint, map_location="cpu")

    # max_epochs == the checkpoint's next epoch: zero steps, so the returned weights
    # can only be the loaded ones.
    resumed = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=2, device="cpu", resume_from=checkpoint,
    )
    assert resumed.history == []
    assert_tensors_equal(resumed.state_dict, saved["state_dict"])
    assert_tensors_equal(resumed.state_dict, first.state_dict)


# ---------------------------------------------------------------- warm-up


def test_resume_skips_the_warmup_even_below_the_warmup_boundary(tmp_path):
    cache = filled_cache(tmp_path, bags_5_folds())
    train, val = split_bags(bags_5_folds())
    factory = lambda: HfBackbone(tiny_convnext(), trainable=True)  # noqa: E731
    checkpoint = tmp_path / "folds" / "f0_s0.epoch.pt"
    train_one(
        train, val, [], cache, VARIANTS["A"], factory,
        seed=0, max_epochs=1, warmup_epochs=2, device="cpu", checkpoint=checkpoint,
    )
    saved = torch.load(checkpoint, map_location="cpu")
    assert saved["epoch"] == 0  # resume starts at epoch 1, below warmup_epochs=2

    resumed = train_one(
        train, val, [], cache, VARIANTS["A"], factory,
        seed=0, max_epochs=3, warmup_epochs=2, device="cpu", resume_from=checkpoint,
    )
    assert [entry["epoch"] for entry in resumed.history] == [1, 2]
    assert all(entry["backbone_trainable"] > 0 for entry in resumed.history)


# ---------------------------------------------------------------- lambda


def test_resume_holds_lambda_at_its_maximum(tmp_path):
    cache = filled_cache(tmp_path, bags_5_folds())
    train, val = split_bags(bags_5_folds())
    cfg = VARIANTS["A"]
    assert cfg.use_adversary  # the ramp is the subject
    checkpoint = tmp_path / "folds" / "f0_s0.epoch.pt"
    train_one(
        train, val, [], cache, cfg, TinyBackbone,
        seed=0, max_epochs=2, device="cpu", checkpoint=checkpoint,
    )

    fresh = train_one(
        train, val, [], cache, cfg, TinyBackbone, seed=0, max_epochs=4, device="cpu"
    )
    assert fresh.history[0]["adv_lambda"] == 0.0
    assert fresh.history[0]["adv_lambda"] < cfg.adv_lambda_max

    resumed = train_one(
        train, val, [], cache, cfg, TinyBackbone,
        seed=0, max_epochs=4, device="cpu", resume_from=checkpoint,
    )
    assert [entry["epoch"] for entry in resumed.history] == [2, 3]
    assert all(entry["adv_lambda"] == cfg.adv_lambda_max for entry in resumed.history)


# ---------------------------------------------------------------- per-epoch file


def test_checkpoint_is_written_every_epoch_and_can_be_resumed(tmp_path):
    cache = filled_cache(tmp_path, bags_5_folds())
    train, val = split_bags(bags_5_folds())
    checkpoint = tmp_path / "out" / "folds" / "f0_s0.epoch.pt"
    result = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=3, device="cpu", checkpoint=checkpoint,
    )

    assert checkpoint.exists()
    saved = torch.load(checkpoint, map_location="cpu")
    assert set(saved) == {
        "state_dict", "best_state", "optimizer", "epoch", "best_epoch", "best_loss", "history",
    }
    assert saved["epoch"] == 2                        # the last epoch that finished
    assert saved["history"] == result.history
    assert saved["optimizer"]["state"]                # a real AdamW state dict
    assert_tensors_equal(saved["best_state"], result.state_dict)
    if result.best_epoch == saved["epoch"]:           # the last epoch was the best
        assert_tensors_equal(saved["state_dict"], result.state_dict)

    resumed = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=4, device="cpu", resume_from=checkpoint,
    )
    assert [entry["epoch"] for entry in resumed.history] == [3]


# ---------------------------------------------------------------- CLI


def test_cli_resumes_from_a_shard_run_dir_and_writes_its_own(tmp_path, monkeypatch):
    """``--resume-from <run dir>`` resolves the fold's checkpoint, continues its epochs."""
    from typer.testing import CliRunner

    from cardlab import cli, gn_data, regions
    from cardlab.config import Settings

    settings = Settings(_env_file=None, data_root=tmp_path)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"photo_id": ["a"]}).to_parquet(settings.dataset_dir / "manifest.parquet")
    bags = bags_5_folds()
    cache = TokenCache(settings.cardlab_dir / "gn_cache")
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    monkeypatch.setattr(gn_data, "build_bags", lambda manifest, refs: (bags, {}))
    monkeypatch.setattr(gn_data, "unlabelled_raw_bags", lambda manifest, refs, set_id: [])
    monkeypatch.setattr(regions, "build_sharpness_refs", lambda frame, name: None)

    runner = CliRunner()
    first = runner.invoke(
        cli.app,
        ["train-grader-net", "--tiny", "--shard", "--folds", "0", "--seeds", "0",
         "--max-epochs", "2", "--checkpoint-every-epoch"],
    )
    assert first.exit_code == 0, first.output
    source = sorted(path for path in settings.models_dir.iterdir() if path.is_dir())[0]
    assert (source / "folds" / "f0_s0.pt").exists()
    assert (source / "folds" / "f0_s0.epoch.pt").exists()

    second = runner.invoke(
        cli.app,
        ["train-grader-net", "--tiny", "--shard", "--folds", "0", "--seeds", "0",
         "--max-epochs", "4", "--resume-from", str(source), "--resume-epoch", "2"],
    )
    assert second.exit_code == 0, second.output
    runs = sorted(path for path in settings.models_dir.iterdir() if path.is_dir())
    assert len(runs) == 2 and source in runs
    resumed = [path for path in runs if path != source][0]
    assert (resumed / "folds" / "f0_s0.pt").exists()

    history = json.loads((resumed / "shard.json").read_text())["folds"]["f0_s0"]
    assert [entry["epoch"] for entry in history["history"]] == [2, 3]
    assert all(entry.get("resumed") is True for entry in history["history"])
    assert history["start_epoch"] == 2 and history["resumed_from"].endswith("f0_s0.epoch.pt")
    assert history["optimizer_state"] == "reset at epoch 2"
    # the source run dir is untouched: its own epochs stay [0, 1]
    untouched = json.loads((source / "shard.json").read_text())["folds"]["f0_s0"]
    assert [entry["epoch"] for entry in untouched["history"]] == [0, 1]
