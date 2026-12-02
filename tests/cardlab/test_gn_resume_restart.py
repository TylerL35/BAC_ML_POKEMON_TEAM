"""Restart a resumed GraderNet run twice, and never return a worse model than the source.

Two nits from the resume review matter for a long run that may be restarted more than
once: a second resume used to reuse the first resume's ``…-resume`` directory (and
overwrite its ``final.pt`` / checkpoints), and a resumed run started a fresh
``best_loss``/``best_epoch``, so a 4-epoch source could be lost to a worse epoch.

The contract pinned here:

- a resumed run always gets a directory that did not exist before and is never the
  source run dir -- resume 1 writes ``…-resume``, resume 2 ``…-resume2`` -- and the
  earlier run's files stay byte-identical;
- the returned weights are the best of the source checkpoint and every resumed epoch,
  measured on the same inner-fold validation loss the epoch loop uses: a new-style
  ``.epoch.pt`` seeds it from its ``best_state``/``best_loss``/``best_epoch``, a legacy
  bare ``state_dict`` is evaluated once on the validation bags first;
- the record says whether the returned weights are the source's (``best_from_source``),
  so "no resumed epoch improved" is distinguishable afterwards;
- with no ``--resume-from`` nothing changes (``RECORDED``).

Offline only: ``TinyBackbone``, a token cache of synthetic 32 px squares under
``tmp_path``, a handful of bags, CPU.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

import cardlab.gn_train as gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import train_one

TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)

#: ``train_one(bags[:11], bags[11:], [], ..., seed=0, max_epochs=2, device="cpu")`` as
#: recorded from the trainer BEFORE the checkpoint/resume keywords existed; the default
#: path must stay byte-for-byte this.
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
) -> Bag:
    tokens = [
        token(f"p{group}_{i}", region, holder=holder)
        for i, (region, holder) in enumerate(zip(("corner_tl", "surface_art"), holders))
    ]
    return Bag(
        group=group,
        card_id=f"sv01-{group:03d}",
        card_set_id="sv01",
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


def val_loss_of(state_dict: dict, val: list[Bag], cache: TokenCache) -> float:
    """The inner-fold log loss of ``state_dict``: the number the epoch loop compares."""
    probs, _, groups = gn_train.predict_scored(
        state_dict, val, cache, VARIANTS["A"], TinyBackbone, "cpu"
    )
    grade_of = {bag.group: float(bag.grade) for bag in val if bag.grade is not None}
    y = np.asarray([grade_of[group] for group in groups], dtype=np.float64)
    return gn_train._log_loss(probs, y)


def checkpoint_payload(
    result, *, best_state: dict | None = None, best_loss: float | None = None,
    best_epoch: int | None = None, epoch: int = 3,
) -> dict:
    """A new-style ``.epoch.pt`` payload around ``result``'s weights."""
    return {
        "state_dict": result.state_dict,
        "best_state": result.state_dict if best_state is None else best_state,
        "optimizer": {},
        "epoch": int(epoch),
        "best_epoch": int(result.best_epoch if best_epoch is None else best_epoch),
        "best_loss": float(best_loss if best_loss is not None else float("inf")),
        "history": list(result.history),
    }


# ---------------------------------------------------------------- nit 1: two resumes


def test_two_chained_resumes_write_two_distinct_run_dirs(tmp_path, monkeypatch):
    """Resume 2 gets a directory that did not exist before; resume 1's files do not move."""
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

    def run(*args: str) -> str:
        result = CliRunner().invoke(cli.app, ["train-grader-net", "--tiny", "--shard",
                                             "--folds", "0", "--seeds", "0", *args])
        assert result.exit_code == 0, result.output
        return result.output

    def run_dirs() -> set[str]:
        return {path.name for path in settings.models_dir.iterdir() if path.is_dir()}

    def file_digests(directory) -> dict[str, str]:
        return {
            str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*"))
            if path.is_file()
        }

    # The wave's run dir (a bare ``_save_state`` state dict) is the source of resume 1.
    run("--max-epochs", "2", "--checkpoint-every-epoch")
    assert len(run_dirs()) == 1
    source = settings.models_dir / next(iter(run_dirs()))

    before_second = run_dirs()
    run("--max-epochs", "4", "--resume-from", str(source), "--resume-epoch", "2",
        "--checkpoint-every-epoch")
    resumed_once = (run_dirs() - before_second).pop()
    assert resumed_once.endswith("-resume"), resumed_once
    first = settings.models_dir / resumed_once
    assert (first / "folds" / "f0_s0.pt").exists()

    first_digests = file_digests(first)
    source_digests = file_digests(source)
    before_third = run_dirs()
    run("--max-epochs", "6", "--resume-from", str(first), "--resume-epoch", "4",
        "--checkpoint-every-epoch")
    created = run_dirs() - before_third
    assert len(created) == 1, sorted(created)
    resumed_twice = created.pop()
    second = settings.models_dir / resumed_twice

    assert second != first                                    # never the first resume's dir
    assert resumed_twice.endswith("-resume2"), resumed_twice   # an honest, unused suffix
    assert (second / "folds" / "f0_s0.pt").exists()
    # Resume 1 and the source are untouched, byte for byte.
    assert file_digests(first) == first_digests
    assert file_digests(source) == source_digests
    history = json.loads((second / "shard.json").read_text())["folds"]["f0_s0"]
    assert [entry["epoch"] for entry in history["history"]] == [4, 5]
    assert history["start_epoch"] == 4


# ---------------------------------------------------------------- nit 2: never worse


def test_legacy_bare_state_dict_resume_keeps_the_source_as_a_candidate(tmp_path, monkeypatch):
    """A bare ``_save_state`` file still gives the run something to compare epochs against."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = split_bags(bags)
    source = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=4, device="cpu"
    )
    source_loss = val_loss_of(source.state_dict, val, cache)

    bare = tmp_path / "bare.pt"
    torch.save(source.state_dict, bare)
    # The trainer's own per-epoch weights, so "or a resumed epoch's weights" is checkable.
    epochs: dict[int, str] = {}
    real_write = gn_train._write_epoch_checkpoint

    def capture(path, net, *args, **kwargs):
        epochs[int(args[2])] = weights_digest(gn_train._cpu_state(net))
        return real_write(path, net, *args, **kwargs)

    monkeypatch.setattr(gn_train, "_write_epoch_checkpoint", capture)
    # A large lr makes epochs 4 and 5 strictly worse than the 4-epoch source.
    resumed = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=6, device="cpu",
        checkpoint=tmp_path / "resumed.epoch.pt", resume_from=bare, resume_epoch=4, lr=0.01,
    )
    assert epochs.keys() == {4, 5}
    allowed = {weights_digest(source.state_dict), *epochs.values()}
    assert weights_digest(resumed.state_dict) in allowed
    # Never something worse than the model it resumed from: the source stays a candidate.
    assert val_loss_of(resumed.state_dict, val, cache) <= source_loss + 1e-9


def test_worse_resumed_epochs_cannot_lose_the_source(tmp_path):
    """Resumed epochs worse than the source return the source's weights, and say so."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = split_bags(bags)
    source = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=4, device="cpu"
    )
    source_loss = val_loss_of(source.state_dict, val, cache)

    bare = tmp_path / "bare.pt"
    torch.save(source.state_dict, bare)
    worsened = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=6, device="cpu",
        resume_from=bare, resume_epoch=4, lr=0.01,
    )
    assert all(entry["val_loss"] > source_loss for entry in worsened.history)
    assert_tensors_equal(worsened.state_dict, source.state_dict)
    assert worsened.best_from_source is True
    assert worsened.best_epoch == 3          # absolute: the source's 4th epoch

    # A new-style checkpoint whose recorded best no epoch can beat keeps its best_state.
    seeded = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=6, device="cpu",
        resume_from=checkpoint_payload(source, best_loss=0.0, best_epoch=3),
    )
    assert_tensors_equal(seeded.state_dict, source.state_dict)
    assert seeded.best_from_source is True
    assert seeded.best_epoch == 3


def test_a_better_resumed_epoch_still_wins(tmp_path):
    """The opposite case: an epoch beats the source's best, so its weights are returned."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = split_bags(bags)
    checkpoint = tmp_path / "folds" / "f0_s0.epoch.pt"
    source = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=4, device="cpu",
        checkpoint=checkpoint,
    )
    saved = torch.load(checkpoint, map_location="cpu")
    source_loss = val_loss_of(source.state_dict, val, cache)

    resumed = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=6, device="cpu",
        resume_from=checkpoint,
    )
    assert resumed.best_from_source is False
    assert resumed.best_epoch in {entry["epoch"] for entry in resumed.history}
    assert resumed.best_epoch >= 4
    best = min(resumed.history, key=lambda entry: entry["val_loss"])
    assert resumed.best_epoch == best["epoch"]
    assert best["val_loss"] < float(saved["best_loss"])
    assert val_loss_of(resumed.state_dict, val, cache) < source_loss + 1e-9
    assert weights_digest(resumed.state_dict) != weights_digest(source.state_dict)


# ---------------------------------------------------------------- defaults


def test_the_default_path_is_unchanged(tmp_path):
    """No ``--resume-from``: same history, best epoch and weights, and no source claim."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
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
    assert result.best_from_source is False
    assert result.resumed_from is None and result.start_epoch == 0
