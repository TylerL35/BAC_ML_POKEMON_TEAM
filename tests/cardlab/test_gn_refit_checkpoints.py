"""``train-grader-net --refit-only --checkpoint-every-epoch``: keep *every* epoch's weights.

The shipped model is a long ``--refit-only`` retrain and we must be able to ship any epoch
it reached, not just the last one: the CV's median best epoch is usually somewhere in the
middle. So a 40-epoch refit must leave 40 small, weights-only files behind --
``final.e00.pt`` .. ``final.e39.pt`` -- next to the resume checkpoint ``final.epoch.pt``.

Offline only: ``TinyBackbone`` on CPU, synthetic 32 px token squares under ``tmp_path``,
the bags and unlabelled pool patched in, at most three epochs. No network, no GPU, no real
data root.
"""
import numpy as np
import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from cardlab import cli, gn_data, gn_train, regions
from cardlab.config import Settings
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_tiles import TokenCache, TokenImages

TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)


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


def images(seed: int) -> TokenImages:
    gen = np.random.default_rng(seed)
    photo = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)]
    ref = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)]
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


def filled_cache(root, bags: list[Bag]) -> TokenCache:
    cache = TokenCache(root)
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    return cache


class CliEnv:
    """The CLI's world, under ``tmp_path``: settings, manifest, cache and the tiny bags."""

    def __init__(self, settings: Settings, bags: list[Bag]) -> None:
        self.settings = settings
        self.bags = bags

    def invoke(self, *args: str):
        return CliRunner().invoke(cli.app, ["train-grader-net", *args])

    def runs(self) -> list:
        if not self.settings.models_dir.exists():
            return []
        return sorted(path for path in self.settings.models_dir.iterdir() if path.is_dir())

    def only_run(self):
        runs = self.runs()
        assert len(runs) == 1, [path.name for path in runs]
        return runs[0]

    def run_named(self, epochs: int, seed: int = 0):
        matches = [
            path
            for path in self.runs()
            if path.name.endswith(f"-refit-only-e{epochs}-s{seed}")
        ]
        assert len(matches) == 1, [path.name for path in self.runs()]
        return matches[0]


@pytest.fixture
def env(tmp_path, monkeypatch) -> CliEnv:
    settings = Settings(_env_file=None, data_root=tmp_path)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(gn_train, "select_device", lambda: "cpu")
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"photo_id": ["a"]}).to_parquet(settings.dataset_dir / "manifest.parquet")
    bags = bags_5_folds()
    filled_cache(settings.cardlab_dir / "gn_cache", bags)
    monkeypatch.setattr(gn_data, "build_bags", lambda manifest, refs: (bags, {}))
    monkeypatch.setattr(gn_data, "unlabelled_raw_bags", lambda manifest, refs, set_id: [])
    monkeypatch.setattr(regions, "build_sharpness_refs", lambda frame, name: None)
    return CliEnv(settings, bags)


def weights(path) -> dict:
    """A bare state dict, as ``torch.load`` sees it (fails loudly if it is a checkpoint)."""
    return torch.load(path, map_location="cpu", weights_only=True)


def kept(run_dir) -> list[str]:
    """The per-epoch kept copies (``final.e07.pt``), never the resume ``final.epoch.pt``."""
    return sorted(
        path.name
        for path in run_dir.glob("final.e*.pt")
        if path.name.removeprefix("final.e").removesuffix(".pt").isdigit()
    )


# ---------------------------------------------------------------- every epoch is kept


def test_checkpoint_every_epoch_keeps_final_epoch_and_one_file_per_epoch(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "2", "--checkpoint-every-epoch")
    assert result.exit_code == 0, result.output

    out = env.only_run()
    assert (out / "final.epoch.pt").exists()
    assert kept(out) == ["final.e00.pt", "final.e01.pt"]


def test_a_kept_copy_is_a_bare_state_dict_of_that_epochs_weights(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "2", "--checkpoint-every-epoch")
    assert result.exit_code == 0, result.output
    two = env.run_named(2)

    # A kept copy is a bare state dict: no optimizer, no history, no best_state wrapper.
    payload = weights(two / "final.e00.pt")
    assert "state_dict" not in payload and "optimizer" not in payload
    assert all(torch.is_tensor(value) for value in payload.values())

    e00 = weights(two / "final.e00.pt")
    e01 = weights(two / "final.e01.pt")
    # Same architecture, different epochs: the weights moved.
    assert list(e00) == list(e01)
    assert any(not torch.equal(e00[key], e01[key]) for key in e00)
    # The last epoch's copy is what the bundle ships (a refit keeps the last epoch).
    final = weights(two / "final.pt")
    assert all(torch.equal(e01[key], final[key]) for key in final)

    # e00 is epoch 0's weights and nothing else: a 1-epoch run of the same seed writes
    # the same weights into its own final.e00.pt (and its final.pt, since epoch 0 is last).
    result = env.invoke("--tiny", "--refit-only", "--epochs", "1", "--checkpoint-every-epoch")
    assert result.exit_code == 0, result.output
    one = env.run_named(1)
    assert kept(one) == ["final.e00.pt"]
    one_e00 = weights(one / "final.e00.pt")
    assert list(one_e00) == list(e00)
    assert all(torch.equal(one_e00[key], e00[key]) for key in e00)


def test_every_epoch_gets_its_own_file(env):
    """40 epochs would write 40 files: pinned here with a cheap 3-epoch run."""
    result = env.invoke("--tiny", "--refit-only", "--epochs", "3", "--checkpoint-every-epoch")
    assert result.exit_code == 0, result.output

    out = env.only_run()
    assert kept(out) == ["final.e00.pt", "final.e01.pt", "final.e02.pt"]
    # The resume checkpoint is still there, still epoch 2's full state.
    resume = torch.load(out / "final.epoch.pt", map_location="cpu", weights_only=False)
    assert set(resume) >= {"state_dict", "best_state", "optimizer", "epoch", "best_epoch"}
    assert int(resume["epoch"]) == 2


# ---------------------------------------------------------------- without the flag


def test_without_checkpoint_every_epoch_no_checkpoint_is_written(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "2")
    assert result.exit_code == 0, result.output

    out = env.only_run()
    assert (out / "final.pt").exists()
    assert not (out / "final.epoch.pt").exists()
    assert kept(out) == []


def test_a_kept_copy_carries_no_optimizer_state(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "2", "--checkpoint-every-epoch")
    assert result.exit_code == 0, result.output

    payload = weights(env.only_run() / "final.e01.pt")
    assert "optimizer" not in payload
    assert payload and all(torch.is_tensor(value) for value in payload.values())
    assert all(value.device.type == "cpu" for value in payload.values())
