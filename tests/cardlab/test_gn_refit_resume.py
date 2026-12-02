"""``train-grader-net --refit-only --resume-from``: continue a long refit where it stopped.

A 40-epoch refit is hours of A40 time and must survive a stop. ``train_one`` already knows
how to resume, but ``refit_final`` and the ``--refit-only`` CLI branch never passed
``resume_from``/``resume_epoch`` through, so the only resumable path was a CV fold. A
resumed refit must continue at the checkpoint's **absolute** epoch (a source at epoch 1
of 0 means the first kept copy is ``final.e02.pt``, never ``final.e00.pt``) and write its
own run dir, leaving the source run untouched.

Offline only: ``TinyBackbone`` on CPU, synthetic 32 px token squares under ``tmp_path``,
the bags and unlabelled pool patched in, at most four epochs. No network, no GPU, no real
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

    def other_run(self, source):
        others = [path for path in self.runs() if path != source]
        assert len(others) == 1, [path.name for path in self.runs()]
        return others[0]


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


def checkpoint_epoch(run_dir) -> int:
    payload = torch.load(run_dir / "final.epoch.pt", map_location="cpu", weights_only=False)
    return int(payload["epoch"])


def source_run(env: CliEnv, epochs: int = 2):
    """A finished 2-epoch refit that kept every epoch, the run a resume starts from."""
    result = env.invoke(
        "--tiny", "--refit-only", "--epochs", str(epochs), "--checkpoint-every-epoch"
    )
    assert result.exit_code == 0, result.output
    return env.only_run()


# ---------------------------------------------------------------- absolute epoch


def test_resume_continues_at_the_absolute_epoch_and_keeps_writing_copies(env):
    source = source_run(env)
    assert kept(source) == ["final.e00.pt", "final.e01.pt"]

    result = env.invoke(
        "--tiny", "--refit-only", "--epochs", "4", "--checkpoint-every-epoch",
        "--resume-from", str(source / "final.epoch.pt"), "--resume-epoch", "2",
    )
    assert result.exit_code == 0, result.output

    resumed = env.other_run(source)
    assert resumed != source
    # absolute numbering: the resumed run never restarts at e00
    assert kept(resumed) == ["final.e02.pt", "final.e03.pt"]
    assert checkpoint_epoch(resumed) == 3
    # the source run is untouched by the resume
    assert kept(source) == ["final.e00.pt", "final.e01.pt"]
    assert checkpoint_epoch(source) == 1


def test_resumed_weights_continue_from_the_source(env):
    source = source_run(env)
    result = env.invoke(
        "--tiny", "--refit-only", "--epochs", "4", "--checkpoint-every-epoch",
        "--resume-from", str(source / "final.epoch.pt"), "--resume-epoch", "2",
    )
    assert result.exit_code == 0, result.output
    resumed = env.other_run(source)

    before = weights(source / "final.e01.pt")
    after = weights(resumed / "final.e02.pt")
    assert set(after) == set(before)
    moved = max(float((after[key] - before[key]).abs().max()) for key in before)
    # training moved off the source weights, but only by one epoch (it started there)
    assert moved > 1e-9
    assert moved < 1e-1


def test_resume_epoch_counts_from_a_bare_state_dict(env, tmp_path):
    source = source_run(env)
    bare = tmp_path / "bare.pt"
    torch.save(weights(source / "final.e00.pt"), bare)

    result = env.invoke(
        "--tiny", "--refit-only", "--epochs", "4", "--checkpoint-every-epoch",
        "--resume-from", str(bare), "--resume-epoch", "3",
    )
    assert result.exit_code == 0, result.output

    resumed = env.other_run(source)
    assert kept(resumed) == ["final.e03.pt"]
    assert checkpoint_epoch(resumed) == 3


def test_fresh_refit_still_starts_at_epoch_zero(env):
    out = source_run(env)
    assert kept(out) == ["final.e00.pt", "final.e01.pt"]
    assert checkpoint_epoch(out) == 1
