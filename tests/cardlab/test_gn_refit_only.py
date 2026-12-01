"""``train-grader-net --refit-only``: the insurance refit without the CV in front of it.

The owner needs a refit of a shipped variant at a fixed epoch count, now, and today the
only way to a refit is the five-fold CV first. ``--refit-only`` calls ``refit_final``
directly, into its own run dir (never a CV run's), with β taken from a CV run dir (a refit
has no held-out fold, so it must not tune β on its own data), and with no ``run_cv`` call
at all.

Offline only: ``TinyBackbone`` on CPU, synthetic 32 px token squares under ``tmp_path``,
the bags and unlabelled pool patched in, at most two epochs. No network, no GPU, no real
data root.
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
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


def config_of(run_dir) -> dict:
    return json.loads((run_dir / "config.json").read_text())


def cv_history(betas: dict) -> str:
    return json.dumps({"seeds": [0], "folds": {}, "betas": betas})


# ---------------------------------------------------------------- the bundle


def test_refit_only_writes_the_bundle_without_a_cv(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "2")
    assert result.exit_code == 0, result.output

    out = env.only_run()
    assert (out / "final.pt").exists()
    config = config_of(out)
    assert config["refit_only"] is True
    assert config["epochs"] == 2
    assert config["trained_epochs"] == 2
    assert not (out / "cv").exists()
    assert not (out / "folds").exists()
    # every key the CV path's bundle carries is still there
    assert {
        "cfg", "variant", "epochs", "backbone", "seeds", "created_at", "beta",
        "trained_epochs", "train_groups", "history",
    } <= set(config)


def test_refit_only_never_runs_cv(env, monkeypatch):
    calls: list[str] = []

    def forbidden(*args, **kwargs):
        calls.append("run_cv")
        raise AssertionError("run_cv must not run on the --refit-only path")

    monkeypatch.setattr(gn_train, "run_cv", forbidden)
    result = env.invoke("--tiny", "--refit-only", "--epochs", "1")
    assert result.exit_code == 0, result.output
    assert calls == []
    assert (env.only_run() / "final.pt").exists()


def test_refit_only_run_dir_name(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "2")
    assert result.exit_code == 0, result.output
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert [path.name for path in env.runs()] == [
        f"grader-net-A-{stamp}-refit-only-e2-s0"
    ]


def test_refit_only_seed_names_the_run_and_its_bundle(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "1", "--seed", "3")
    assert result.exit_code == 0, result.output
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert [path.name for path in env.runs()] == [
        f"grader-net-A-{stamp}-refit-only-e1-s3"
    ]
    assert config_of(env.only_run())["seeds"] == [3]


# ---------------------------------------------------------------- β


def test_refit_only_takes_beta_from_a_cv_run_dir(env, tmp_path):
    cv_run = tmp_path / "grader-net-A-2026-11-30"
    (cv_run / "cv").mkdir(parents=True)
    betas = {f"f{fold}": [0.1 * (fold + 1), 0.0, -0.1 * (fold + 1)] for fold in range(5)}
    (cv_run / "cv" / "history.json").write_text(cv_history(betas))

    result = env.invoke(
        "--tiny", "--refit-only", "--epochs", "1", "--beta-from", str(cv_run)
    )
    assert result.exit_code == 0, result.output
    # per fold, then averaged: mean(0.1..0.5) = 0.3 on β8 and -0.3 on β10
    assert np.allclose(config_of(env.only_run())["beta"], [0.3, 0.0, -0.3])

    # a history.json itself is accepted too
    result = env.invoke(
        "--tiny", "--refit-only", "--epochs", "1", "--seed", "1",
        "--beta-from", str(cv_run / "cv" / "history.json"),
    )
    assert result.exit_code == 0, result.output
    second = [path for path in env.runs() if path.name.endswith("-refit-only-e1-s1")]
    assert len(second) == 1
    assert np.allclose(config_of(second[0])["beta"], [0.3, 0.0, -0.3])


def test_refit_only_without_beta_from_still_writes_a_beta(env):
    result = env.invoke("--tiny", "--refit-only", "--epochs", "1")
    assert result.exit_code == 0, result.output
    assert np.allclose(config_of(env.only_run())["beta"], [0.0, 0.0, 0.0])


# ---------------------------------------------------------------- guards


@pytest.mark.parametrize(
    "args, fragment",
    [
        (["--refit-only", "--epochs", "1", "--shard"], "--shard"),
        (["--refit-only", "--epochs", "1", "--folds", "0"], "--folds"),
        (["--refit-only"], "--epochs"),
        (["--refit-only", "--epochs", "0"], "--epochs"),
    ],
)
def test_refit_only_rejects_combinations_that_make_no_sense(env, args, fragment):
    result = env.invoke("--tiny", *args)
    assert result.exit_code == 2, result.output
    assert fragment in result.output
    assert env.runs() == []


# ---------------------------------------------------------------- default unchanged


def test_default_path_still_runs_the_cv_then_the_refit(env):
    result = env.invoke("--tiny", "--max-epochs", "1")
    assert result.exit_code == 0, result.output
    out = env.only_run()
    assert (out / "cv" / "history.json").exists()   # the CV still happens
    assert (out / "cv" / "oof.parquet").exists()
    assert (out / "final.pt").exists()              # and the refit still follows it
    assert config_of(out)["refit_only"] is False
