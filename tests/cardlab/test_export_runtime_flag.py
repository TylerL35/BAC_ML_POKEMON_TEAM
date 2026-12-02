"""``cardlab export-runtime --gradernet-dir DIR`` — the documented spelling, and its alias.

The plan and the brief called the flag ``--gradernet``; the integration page documents it
as ``--gradernet-dir`` next to ``--grader``. Both spellings select the same option, and the
help text shows ``--gradernet-dir`` first, so the documented command works verbatim.

Offline only: the synthetic runtime from ``service_fakes`` and a one-epoch tiny bundle.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from cardlab import cli, gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_bundle import export_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_infer import GraderNetPredictor
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.service.runtime import load_runtime
from tests.cardlab.service_fakes import write_fake_data_root

TOKEN_PX = 32


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("export-runtime-flag")
    cache = TokenCache(root / "cache")
    bags: list[Bag] = []
    for group in (1, 2):
        bag = Bag(
            group=group,
            card_id=f"sv01-{group:03d}",
            card_set_id="sv01",
            grade=8.0 + group,
            fold=group % 2,
            train_only=False,
            tokens=[
                TokenRef(
                    photo_id=f"p{group}_{index}",
                    sha256=f"sha{group}{index}",
                    local_path=f"/offline/{group}_{index}.png",
                    tile_name=region,
                    side="front",
                    holder="slab",
                    quality=(0.9, 0.0, 14.0),
                )
                for index, region in enumerate(("corner_tl", "surface_art"))
            ],
            measure=np.zeros(len(MEASURE_KEEP), np.float32),
        )
        bags.append(bag)
        for index, tok in enumerate(bag.tokens):
            gen = np.random.default_rng(100 * group + index)
            cache.put(
                tok.photo_id,
                tok.tile_name,
                TokenImages(
                    photo=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
                    ref=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
                    ref_available=True,
                    ref_aligned=False,
                ),
            )
    run_dir = gn_train.refit_final(
        bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, root / "run",
        backbone_name="tiny",
    )
    return export_gradernet(run_dir, root / "bundle", refit=True)


def _export(tmp_path, monkeypatch, *args: str):
    settings = write_fake_data_root(tmp_path / "owner")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    return CliRunner().invoke(
        cli.app, ["export-runtime", "--out", str(tmp_path / "runtime"), "--no-sam", *args]
    )


def test_the_help_shows_the_gradernet_dir_spelling():
    result = CliRunner().invoke(cli.app, ["export-runtime", "--help"])

    assert result.exit_code == 0
    assert "--gradernet-dir" in result.output


@pytest.mark.parametrize("flag", ["--gradernet-dir", "--gradernet"])
def test_both_spellings_record_the_bundle(tmp_path, monkeypatch, bundle, flag):
    result = _export(tmp_path, monkeypatch, flag, str(bundle))

    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "runtime" / "manifest.json").read_text())
    assert manifest["gradernet"] == "gradernet"
    assert isinstance(load_runtime(tmp_path / "runtime").gradernet, GraderNetPredictor)


def test_the_gradernet_dir_also_takes_a_refit_run_dir(tmp_path, monkeypatch, bundle):
    """``refit_final``'s own layout (``final.pt`` + ``config.json``) is accepted too."""
    ship = tmp_path / "ship"
    ship.mkdir()
    (ship / "config.json").write_bytes((bundle / "config.json").read_bytes())
    (ship / "final.pt").write_bytes((bundle / "model.pt").read_bytes())

    result = _export(tmp_path, monkeypatch, "--gradernet-dir", str(ship))

    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "runtime" / "manifest.json").read_text())
    assert manifest["gradernet"] == "gradernet"
