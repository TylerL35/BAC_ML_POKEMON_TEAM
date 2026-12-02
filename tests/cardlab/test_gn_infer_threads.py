"""The GraderNet predictor caps torch's thread count when it loads.

Measured on the owner's Mac (report §Task 5): torch's default is every core, and for a
single listing's bag that is pure oversubscription — the slab listing took 44.8 s wall /
180.1 s CPU at the default and 22.1 s wall / 50.1 s CPU at four threads, with identical
probabilities. So ``GraderNetPredictor.load`` pins ``torch.set_num_threads`` to
``DEFAULT_TORCH_THREADS`` (4) unless ``CARDLAB_TORCH_THREADS`` says otherwise; a value
that is not a positive integer is a clear error, not a silent fallback.

Offline only: a one-epoch ``TinyBackbone`` bundle under ``tmp_path``. The tests restore
torch's thread count afterwards, because it is process-global.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from cardlab import gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_bundle import export_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_infer import (
    DEFAULT_TORCH_THREADS,
    THREADS_ENV,
    GraderNetPredictor,
    listing_photos,
)
from cardlab.pipeline import photo_columns, process_photo
from cardlab.pristine import load_pristine
from tests.cardlab.service_fakes import synthetic_photo, write_pristine
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages

TOKEN_PX = 32


@pytest.fixture(autouse=True)
def restore_threads():
    """torch's thread count is process-global: put it back after every test."""
    before = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(before)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("gn-threads")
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


def _listing(tmp_path):
    """One synthetic registered front photo, as ``listing_photos`` wants it."""
    settings = write_pristine(tmp_path)
    image = synthetic_photo()
    pristine = load_pristine(settings.pristine_dir / "sv01" / "001.webp")
    result = process_photo(image, pristine, "unknown", settings)
    tiles = pd.DataFrame(
        [{**tile, **photo_columns(result), "photo_id": "0", "gradable": True}
         for tile in result.tiles]
    )
    photos = listing_photos([image], [result], tiles)
    features = {
        "tiles": tiles,
        "card_id": "sv01-001",
        "sharp_refs": None,
        "settings": settings,
    }
    return photos, pristine.canon_bgr, features


def test_predict_reapplies_the_cap_in_a_fresh_process(bundle, tmp_path, monkeypatch):
    """A ``spawn`` worker unpickles the predictor with torch back at its default."""
    monkeypatch.delenv(THREADS_ENV, raising=False)
    predictor = GraderNetPredictor.load(bundle)
    photos, pristine_canon, features = _listing(tmp_path)

    torch.set_num_threads(1)  # what the child process starts with

    out = predictor.predict(photos, pristine_canon, features)

    assert torch.get_num_threads() == DEFAULT_TORCH_THREADS
    assert out["can_tell"] is True


def test_load_caps_torch_to_four_threads_by_default(bundle, monkeypatch):
    monkeypatch.delenv(THREADS_ENV, raising=False)

    GraderNetPredictor.load(bundle)

    assert DEFAULT_TORCH_THREADS == 4
    assert torch.get_num_threads() == 4


def test_an_empty_env_var_means_the_default(bundle, monkeypatch):
    """An empty value (a compose file with an unset interpolation) is "not set"."""
    monkeypatch.setenv(THREADS_ENV, "")

    GraderNetPredictor.load(bundle)

    assert torch.get_num_threads() == DEFAULT_TORCH_THREADS


def test_the_env_var_overrides_the_cap(bundle, monkeypatch):
    monkeypatch.setenv(THREADS_ENV, "2")

    GraderNetPredictor.load(bundle)

    assert torch.get_num_threads() == 2


@pytest.mark.parametrize("value", ["nonsense", "0", "-3", "2.5"])
def test_an_invalid_cap_is_a_clear_error(bundle, monkeypatch, value):
    monkeypatch.setenv(THREADS_ENV, value)

    with pytest.raises(ValueError) as caught:
        GraderNetPredictor.load(bundle)

    assert THREADS_ENV in str(caught.value)
