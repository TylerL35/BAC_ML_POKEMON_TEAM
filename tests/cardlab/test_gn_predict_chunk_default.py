"""The default inference chunk must stay small enough to fit beside a training job.

``_predict_net`` bounds *bags* per forward pass, but a real bag carries ~15.7 tokens with
several images each: 256 bags measured **22.14 GiB** of activations on a 44.4 GiB A40 --
the exact allocation that OOM'd at every epoch-boundary validation pass, *beside* a
resident model + optimiser (~23 GB). That is ~86 MB per bag, so the default must stay well
under ~150 bags; ``PREDICT_CHUNK`` is pinned at 32 (~2.8 GiB).

These tests only pin the default: the chunked loop, its signature and the values it
returns are untouched, so ``predict(net, bags, cache)`` still equals one big batch.

Offline only, CPU: ``TinyBackbone``, synthetic 32 px tokens under ``tmp_path``.
"""

import inspect

import numpy as np
import torch

from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag
from cardlab.gn_model import VARIANTS, GraderNet
from cardlab.gn_tiles import TokenCache
from cardlab.gn_train import PREDICT_CHUNK, _predict_net
from tests.cardlab.test_gn_resume import images, make_bag

#: probs must agree to this absolute tolerance (chunking changes summation order only).
PROB_ATOL = 1e-6


# ---------------------------------------------------------------- fixtures


def scoring_bags() -> list[Bag]:
    """Seven bags (odd), two tokens each, alternating holder mixes."""
    return [
        make_bag(100 + index, 8.0 + index % 3, index, holders=("slab", "raw"))
        for index in range(7)
    ]


def cache_bags(tmp_path, bags: list[Bag]) -> TokenCache:
    """A token cache for every token of every bag in ``bags``."""
    cache = TokenCache(tmp_path / "cache")
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    return cache


def make_net(seed: int = 0) -> GraderNet:
    torch.manual_seed(int(seed))
    net = GraderNet(TinyBackbone(), VARIANTS["A"], len(MEASURE_KEEP))
    return net.eval()


def predict(net, bags, cache, cfg=None, **kwargs):
    return _predict_net(net, bags, cache, cfg or VARIANTS["A"], "cpu", **kwargs)


# ---------------------------------------------------------------- the pinned default


def test_default_predict_chunk_fits_beside_a_training_job():
    """``PREDICT_CHUNK`` is 32 -- 256 bags OOM'd an A40, so nobody may raise it quietly."""
    assert PREDICT_CHUNK == 32
    default = inspect.signature(_predict_net).parameters["chunk_size"].default
    # Late-bound on purpose: ``None`` means "read PREDICT_CHUNK at call time", so a
    # runtime override takes effect; the constant above is what callers actually get.
    assert default is None


# ---------------------------------------------------------------- the default path


def test_default_chunk_scores_exactly_like_one_big_batch(tmp_path):
    """``predict`` without ``chunk_size`` returns the single-batch probs, attention, groups."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)
    net = make_net()

    ref_probs, ref_attention, ref_groups = predict(net, bags, cache, chunk_size=len(bags))
    probs, attention, groups = predict(net, bags, cache)

    assert np.allclose(
        np.asarray(probs), np.asarray(ref_probs), rtol=0.0, atol=PROB_ATOL
    )
    assert probs.shape == (len(bags), 3)
    assert groups == ref_groups == [bag.group for bag in bags]
    assert len(attention) == len(ref_attention)
    for row, (got, want) in enumerate(zip(attention, ref_attention)):
        assert np.array_equal(got, want), f"attention for bag row {row} differs"
