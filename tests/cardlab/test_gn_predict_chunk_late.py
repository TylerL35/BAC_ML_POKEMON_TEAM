"""``_predict_net`` must read ``PREDICT_CHUNK`` when it is called, not when imported.

``chunk_size: int = PREDICT_CHUNK`` bound the constant at import time, so a runtime
``cardlab.gn_train.PREDICT_CHUNK = ...`` (a pod-side monkeypatch, a ``--predict-chunk``
flag, a test) silently kept using 32 bags and asked for 18-20 GiB beside the resident
model. The default must be late-bound: ``None`` means "use ``PREDICT_CHUNK`` *now*",
and an explicit ``chunk_size`` still wins.

Offline only, CPU: ``TinyBackbone``, synthetic 32 px tokens under ``tmp_path``.
"""

import numpy as np
import torch

import cardlab.gn_train as gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag
from cardlab.gn_model import VARIANTS, GraderNet
from cardlab.gn_tiles import TokenCache
from cardlab.gn_train import _predict_net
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


class RecordingNet:
    """A net double: forwards to ``inner`` and records the bag count of every call."""

    def __init__(self, inner: GraderNet):
        self.inner = inner
        self.batch_sizes: list[int] = []

    def eval(self) -> "RecordingNet":
        self.inner.eval()
        return self

    def __call__(self, batch: dict) -> dict:
        self.batch_sizes.append(len(batch["groups"]))
        return self.inner(batch)


def predict(net, bags, cache, cfg=None, **kwargs):
    return _predict_net(net, bags, cache, cfg or VARIANTS["A"], "cpu", **kwargs)


# ---------------------------------------------------------------- late binding


def test_default_chunk_reads_the_constant_at_call_time(tmp_path, monkeypatch):
    """``PREDICT_CHUNK = 2`` at runtime bounds the default call at 2 bags per forward."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)
    net = RecordingNet(make_net())

    monkeypatch.setattr(gn_train, "PREDICT_CHUNK", 2)
    probs, attention, groups = predict(net, bags, cache)

    assert max(net.batch_sizes) <= 2, f"default ignored PREDICT_CHUNK: {net.batch_sizes}"
    assert net.batch_sizes == [2, 2, 2, 1]
    assert probs.shape == (len(bags), 3)
    assert len(attention) == len(bags)
    assert groups == [bag.group for bag in bags]


def test_explicit_chunk_size_still_wins_over_the_constant(tmp_path, monkeypatch):
    """An explicit ``chunk_size`` beats the runtime constant: one batch for all bags."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)
    net = RecordingNet(make_net())

    monkeypatch.setattr(gn_train, "PREDICT_CHUNK", 2)
    probs, attention, groups = predict(net, bags, cache, chunk_size=len(bags))

    assert net.batch_sizes == [len(bags)]
    assert probs.shape == (len(bags), 3)
    assert groups == [bag.group for bag in bags]


# ---------------------------------------------------------------- same results


def test_late_bound_default_scores_like_an_explicit_chunk(tmp_path, monkeypatch):
    """The late-bound default returns the same probs/attention/groups as chunk_size=2."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)

    monkeypatch.setattr(gn_train, "PREDICT_CHUNK", 2)
    probs, attention, groups = predict(make_net(), bags, cache)
    ref_probs, ref_attention, ref_groups = predict(make_net(), bags, cache, chunk_size=2)

    assert np.allclose(np.asarray(probs), np.asarray(ref_probs), rtol=0.0, atol=PROB_ATOL)
    assert groups == ref_groups == [bag.group for bag in bags]
    assert len(attention) == len(ref_attention)
    for row, (got, want) in enumerate(zip(attention, ref_attention)):
        assert np.array_equal(got, want), f"attention for bag row {row} differs"
