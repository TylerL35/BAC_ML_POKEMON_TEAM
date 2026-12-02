"""``_predict_net`` must score bags in bounded chunks, bit-identically to one big batch.

Scoring a fold's test split used to build ONE batch for every bag: ~20x the inner-fold
validation batch, which at 22 GiB for the collate alone OOMs a 44.4 GiB A40 and threw
away a whole wave's output. These tests pin the chunked path:

- the chunk size changes nothing -- probs, per-bag attention and ``groups`` are exactly
  what the single-batch call returns, for any chunk size and with a skipped bag;
- an empty input (no bags, or no cached token) still returns ``(0, 3)`` and ``[]``;
- the bound is real: no forward pass ever scores more than ``chunk_size`` bags;
- the training-time validation path (which builds its own forward passes) inherits the
  same chunking and still produces the recorded, unchunked history/``val_probs``.

``net.eval()`` means BatchNorm uses its running statistics and dropout is off, and every
remaining op (conv, attention pool, CORN head) acts per token/bag with no cross-bag
reduction, so a bag's row cannot depend on its neighbours. Attention and ``groups`` come
out **bit-identical**. The probs are not bit-identical: ``conv2d``/GEMM pick their
blocking from the batch size, so a chunked forward sums in a different order and lands
within 1 float32 ulp (measured 1.19e-07, i.e. ~1e-7 relative). ``PROB_ATOL`` is that
bound with three decades of headroom, and it is six decades below the smallest
probability gap that could move a grade.

Offline only, CPU: ``TinyBackbone``, synthetic 32 px tokens under ``tmp_path``.
"""

import numpy as np
import torch

from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag
from cardlab.gn_model import VARIANTS, GraderNet
from cardlab.gn_tiles import TokenCache
from cardlab.gn_train import _predict_net, train_one
from tests.cardlab.test_gn_resume import bags_5_folds, filled_cache, images, make_bag

#: probs must agree to this absolute tolerance (chunking changes summation order only).
PROB_ATOL = 1e-6

#: ``train_one(bags[:11], bags[11:], [], ..., VARIANTS["A"], TinyBackbone, seed=0,
#: max_epochs=2, device="cpu")`` as recorded from ``f01dcf9`` BEFORE the chunking change:
#: the inner-fold validation scored all 4 bags in one batch, so the chunked path must
#: reproduce these numbers exactly.
RECORDED = {
    "best_epoch": 1,
    "epochs": [0, 1],
    "train_loss": [0.8783025443553925, 0.8624198138713837],
    "val_loss": [1.306395032554394, 1.1950018364413468],
    "val_groups": [12, 13, 14, 15],
    "val_probs": [
        [0.5084378719329834, 0.21337074041366577, 0.27819138765335083],
        [0.5084472894668579, 0.2133510708808899, 0.2782016694545746],
        [0.5084472894668579, 0.21335621178150177, 0.27819645404815674],
        [0.5084279775619507, 0.21336109936237335, 0.27821096777915955],
    ],
}


# ---------------------------------------------------------------- fixtures


def scoring_bags() -> list[Bag]:
    """Seven bags (odd), two tokens each, alternating holder mixes."""
    return [
        make_bag(100 + index, 8.0 + index % 3, index, holders=("slab", "raw"))
        for index in range(7)
    ]


def cache_bags(tmp_path, bags: list[Bag], skip: tuple[int, ...] = ()) -> TokenCache:
    """A token cache for ``bags``; the bags at ``skip`` get no cached token at all."""
    cache = TokenCache(tmp_path / "cache")
    for position, bag in enumerate(bags):
        if position in skip:
            continue
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    return cache


def make_net(seed: int = 0) -> GraderNet:
    torch.manual_seed(int(seed))
    net = GraderNet(TinyBackbone(), VARIANTS["A"], len(MEASURE_KEEP))
    return net.eval()


class RecordingNet:
    """A net double: forwards to ``inner`` and records the bag count of every call.

    ``_predict_net`` only needs ``eval()`` and a call returning ``logits``/``attention``,
    so wrapping the real net is how a test can see the batch each forward pass built
    without touching the production code.
    """

    def __init__(self, inner: GraderNet):
        self.inner = inner
        self.batch_sizes: list[int] = []

    def eval(self) -> "RecordingNet":
        self.inner.eval()
        return self

    def __call__(self, batch: dict) -> dict:
        self.batch_sizes.append(len(batch["groups"]))
        return self.inner(batch)


def probs_equal(left, right) -> bool:
    """Same values to ``PROB_ATOL`` -- chunking may move the last float32 bit."""
    return np.allclose(np.asarray(left), np.asarray(right), rtol=0.0, atol=PROB_ATOL)


def predict(net, bags, cache, cfg=None, **kwargs):
    return _predict_net(net, bags, cache, cfg or VARIANTS["A"], "cpu", **kwargs)


# ---------------------------------------------------------------- equality


def test_chunked_scoring_equals_one_big_batch(tmp_path):
    """Every chunk size returns exactly the single-batch probs, attention and groups."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)
    net = make_net()

    ref_probs, ref_attention, ref_groups = predict(net, bags, cache, chunk_size=len(bags))
    assert ref_groups == [bag.group for bag in bags]

    cases = {"default": predict(net, bags, cache)}
    for chunk_size in (1, 2, 3, len(bags)):
        cases[f"chunk_size={chunk_size}"] = predict(
            net, bags, cache, chunk_size=chunk_size
        )

    for name, (probs, attention, groups) in cases.items():
        assert probs_equal(probs, ref_probs), f"{name}: probs differ"
        assert probs.shape == (len(bags), 3), name
        assert groups == ref_groups, f"{name}: groups differ"
        assert len(attention) == len(ref_attention), name
        for row, (got, want) in enumerate(zip(attention, ref_attention)):
            assert np.array_equal(got, want), f"{name}: attention for bag row {row} differs"


def test_chunked_single_chunk_is_todays_call(tmp_path):
    """One chunk smaller than ``chunk_size`` behaves exactly as the unchunked call."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)
    net = make_net()

    probs, attention, groups = predict(net, bags, cache, chunk_size=1000)
    assert groups == [bag.group for bag in bags]
    assert len(attention) == len(bags)
    # And the default chunk size (256 bags) is also a single chunk here.
    probs_default, attention_default, groups_default = predict(net, bags, cache)
    assert probs_equal(probs, probs_default)
    assert groups == groups_default
    assert all(
        np.array_equal(got, want) for got, want in zip(attention, attention_default)
    )


# ---------------------------------------------------------------- order


def test_skipped_bag_keeps_rows_paired_with_groups(tmp_path):
    """An uncached bag in the middle is dropped and ``groups`` still names each row."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags, skip=(3,))
    net = make_net()

    probs, attention, groups = predict(net, bags, cache, chunk_size=2)
    expected = [bag.group for index, bag in enumerate(bags) if index != 3]
    assert groups == expected
    assert probs.shape == (len(expected), 3)
    assert len(attention) == len(expected)

    # Row ``i`` is the bag ``groups[i]`` scored on its own.
    for row, group in enumerate(groups):
        alone_probs, _, alone_groups = predict(net, [bags[group - 100]], cache, chunk_size=1)
        assert alone_groups == [group]
        assert probs_equal(probs[row], alone_probs[0]), f"row {row} is out of order"


# ---------------------------------------------------------------- empty


def test_empty_input_returns_empty_result(tmp_path):
    """No bags and no cached tokens both give ``(0, 3)``/``[]`` without a forward pass."""
    bags = scoring_bags()
    cache = cache_bags(tmp_path, bags)
    net = RecordingNet(make_net())

    probs, attention, groups = predict(net, [], cache, chunk_size=2)
    assert probs.shape == (0, 3) and probs.dtype == np.float32
    assert attention == [] and groups == []

    empty_cache = TokenCache(tmp_path / "empty_cache")
    probs, attention, groups = predict(net, bags, empty_cache, chunk_size=2)
    assert probs.shape == (0, 3)
    assert attention == [] and groups == []
    assert net.batch_sizes == []


# ---------------------------------------------------------------- the bound


def test_no_forward_pass_scores_more_than_chunk_size(tmp_path):
    """The memory bound is real: N bags at ``chunk_size=k`` never build a batch > k."""
    bags = [make_bag(200 + index, 8.0 + index % 3, index) for index in range(10)]
    cache = cache_bags(tmp_path, bags)
    net = RecordingNet(make_net())

    probs, attention, groups = predict(net, bags, cache, chunk_size=3)

    assert net.batch_sizes == [3, 3, 3, 1]
    assert max(net.batch_sizes) <= 3
    assert probs.shape == (10, 3) and len(attention) == 10
    assert groups == [bag.group for bag in bags]


# ---------------------------------------------------------------- training path


def test_training_validation_history_and_val_probs_unchanged(tmp_path):
    """The chunked inner-fold validation reproduces the unchunked run recorded at f01dcf9."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)

    torch.manual_seed(0)
    result = train_one(
        bags[:11], bags[11:], [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=2, device="cpu",
    )

    assert result.best_epoch == RECORDED["best_epoch"]
    assert [entry["epoch"] for entry in result.history] == RECORDED["epochs"]
    assert [entry["train_loss"] for entry in result.history] == RECORDED["train_loss"]
    assert [entry["val_loss"] for entry in result.history] == RECORDED["val_loss"]
    assert result.val_groups == RECORDED["val_groups"]
    assert probs_equal(result.val_probs, RECORDED["val_probs"])


def test_training_validation_is_scored_in_chunks(tmp_path):
    """A larger inner fold is scored chunk-by-chunk and matches explicit chunked scoring."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = bags[11:], bags[:11]

    torch.manual_seed(0)
    result = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone,
        seed=0, max_epochs=1, device="cpu",
    )

    net = GraderNet(TinyBackbone(), VARIANTS["A"], len(MEASURE_KEEP))
    net.load_state_dict(result.state_dict)
    probs, _, groups = predict(net, val, cache, chunk_size=3)

    assert groups == result.val_groups
    assert probs_equal(result.val_probs, probs)
