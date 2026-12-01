"""GraderNet under real autocast: the scatter accumulations must be dtype-safe.

The ``--amp`` tests only pinned the dtype *plan* (bf16 / fp16 / off) and never ran the
network under autocast, so an A40 died on the first AMP run with

    RuntimeError: index_add_(): self (BFloat16) and source (Float) must have the same
    scalar type      --  cardlab/gn_model.py, ``_segment_softmax``

On CUDA autocast ``exp`` is on the fp32 list, so the attention weights come back float32
while the accumulator (``logits.new_zeros(n)``) is bf16. CPU autocast does *not* promote
``exp``, so to reproduce the A40 offline we emulate exactly that one policy difference with
the ``cuda_like_exp`` fixture: everything still runs on the CPU in bfloat16 autocast, but a
bf16 ``exp`` returns float32, as it would on the GPU. No GPU, no network, no real data.

Offline only: every batch is synthetic and local to this file (the helpers are copied, not
imported from the other test module, so this file pins its own contract).
"""
import pytest
import torch

from cardlab.cornernet import TinyBackbone
from cardlab.gn_model import VARIANTS, GraderNet

REGIONS = 9
SIDES = 2


# ---------------------------------------------------------------- batch helpers


def tiny_batch(tokens=(3, 4), measure=5, size=32, seed=7):
    """A synthetic bag batch in the key/shape layout ``GraderNet.forward`` consumes.

    Two bags of 3 and 4 tokens; the second token has two image chunks so the
    mean-by-token accumulation is exercised, and one measure value is NaN (as ``gn_data``
    keeps it) so the missing-mask path is too.
    """
    gen = torch.Generator().manual_seed(seed)
    tokens = [int(n) for n in tokens]
    n_tokens = sum(tokens)
    chunks = [1, 2] + [1] * (n_tokens - 2)
    n_images = int(sum(chunks))
    img_token = torch.repeat_interleave(torch.arange(n_tokens), torch.tensor(chunks)).long()
    token_bag = torch.cat([torch.full((n,), i) for i, n in enumerate(tokens)]).long()

    values = torch.randn(len(tokens), measure, generator=gen)
    values[0, 0] = float("nan")
    mask = torch.isfinite(values).float()
    return {
        "photo": torch.randn(n_images, 3, size, size, generator=gen),
        "ref": torch.randn(n_images, 3, size, size, generator=gen),
        "img_token": img_token,
        "token_bag": token_bag,
        "region": torch.arange(n_tokens) % REGIONS,
        "side": torch.arange(n_tokens) % SIDES,
        "quality": torch.rand(n_tokens, 4, generator=gen),
        "ref_available": torch.ones(n_tokens),
        "measure": torch.cat([torch.nan_to_num(values, nan=0.0), mask], dim=1),
    }


@pytest.fixture
def cuda_like_exp(monkeypatch):
    """``exp`` on bf16 returns fp32 — the CUDA autocast policy CPU autocast lacks."""
    real_exp = torch.Tensor.exp

    def exp(self):
        out = real_exp(self)
        return out.float() if out.dtype == torch.bfloat16 else out

    monkeypatch.setattr(torch.Tensor, "exp", exp)


def build(variant, seed=11):
    torch.manual_seed(seed)
    return GraderNet(TinyBackbone(), VARIANTS[variant], 5).eval()


# ------------------------------------------------------------------ autocast


@pytest.mark.parametrize("variant", ["A", "B", "C", "D", "E"])
def test_forward_under_autocast_does_not_break_the_scatters(variant, cuda_like_exp):
    """The GPU failure mode: bf16 accumulators must accept fp32 sources (or vice versa)."""
    net = build(variant)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = net(tiny_batch(), adv_lambda=0.05)
    assert out["logits"].shape == (2, 2)
    assert out["attention"].shape == (7,)
    for name, tensor in out.items():
        assert torch.isfinite(tensor).all(), f"{variant}: {name} is not finite"
    if VARIANTS[variant].use_adversary:
        assert out["adv_logit"].shape == (7,)


def test_mean_pooling_forward_under_autocast_is_finite(cuda_like_exp):
    """Variant F pools with a plain mean; it must stay finite under autocast too."""
    net = build("F")
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = net(tiny_batch(), adv_lambda=0.05)
    assert out["logits"].shape == (2, 2)
    for name, tensor in out.items():
        assert torch.isfinite(tensor).all(), f"F: {name} is not finite"


def test_forward_under_plain_cpu_autocast_is_finite():
    """Stock CPU autocast (no emulated promotion) must also return finite outputs."""
    net = build("A")
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = net(tiny_batch(), adv_lambda=0.05)
    for name, tensor in out.items():
        assert torch.isfinite(tensor).all(), f"A: {name} is not finite"


# --------------------------------------------------------------- fp32 is pinned


def test_fp32_logits_and_attention_are_unchanged():
    """With autocast off the numbers are what they were before the dtype fix, bit for bit."""
    net = build("A")
    with torch.no_grad():
        out = net(tiny_batch())
    expected_logits = torch.tensor(
        [[-0.3287709355354309, -0.2356899082660675],
         [0.1951843947172165, -0.26393166184425354]]
    )
    expected_attention = torch.tensor(
        [0.3863820731639862, 0.3054239749908447, 0.30819398164749146,
         0.2635234594345093, 0.28300100564956665, 0.26842835545539856,
         0.18504726886749268]
    )
    assert out["logits"].dtype == torch.float32
    assert out["attention"].dtype == torch.float32
    assert torch.equal(out["logits"], expected_logits), out["logits"].tolist()
    assert torch.equal(out["attention"], expected_attention), out["attention"].tolist()
