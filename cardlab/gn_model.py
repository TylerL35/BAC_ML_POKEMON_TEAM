"""Task 3: GraderNet, the grader network over a bag of (photo, reference) tokens.

The design is spec §3.2–§3.6: every gradable tile of every photo of a physical card is a
token, paired with the *same region* of the pristine reference so the network learns what
differs from a perfect copy instead of which card it is. The shared encoder turns each
image into a pooled feature, the token features go through a small MLP plus region, side
and quality embeddings, gated attention pools the bag, and a CORN ordinal head predicts
PSA 8 / 9 / 10. A gradient-reversal head predicts slab-vs-raw on the token features; the
holder type itself is never a model input.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRADE_MIN = 8           # PSA 8 is class 0; grades are 8, 9, 10 (``grader.GRADES``)
N_GRADES = 3
N_CORN = 2              # P(>8) and P(>9 | >8)
N_REGIONS = 9           # corner_tl … surface_art
N_SIDES = 2             # front, back
N_QUALITY = 4           # sharpness / reference, glare_frac, px_per_mm, ref_aligned

#: A ConvNeXt stage parameter is named ``…stages.<i>.…``; the ``HfBackbone`` prefix ``model.``
#: (and anything else an encoder puts in front) is irrelevant because we search, not match.
_STAGE_RE = re.compile(r"stages\.(\d+)\.")


@dataclass(frozen=True)
class GraderNetConfig:
    """One arm of the ablation table. Tasks 4–7 use these field names verbatim.

    ``holder_aug`` and ``adv_lambda_max`` are read by ``gn_tiles`` / ``gn_train`` (the
    augmentation and the λ ramp); the network itself only needs the rest.
    """

    use_reference: bool = True
    use_adversary: bool = True
    holder_aug: bool = True
    use_measure: bool = True
    finetune: bool = True
    pooling: str = "attention"
    d: int = 256
    dropout: float = 0.2
    trainable_stages: tuple[int, ...] = (2, 3)
    adv_lambda_max: float = 0.1


VARIANTS: dict[str, GraderNetConfig] = {
    "A": GraderNetConfig(),
    "B": GraderNetConfig(use_reference=False),
    "C": GraderNetConfig(use_adversary=False, holder_aug=False),
    "D": GraderNetConfig(use_measure=False),
    "E": GraderNetConfig(finetune=False),
    "F": GraderNetConfig(pooling="mean"),
}


def set_trainable_stages(backbone: nn.Module, stages: tuple[int, ...] = ()) -> int:
    """Unfreeze only ``stages.<i>.`` parameters with ``i`` in ``stages``; freeze the rest.

    Works for a bare Hugging Face ConvNeXt and for the ``HfBackbone`` wrapper (whose names
    carry a ``model.`` prefix). Stem, embeddings and every other stage stay frozen, so a
    small labelled set cannot drag the early layers off their pretrained features.
    Returns the number of trainable tensors; ``stages=()`` freezes everything and returns 0.
    A stand-in whose parameters are not named ``stages.<i>.`` (e.g. ``TinyBackbone``'s
    ``stage3``) ends up fully frozen, which is the honest reading of the rule.
    """
    wanted = {int(stage) for stage in stages}
    trainable = 0
    for name, parameter in backbone.named_parameters():
        match = _STAGE_RE.search(name)
        keep = match is not None and int(match.group(1)) in wanted
        parameter.requires_grad_(keep)
        trainable += int(keep)
    return trainable


class GradReverse(torch.autograd.Function):
    """Identity forward; the backward pass multiplies the gradient by ``-lam``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:  # noqa: D102
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # noqa: D102
        return grad * -ctx.lam, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Domain-adversarial gradient reversal (Ganin & Lempitsky 2015)."""
    return GradReverse.apply(x, float(lam))


def _segment_softmax(logits: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax over the tokens of each bag (``index`` maps token → bag).

    ``weights`` is cast back to ``logits.dtype``: under CUDA autocast ``exp`` is on the fp32
    list, so the exponential returns float32 while the accumulator inherits the bf16 logits,
    and the in-place scatter would raise. The cast is a no-op off autocast, so fp32 results
    are untouched.
    """
    peak = logits.new_full((n,), -torch.inf).scatter_reduce_(
        0, index, logits, reduce="amax", include_self=True
    )
    weights = (logits - peak[index]).exp().to(logits.dtype)
    total = logits.new_zeros(n).index_add_(0, index, weights)
    return weights / total[index].clamp_min(1e-12)


class GraderNet(nn.Module):
    """Bag-of-tokens grader: shared encoder, gated attention pool, CORN head, adversary.

    ``forward`` takes the plain batch dict from ``gn_data`` / ``gn_train``:

    - ``photo [N,3,S,S]``, ``ref [N,3,S,S]``  every image of every token, flattened;
    - ``img_token [N]``                        which token each image belongs to;
    - ``token_bag [T]``, ``region [T]``, ``side [T]``, ``quality [T,4]``,
      ``ref_available [T]``;
    - ``measure [B,2·n_measure]``              values (NaN → 0) then the missing-mask.

    It returns ``logits [B,2]``, ``attention [T]`` and, when the config has an adversary,
    ``adv_logit [T]``. The backbone's trainable stages come from the config
    (``finetune=False`` freezes it entirely), so the net owns its own freezing rule.
    """

    def __init__(self, backbone: nn.Module, cfg: GraderNetConfig, n_measure: int,
                 attention_dim: int = 128):
        super().__init__()
        if cfg.pooling not in ("attention", "mean"):
            raise ValueError(f"GraderNet: unknown pooling {cfg.pooling!r}")
        self.backbone = backbone
        self.cfg = cfg
        self.n_measure = int(n_measure)
        self.stage_channels = tuple(int(c) for c in getattr(backbone, "stage_channels"))
        self.encoder_dim = self.stage_channels[-1]
        self.n_trainable_stage_tensors = set_trainable_stages(
            backbone, cfg.trainable_stages if cfg.finetune else ()
        )
        if hasattr(backbone, "trainable"):
            # Keep the wrapper's train/eval policy in step with the parameters just set, so a
            # frozen encoder stays in eval (no BatchNorm drift) and a fine-tuned one trains.
            backbone.trainable = bool(cfg.finetune)

        token_in = 2 * self.encoder_dim if cfg.use_reference else self.encoder_dim
        self.token_mlp = nn.Sequential(
            nn.Linear(token_in, cfg.d), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d, cfg.d), nn.GELU(),
        )
        self.region_emb = nn.Embedding(N_REGIONS, cfg.d)
        self.side_emb = nn.Embedding(N_SIDES, cfg.d)
        self.quality_mlp = nn.Sequential(nn.Linear(N_QUALITY, cfg.d), nn.GELU())
        self.attn_v = nn.Linear(cfg.d, attention_dim)
        self.attn_u = nn.Linear(cfg.d, attention_dim)
        self.attn_w = nn.Linear(attention_dim, 1)
        self.drop = nn.Dropout(cfg.dropout)

        head_in = cfg.d
        if cfg.use_measure:
            self.measure_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(2 * self.n_measure, cfg.d), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d, cfg.d), nn.GELU(),
            )
            head_in += cfg.d
        else:
            self.measure_mlp = None
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(head_in, N_CORN))

        if cfg.use_adversary:
            hidden = max(2, cfg.d // 2)
            self.adv: nn.Module | None = nn.Sequential(
                nn.Linear(cfg.d, hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(hidden, 1),
            )
        else:
            self.adv = None

    # ------------------------------------------------------------------ forward

    def forward(self, batch: dict, adv_lambda: float = 0.0) -> dict:
        photo = batch["photo"]
        img_token = batch["img_token"].to(photo.device).long()
        n_tokens = int(batch["token_bag"].numel())
        f_p = self._mean_by_token(self._image_features(photo), img_token, n_tokens)

        if self.cfg.use_reference:
            f_r = self._mean_by_token(self._image_features(batch["ref"]), img_token, n_tokens)
            # A token without a reference has no difference signal, so its difference channel
            # is zeroed: ``f_p - f_r -> 0``, never ``f_p`` (which would read as the photo
            # differing wholly from the reference). ``ref_available``/``ref_aligned`` still
            # tell the head that the comparison is missing, without leaking the placeholder.
            available = batch["ref_available"].to(f_p.dtype).to(f_p.device).reshape(-1, 1)
            token_in = torch.cat([f_p, (f_p - f_r) * available], dim=1)
        else:
            token_in = f_p

        h = self.token_mlp(token_in)
        h = h + self.region_emb(batch["region"].long().to(h.device))
        h = h + self.side_emb(batch["side"].long().to(h.device))
        h = h + self.quality_mlp(batch["quality"].to(h.dtype).to(h.device))

        token_bag = batch["token_bag"].to(h.device).long()
        n_bags = int(batch["measure"].shape[0])
        bag, attention = self._pool(h, token_bag, n_bags)

        head_in = [self.drop(bag)]
        if self.measure_mlp is not None:
            head_in.append(self.measure_mlp(batch["measure"].to(bag.dtype).to(bag.device)))
        out = {"logits": self.head(torch.cat(head_in, dim=1)), "attention": attention}
        if self.adv is not None:
            out["adv_logit"] = self.adv(grad_reverse(h, adv_lambda)).squeeze(-1)
        return out

    # ------------------------------------------------------------------ pieces

    def _image_features(self, images: torch.Tensor) -> torch.Tensor:
        """Global-average-pool the last encoder stage: ``[N,3,S,S] -> [N,C]``."""
        return self.backbone(images)[-1].mean(dim=(2, 3))

    @staticmethod
    def _mean_by_token(values: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
        """Mean ``values [N,C]`` over the images of each token (edge chunks share a token)."""
        total = values.new_zeros(n, values.shape[1]).index_add_(0, index, values)
        counts = values.new_zeros(n).index_add_(0, index, torch.ones_like(values[:, 0]))
        return total / counts.clamp_min(1.0).unsqueeze(1)

    def _pool(self, h: torch.Tensor, token_bag: torch.Tensor, n_bags: int):
        """Gated attention MIL (Ilse et al. 2018) per bag, or the plain mean."""
        if self.cfg.pooling == "mean":
            return self._mean_by_token(h, token_bag, n_bags), h.new_zeros(h.shape[0])
        gate = torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))
        attention = _segment_softmax(self.attn_w(gate).squeeze(-1), token_bag, n_bags)
        # Same rule as ``_segment_softmax``: the accumulator takes its dtype from ``h``, so
        # the source is cast down to it rather than the other way round.
        bag = h.new_zeros(n_bags, h.shape[1]).index_add_(
            0, token_bag, (attention.unsqueeze(1) * h).to(h.dtype)
        )
        return bag, attention


# ---------------------------------------------------------------------- CORN head


def corn_loss(logits: torch.Tensor, grade: torch.Tensor, class_weight: torch.Tensor) -> torch.Tensor:
    """CORN loss: task 0 is P(>8) on every row, task 1 is P(>9 | >8) on grade > 8 rows.

    Each row is weighted by ``class_weight[grade]`` so a rare grade still moves the head.
    """
    grade = grade.to(dtype=logits.dtype).reshape(-1)
    valid = (
        torch.isfinite(grade) & (grade == grade.round())
        & (grade >= GRADE_MIN) & (grade <= GRADE_MIN + N_GRADES - 1)
    )
    if not bool(valid.all()):
        raise ValueError(
            f"corn_loss: grades must be in {tuple(float(GRADE_MIN + i) for i in range(N_GRADES))}, "
            f"got {grade.tolist()}"
        )
    index = (grade.round().long() - GRADE_MIN).clamp(0, N_GRADES - 1)
    weight = class_weight.to(device=logits.device, dtype=logits.dtype)[index]

    above_8 = grade > float(GRADE_MIN)
    loss_0 = F.binary_cross_entropy_with_logits(
        logits[:, 0], above_8.to(logits.dtype), reduction="none"
    )
    total = (loss_0 * weight).sum()
    denominator = weight.sum()
    if bool(above_8.any()):
        loss_1 = F.binary_cross_entropy_with_logits(
            logits[above_8, 1], (grade[above_8] > float(GRADE_MIN + 1)).to(logits.dtype),
            reduction="none",
        )
        total = total + (loss_1 * weight[above_8]).sum()
        denominator = denominator + weight[above_8].sum()
    return total / denominator.clamp_min(torch.finfo(logits.dtype).tiny)


def corn_probs(logits: torch.Tensor) -> torch.Tensor:
    """CORN conditional logits → ``[P(8), P(9), P(10)]`` (rows sum to one)."""
    p_above_8 = torch.sigmoid(logits[:, 0])
    p_above_9 = torch.sigmoid(logits[:, 1])
    return torch.stack(
        [1.0 - p_above_8, p_above_8 * (1.0 - p_above_9), p_above_8 * p_above_9], dim=1
    )


def class_weights(grades: np.ndarray) -> torch.Tensor:
    """Class weights ∝ ``1/sqrt(freq)`` over PSA 8/9/10, normalised to mean 1.

    An absent grade is floored to frequency 1; it never appears in a batch, so the weight
    only affects the normalisation and keeps the function total instead of dividing by 0.
    """
    grades = np.asarray(grades).reshape(-1)
    index = np.clip(np.floor(grades.astype(np.float64)).astype(int) - GRADE_MIN, 0, N_GRADES - 1)
    counts = np.bincount(index, minlength=N_GRADES)[:N_GRADES].astype(np.float64)
    raw = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    return torch.tensor(raw / raw.mean(), dtype=torch.float32)
