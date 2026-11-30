"""Task 4: train GraderNet on the frozen sv01 folds, then refit on everything.

The protocol is spec §4.1-§4.3. Every outer fold *f* (0-4) is trained on the other
sv01 folds plus every ``train_only`` bag, early-stopped on the **inner** validation
fold ``(f + 1) % 5`` and decision-tuned on that same inner fold; fold *f* itself is
never seen by the fit, the early stop or the bias. Three seeds are averaged into one
ensemble per fold, γ the class bias β = (β8, 0, β10) is tuned on the seed-averaged
inner-fold probabilities (maximise exact subject to balanced ≥ 0.3745, else maximise
balanced), and the fold's own training bags are scored too so the seen-vs-unseen gap
is measurable. ``refit_final`` then trains the "6th model" on all sv01 folds plus the
train-only bags for the median number of CV epochs, with no early stopping.

Two rules from the earlier reviews live here:

- **No silent foldless bag.** A labelled, non-train-only bag whose ``fold`` is ``None``
  (a manifest gap) would belong to no fold and escape every split; ``run_cv`` and
  ``refit_final`` raise a :class:`ValueError` naming it instead (Task 1 review #1).
- **``train_one`` owns the backbone's freezing.** ``GraderNet.__init__`` has an opinion,
  but the training loop re-applies ``set_trainable_stages`` every epoch, so neither the
  config baked into a caller's ``backbone_factory`` nor a deliberately frozen wrapper
  can decide whether the backbone trains (Task 3 review #2). A given epoch trains the
  backbone when ``cfg.finetune`` is on and ``epoch >= warmup_epochs``; a frozen backbone
  is forced to eval so its BatchNorm statistics cannot drift.

A batch is the plain dict ``GraderNet.forward`` reads (``photo``, ``ref``, ``img_token``,
``token_bag``, ``region``, ``side``, ``quality``, ``ref_available``, ``measure``) plus the
supervision this module adds: ``grades [B]`` (NaN for adversary-only bags -- ``corn_loss``
raises on those, so they are filtered before the loss), ``slab [T]`` (the adversary's
target, ``holder == "slab"``) and ``groups`` (the bag ids, for reporting).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardlab.cornertrain import select_device
from cardlab.embed import _dino_input
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef, raw_view
from cardlab.gn_model import (
    GRADE_MIN,
    N_GRADES,
    VARIANTS,
    GraderNet,
    GraderNetConfig,
    class_weights,
    corn_loss,
    corn_probs,
    set_trainable_stages,
)
from cardlab.gn_tiles import TokenCache, TokenImages, holder_augment
from cardlab.grader import exact_metrics
from cardlab.regions import REGION_NAMES

__all__ = [
    "TrainResult",
    "collate",
    "holder_mix",
    "predict",
    "refit_final",
    "run_cv",
    "train_one",
    "tune_bias",
]

#: the graded classes, index 0..2 (``grader.GRADES``).
GRADES = np.array([8.0, 9.0, 10.0])
#: the frozen sv01 folds; the inner validation fold of outer fold *f* is ``(f+1) % 5``.
N_FOLDS = 5
#: the team guardrail from the spec §4.6.
BALANCE_GUARD = 0.3745
#: the token vocabulary order, matching ``gn_model.N_REGIONS``.
_REGION_INDEX = {name: index for index, name in enumerate(REGION_NAMES)}
_SIDE_INDEX = {"front": 0, "back": 1}
_SLAB = "slab"


# ------------------------------------------------------------------ batching


def _empty_batch() -> dict:
    """A batch with no bag: the shape ``collate`` returns when nothing is cached."""
    return {
        "photo": torch.zeros((0, 3, 1, 1)),
        "ref": torch.zeros((0, 3, 1, 1)),
        "img_token": torch.zeros(0, dtype=torch.long),
        "token_bag": torch.zeros(0, dtype=torch.long),
        "region": torch.zeros(0, dtype=torch.long),
        "side": torch.zeros(0, dtype=torch.long),
        "quality": torch.zeros((0, 4)),
        "ref_available": torch.zeros(0),
        "measure": torch.zeros((0, 2 * len(MEASURE_KEEP))),
        "grades": torch.zeros(0),
        "slab": torch.zeros(0),
        "groups": [],
    }


def _subset(size: int, limit: int, rng: np.random.Generator) -> list[int]:
    """``limit`` distinct indices below ``size``, in ascending order (deterministic order)."""
    if size <= limit:
        return list(range(size))
    return [int(i) for i in np.sort(rng.choice(size, size=int(limit), replace=False))]


def collate(
    bags: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    rng: np.random.Generator | None,
    max_tokens: int = 64,
    max_chunks: int = 4,
) -> dict:
    """Turn bags into one ``GraderNet`` batch; the cache supplies the pixels.

    With ``rng`` (training) at most ``max_tokens`` tokens per bag and ``max_chunks``
    chunks per edge token are sampled, and ``holder_augment`` runs when
    ``cfg.holder_aug``. Without ``rng`` (evaluation) every token and chunk is used and
    nothing is augmented. Tokens missing from the cache -- and bags left with no
    token at all -- are skipped, so a thin cache never crashes a run. ``measure`` is
    the bag's vector with NaN replaced by 0 followed by its missing-mask, the layout
    ``GraderNet.forward`` expects.
    """
    photos: list[np.ndarray] = []
    refs: list[np.ndarray] = []
    img_token: list[int] = []
    token_bag: list[int] = []
    region: list[int] = []
    side: list[int] = []
    quality: list[list[float]] = []
    ref_available: list[float] = []
    slab: list[float] = []
    grades: list[float] = []
    measures: list[np.ndarray] = []
    groups: list[int] = []

    for bag in bags:
        picked: list[tuple[TokenRef, TokenImages]] = []
        for tok in bag.tokens:
            cached = cache.get(tok.photo_id, tok.tile_name)
            if cached is None or not cached.photo:
                continue
            picked.append((tok, cached))
        if not picked:
            continue
        if rng is not None:
            picked = [picked[i] for i in _subset(len(picked), int(max_tokens), rng)]

        bag_index = len(groups)
        measure = np.asarray(bag.measure, dtype=np.float32).reshape(-1)
        values = np.nan_to_num(measure, nan=0.0, posinf=0.0, neginf=0.0)
        measures.append(np.concatenate([values, np.isfinite(measure).astype(np.float32)]))
        grades.append(float("nan") if bag.grade is None else float(bag.grade))
        groups.append(int(bag.group))

        for tok, cached in picked:
            if tok.tile_name not in _REGION_INDEX:
                raise ValueError(f"collate: {tok.tile_name!r} is not a GraderNet region")
            chunks = list(zip(cached.photo, cached.ref))
            if rng is not None:
                chunks = [chunks[i] for i in _subset(len(chunks), int(max_chunks), rng)]
            if not chunks:
                continue
            is_slab = str(tok.holder) == _SLAB
            token_index = len(token_bag)
            for photo_img, ref_img in chunks:
                if rng is not None and cfg.holder_aug:
                    photo_img = holder_augment(photo_img, is_slab, rng)
                photos.append(_dino_input(photo_img))
                refs.append(_dino_input(ref_img))
                img_token.append(token_index)
            token_bag.append(bag_index)
            region.append(_REGION_INDEX[tok.tile_name])
            side.append(_SIDE_INDEX.get(str(tok.side), _SIDE_INDEX["back"]))
            quality.append([*tok.quality, float(cached.ref_aligned)])
            ref_available.append(float(cached.ref_available))
            slab.append(1.0 if is_slab else 0.0)

    if not photos:
        return _empty_batch()
    return {
        "photo": torch.from_numpy(np.stack(photos).astype(np.float32)),
        "ref": torch.from_numpy(np.stack(refs).astype(np.float32)),
        "img_token": torch.tensor(img_token, dtype=torch.long),
        "token_bag": torch.tensor(token_bag, dtype=torch.long),
        "region": torch.tensor(region, dtype=torch.long),
        "side": torch.tensor(side, dtype=torch.long),
        "quality": torch.tensor(np.asarray(quality, dtype=np.float32)),
        "ref_available": torch.tensor(ref_available, dtype=torch.float32),
        "measure": torch.from_numpy(np.stack(measures).astype(np.float32)),
        "grades": torch.tensor(grades, dtype=torch.float32),
        "slab": torch.tensor(slab, dtype=torch.float32),
        "groups": groups,
    }


def holder_mix(bag: Bag) -> str:
    """``"slab"`` / ``"raw"`` / ``"mixed"``, from the bag's token holders."""
    holders = {str(tok.holder) for tok in bag.tokens}
    if holders and holders == {_SLAB}:
        return "slab"
    if holders and _SLAB not in holders:
        return "raw"
    return "mixed"


def _moved(batch: dict, device: str) -> dict:
    """The batch's tensors on ``device`` (its ``groups`` list stays where it is)."""
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


# ------------------------------------------------------------------ freezing


def _set_backbone_policy(net: GraderNet, cfg: GraderNetConfig, trainable: bool) -> int:
    """Re-apply the freezing rule to ``net``'s backbone; return the trainable tensor count.

    ``train_one`` is the single authority: the stages come from ``cfg`` here, whatever
    ``GraderNet.__init__`` or the caller's ``backbone_factory`` left behind. The
    wrapper's ``trainable`` flag follows the parameters, so ``HfBackbone.train`` cannot
    re-enable a backbone this rule froze.
    """
    stages = cfg.trainable_stages if (trainable and cfg.finetune) else ()
    count = set_trainable_stages(net.backbone, stages)
    net.n_trainable_stage_tensors = count
    if hasattr(net.backbone, "trainable"):
        net.backbone.trainable = bool(count)
    return count


def _log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log likelihood of the true grade; NaN when there is nothing to score."""
    probs = np.asarray(probs, dtype=np.float64).reshape(-1, N_GRADES)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(y) == 0 or probs.shape[0] == 0:
        return float("nan")
    index = np.clip(np.round(y - GRADE_MIN).astype(int), 0, N_GRADES - 1)
    picked = np.clip(probs[np.arange(len(y)), index], 1e-12, 1.0)
    return float(-np.mean(np.log(picked)))


def _split_attention(attention: np.ndarray, token_bag: np.ndarray, n_bags: int) -> list[np.ndarray]:
    """One array of token attention per bag."""
    return [np.asarray(attention[token_bag == index]) for index in range(n_bags)]


def _predict_net(
    net: GraderNet, bags: list[Bag], cache: TokenCache, cfg: GraderNetConfig, device: str
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Evaluate ``net`` on ``bags``: probs, per-bag attention, and the scored group ids."""
    batch = collate(bags, cache, cfg, None)
    if not batch["groups"]:
        return np.zeros((0, N_GRADES), dtype=np.float32), [], []
    net.eval()
    with torch.no_grad():
        out = net(_moved(batch, device))
    probs = corn_probs(out["logits"]).detach().cpu().numpy().astype(np.float32)
    attention = _split_attention(
        out["attention"].detach().cpu().numpy(), batch["token_bag"].numpy(), len(batch["groups"])
    )
    return probs, attention, list(batch["groups"])


def predict_scored(
    state_dict: dict,
    bags: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    device: str | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Probs, per-bag attention and the ``group`` ids of the bags actually scored.

    ``collate`` leaves out bags with no cached token, so the returned ``groups`` are the
    scored bags in ``probs``' row order. Callers that pair predictions with bags must
    use them: indexing ``probs`` by the caller's bag position misassigns every bag after
    a skipped one.
    """
    device = device or select_device()
    net = GraderNet(backbone_factory(), cfg, len(MEASURE_KEEP)).to(device)
    net.load_state_dict(state_dict)
    return _predict_net(net, bags, cache, cfg, device)


def predict(
    state_dict: dict,
    bags: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    device: str | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Probs ``[n, 3]`` and per-bag attention for ``bags`` under a saved state dict.

    Evaluation takes every cached token and chunk and never augments; bags with no
    cached token are left out (``predict_scored`` returns which groups were scored).
    """
    probs, attention, _ = predict_scored(state_dict, bags, cache, cfg, backbone_factory, device)
    return probs, attention


# ------------------------------------------------------------------ training


@dataclass
class TrainResult:
    """One ``train_one`` run: the best epoch's weights, history and validation output.

    ``state_dict`` holds CPU tensors of the early-stopped (best inner-fold log loss)
    epoch. ``val_probs``/``val_groups`` are that epoch's predictions on the inner fold,
    in ``val``'s order, and are what β is tuned on.
    """

    state_dict: dict
    best_epoch: int
    history: list[dict]
    val_probs: np.ndarray
    val_groups: list[int]


def _cpu_state(net: nn.Module) -> dict:
    """A device-independent copy of ``net``'s weights."""
    return {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}


def _sample_unlabelled(pool: list[Bag], count: int, rng: np.random.Generator) -> list[Bag]:
    """One unlabelled bag per labelled bag of the step (sampled with replacement)."""
    if not pool or count <= 0:
        return []
    index = rng.integers(0, len(pool), size=int(count))
    return [pool[int(i)] for i in index]


def train_one(
    train: list[Bag],
    val: list[Bag],
    unlabelled: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    *,
    seed: int,
    max_epochs: int = 40,
    patience: int = 5,
    bags_per_step: int = 8,
    lr: float = 3e-4,
    backbone_lr_mult: float = 0.1,
    warmup_epochs: int = 1,
    device: str | None = None,
) -> TrainResult:
    """Train one fold/seed, early-stopping on the inner fold's log loss.

    The backbone is frozen (rates included) for ``warmup_epochs`` epochs and then
    fine-tuned at ``lr * backbone_lr_mult`` when ``cfg.finetune``, through
    ``set_trainable_stages`` only -- a frozen backbone is additionally held in eval so
    its BatchNorm statistics cannot drift. The grade loss sees labelled bags only;
    ``unlabelled`` bags ride along for the holder adversary alone, one per labelled bag
    per step, with λ ramping linearly from 0 to ``cfg.adv_lambda_max`` over the first
    half of ``max_epochs``. ``patience >= max_epochs`` disables early stopping (the refit).
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))
    device = device or select_device()

    net = GraderNet(backbone_factory(), cfg, len(MEASURE_KEEP)).to(device)
    backbone_ids = {id(parameter) for parameter in net.backbone.parameters()}
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in net.backbone.parameters()],
                "lr": float(lr) * float(backbone_lr_mult),
            },
            {"params": [p for p in net.parameters() if id(p) not in backbone_ids], "lr": float(lr)},
        ],
        lr=float(lr),
        weight_decay=1e-4,
    )

    labelled = [bag for bag in train if bag.grade is not None]
    pool = list(unlabelled) if cfg.use_adversary else []
    weights = class_weights(
        np.asarray([bag.grade for bag in labelled], dtype=np.float64)
    ).to(device)
    half = max(1, int(max_epochs) // 2)

    history: list[dict] = []
    best_state: dict | None = None
    best_loss = float("inf")
    best_epoch = -1
    stale = 0
    for epoch in range(int(max_epochs)):
        frozen = not (cfg.finetune and epoch >= int(warmup_epochs))
        trainable_tensors = _set_backbone_policy(net, cfg, trainable=not frozen)
        net.train()
        if trainable_tensors == 0:
            net.backbone.eval()  # nothing to train: a frozen backbone must not drift its BatchNorm
        lam = float(cfg.adv_lambda_max) * min(1.0, epoch / half) if cfg.use_adversary else 0.0

        losses: list[float] = []
        order = rng.permutation(len(labelled))
        for start in range(0, len(order), int(bags_per_step)):
            step = [labelled[int(i)] for i in order[start:start + int(bags_per_step)]]
            batch = collate([*step, *_sample_unlabelled(pool, len(step), rng)], cache, cfg, rng)
            if not batch["groups"]:
                continue
            batch = _moved(batch, device)
            optimizer.zero_grad()
            out = net(batch, adv_lambda=lam)
            grades = batch["grades"]
            graded = torch.isfinite(grades)
            if not bool(graded.any()):
                continue
            loss = corn_loss(out["logits"][graded], grades[graded], weights)
            if lam > 0 and "adv_logit" in out:
                loss = loss + lam * F.binary_cross_entropy_with_logits(
                    out["adv_logit"], batch["slab"]
                )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))

        val_probs, _, val_groups = _predict_net(net, val, cache, cfg, device)
        grade_of = {bag.group: float(bag.grade) for bag in val if bag.grade is not None}
        val_y = np.asarray([grade_of[g] for g in val_groups], dtype=np.float64)
        val_loss = _log_loss(val_probs, val_y)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_loss": val_loss,
                "adv_lambda": lam,
                "backbone_trainable": trainable_tensors,
            }
        )

        improved = np.isfinite(val_loss) and val_loss < best_loss - 1e-9
        if improved:
            best_state, best_loss, best_epoch, stale = _cpu_state(net), val_loss, epoch, 0
        else:
            stale += 1
            if stale >= int(patience):
                break

    if best_state is None:  # no inner fold to stop on (the refit): keep the last epoch
        best_state, best_epoch = _cpu_state(net), len(history) - 1
    net.load_state_dict(best_state)
    val_probs, _, val_groups = _predict_net(net, val, cache, cfg, device)
    return TrainResult(
        state_dict=best_state,
        best_epoch=int(max(best_epoch, 0)),
        history=history,
        val_probs=val_probs,
        val_groups=list(val_groups),
    )


# ------------------------------------------------------------------ decision bias


def tune_bias(
    probs: np.ndarray,
    y: np.ndarray,
    guard: float = BALANCE_GUARD,
    step: float = 0.02,
    span: float = 0.6,
) -> np.ndarray:
    """β = (β8, 0, β10) maximising exact ``argmax(probs + β)`` subject to the guard.

    The grid is ``[-span, span]`` in steps of ``step`` on both free coordinates (β9 is
    the reference and stays 0). Among grid points with balanced ≥ ``guard`` the one
    with the highest exact accuracy wins; if none meets the guard, the one with the
    highest balanced accuracy wins. Ties go to the smallest ‖β‖.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    offsets = np.arange(-span, span + step / 2.0, step)
    if len(y) == 0 or probs.size == 0:
        return np.zeros(3, dtype=np.float64)
    best_rank: tuple | None = None
    best_beta = np.zeros(3, dtype=np.float64)
    for beta8 in offsets:
        for beta10 in offsets:
            beta = np.array([beta8, 0.0, beta10])
            metrics = exact_metrics(y, GRADES[np.argmax(probs + beta, axis=1)])
            exact = float(metrics["exact"])
            balanced = float(metrics["balanced"])
            if balanced >= float(guard):
                rank = (1, exact, balanced, -(beta8 * beta8 + beta10 * beta10))
            else:
                rank = (0, balanced, exact, -(beta8 * beta8 + beta10 * beta10))
            if best_rank is None or rank > best_rank:
                best_rank, best_beta = rank, beta
    return best_beta


# ------------------------------------------------------------------ cross validation


def _reject_foldless_bags(bags: list[Bag]) -> None:
    """Raise on a labelled bag with no fold, naming it: it would escape every split.

    A ``train_only`` bag is *meant* to have ``fold = None`` (it joins every training
    split and is never scored), so only ``not train_only`` bags are a manifest gap.
    """
    stray = [bag for bag in bags if not bag.train_only and bag.fold is None]
    if not stray:
        return
    named = ", ".join(f"group {bag.group} ({bag.card_id or 'no card id'})" for bag in stray)
    raise ValueError(
        "gn_train: labelled bags with no fold would escape every sv01 fold: " + named
    )


def _oof_rows(
    bags: list[Bag],
    probs: np.ndarray,
    beta: np.ndarray,
    fold: int,
    split: str,
    scored_groups: list[int] | None = None,
) -> list[dict]:
    """The out-of-fold rows of one fold and split (``test`` or ``train_seen``).

    ``probs`` has one row per entry of ``scored_groups`` (default: every bag). Bags left
    out of ``scored_groups`` -- no cached token, so never scored -- get no row; rows are
    matched to bags by group, never by list position.
    """
    probs = np.asarray(probs, dtype=np.float64)
    groups = [int(bag.group) for bag in bags] if scored_groups is None else list(scored_groups)
    if len(groups) != len(probs):
        raise ValueError(
            f"gn_train: {len(probs)} probability rows but {len(groups)} scored groups; "
            "oof rows would be misassigned"
        )
    preds = GRADES[np.argmax(probs + np.asarray(beta), axis=1)] if len(probs) else np.zeros(0)
    position = {int(group): index for index, group in enumerate(groups)}
    rows: list[dict] = []
    for bag in bags:
        index = position.get(int(bag.group))
        if index is None:
            continue
        rows.append(
            {
                "group": int(bag.group),
                "fold": int(bag.fold) if bag.fold is not None else int(fold),
                "grade": float(bag.grade) if bag.grade is not None else float("nan"),
                "p8": float(probs[index, 0]),
                "p9": float(probs[index, 1]),
                "p10": float(probs[index, 2]),
                "pred": float(preds[index]),
                "beta8": float(beta[0]),
                "beta10": float(beta[2]),
                "split": split,
                "holder_mix": holder_mix(bag),
            }
        )
    return rows


def _save_state(state_dict: dict, path: Path) -> None:
    """Save a state dict (or any plain dict) for a fold/seed checkpoint."""
    torch.save(
        {key: (value.detach().cpu() if torch.is_tensor(value) else value)
         for key, value in state_dict.items()},
        path,
    )


def run_cv(
    bags: list[Bag],
    unlabelled: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    seeds: tuple[int, ...],
    out_dir: Path,
    **train_kw,
) -> pd.DataFrame:
    """Run the 5 outer folds with inner-fold validation; write and return the oof frame.

    For each outer fold *f*: train on every bag whose ``fold`` is neither *f* nor
    ``(f+1) % 5`` plus all ``train_only`` bags, validate on fold ``(f+1) % 5``, test on
    fold *f*. Each seed is trained separately, the seeds' test probs are averaged into
    the fold's ensemble, and β is tuned on the seed-averaged inner-fold probs. The fold's
    own labelled training bags are scored too (``split = "train_seen"``) for the
    seen-vs-unseen gap. Also scores each test bag's raw view (non-slab tokens only,
    via ``raw_view``) with the same fold models and β, for the raw-card metric.
    Writes ``oof.parquet``, ``oof_raw.parquet``, ``folds/f{f}_s{seed}.pt`` and
    ``history.json``; bags with no non-slab token are recorded under
    ``history.json["skipped"]["f{f}"]["raw"]`` and never scored as raw.
    """
    _reject_foldless_bags(bags)
    out_dir = Path(out_dir)
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    seed_values = tuple(int(seed) for seed in seeds)
    device = train_kw.get("device")

    rows: list[dict] = []
    raw_rows: list[dict] = []
    history: dict[str, dict] = {}
    betas: dict[str, list[float]] = {}
    skipped: dict[str, dict[str, list[int]]] = {}
    for fold in range(N_FOLDS):
        inner = (fold + 1) % N_FOLDS
        test = [bag for bag in bags if not bag.train_only and bag.fold == fold]
        val = [bag for bag in bags if not bag.train_only and bag.fold == inner]
        train = [bag for bag in bags if bag.train_only or bag.fold not in (fold, inner)]
        # The seen-vs-unseen gap is an sv01 number: ``train_only`` bags join the fit but
        # are never scored, so they get no oof row.
        seen = [bag for bag in train if bag.grade is not None and not bag.train_only]
        # Raw-card scoring re-predicts each test bag with only its non-slab tokens
        # (spec §4.4). A bag with no non-slab token has no raw view and is excluded
        # and counted below, never scored as raw.
        raw_test = [view for view in (raw_view(bag) for bag in test) if view is not None]

        test_probs: list[np.ndarray] = []
        seen_probs: list[np.ndarray] = []
        raw_probs: list[np.ndarray] = []
        val_probs: list[np.ndarray] = []
        val_groups: list[int] | None = None
        test_scored: list[int] | None = None
        seen_scored: list[int] | None = None
        raw_scored: list[int] | None = None
        for seed in seed_values:
            result = train_one(
                train, val, unlabelled, cache, cfg, backbone_factory, seed=seed, **train_kw
            )
            _save_state(result.state_dict, folds_dir / f"f{fold}_s{seed}.pt")
            history[f"f{fold}_s{seed}"] = {
                "best_epoch": int(result.best_epoch),
                "history": result.history,
            }
            if val_groups is None:
                val_groups = list(result.val_groups)
            elif list(result.val_groups) != val_groups:
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the validation bags")
            probs, _, scored = predict_scored(
                result.state_dict, test, cache, cfg, backbone_factory, device
            )
            test_probs.append(probs)
            seen_pred, _, seen_here = predict_scored(
                result.state_dict, seen, cache, cfg, backbone_factory, device
            )
            seen_probs.append(seen_pred)
            if test_scored is None:
                test_scored = scored
            elif list(scored) != list(test_scored):
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the scored test bags")
            if seen_scored is None:
                seen_scored = seen_here
            elif list(seen_here) != list(seen_scored):
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the scored seen bags")
            if raw_test:
                raw_pred, _, raw_here = predict_scored(
                    result.state_dict, raw_test, cache, cfg, backbone_factory, device
                )
                raw_probs.append(raw_pred)
                if raw_scored is None:
                    raw_scored = raw_here
                elif list(raw_here) != list(raw_scored):
                    raise ValueError(f"run_cv: fold {fold} seeds disagree on the scored raw bags")
            val_probs.append(np.asarray(result.val_probs))

        grade_of = {bag.group: float(bag.grade) for bag in val}
        beta = tune_bias(
            np.mean(val_probs, axis=0),
            np.asarray([grade_of[g] for g in (val_groups or [])], dtype=np.float64),
        )
        betas[f"f{fold}"] = [float(value) for value in beta]
        rows.extend(
            _oof_rows(test, np.mean(test_probs, axis=0), beta, fold, "test", test_scored)
        )
        rows.extend(
            _oof_rows(seen, np.mean(seen_probs, axis=0), beta, fold, "train_seen", seen_scored)
        )
        if raw_test and raw_scored:
            raw_rows.extend(
                _oof_rows(raw_test, np.mean(raw_probs, axis=0), beta, fold, "test", raw_scored)
            )
        skipped[f"f{fold}"] = {
            "test": [b.group for b in test if b.group not in set(test_scored or [])],
            "train_seen": [b.group for b in seen if b.group not in set(seen_scored or [])],
            "raw": [b.group for b in test if raw_view(b) is None],
        }

    oof = pd.DataFrame(rows)
    oof.to_parquet(out_dir / "oof.parquet", index=False)
    pd.DataFrame(raw_rows).to_parquet(out_dir / "oof_raw.parquet", index=False)
    (out_dir / "history.json").write_text(
        json.dumps(
            {"seeds": list(seed_values), "folds": history, "betas": betas, "skipped": skipped},
            indent=2,
        )
    )
    return oof


# ------------------------------------------------------------------ refit


def _variant_name(cfg: GraderNetConfig) -> str:
    """The ablation letter of ``cfg`` (``"A"``-``"F"``), or ``"custom"``."""
    for name, candidate in VARIANTS.items():
        if candidate == cfg:
            return name
    return "custom"


def _backbone_name(backbone_factory: Callable[[], nn.Module], explicit: str | None = None) -> str:
    """A readable name for the bundle's ``backbone`` field.

    ``explicit`` is what the caller knows it built (the CLI's model name or ``"tiny"``)
    and wins: a ``lambda: hf_backbone(model_name, ...)`` has ``__name__ == "<lambda>"``, so
    it cannot describe itself.
    """
    if explicit:
        return str(explicit)
    if backbone_factory is not None and getattr(backbone_factory, "__name__", "") == "TinyBackbone":
        return "tiny"
    name = str(getattr(backbone_factory, "__name__", "") or "")
    return name if name and not name.startswith("<") else "custom"


def _mean_beta(per_fold: np.ndarray) -> np.ndarray:
    """The bundle's β: the mean of the folds' β, with β9 held at its reference 0."""
    per_fold = np.asarray(per_fold, dtype=np.float64).reshape(-1, 3)
    return np.array([float(per_fold[:, 0].mean()), 0.0, float(per_fold[:, 2].mean())])


def _betas_from_history(path: Path) -> np.ndarray | None:
    """The per-fold β ``run_cv`` recorded in ``history.json``, averaged; ``None`` if absent."""
    if not path.exists():
        return None
    betas = json.loads(path.read_text()).get("betas")
    if not betas:
        return None
    return _mean_beta([betas[fold] for fold in sorted(betas)])


def _betas_from_oof(path: Path) -> np.ndarray | None:
    """The per-fold β averaged from an ``oof.parquet``'s ``test`` rows; ``None`` if absent.

    The ``fold`` column is overloaded: ``test`` rows carry the outer fold that scored
    them, but ``train_seen`` rows carry the bag's *own* fold and repeat a different
    fold's β. Only ``test`` rows name a fold's β, so keep those before deduplicating.
    """
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    if not {"fold", "beta8", "beta10"} <= set(frame.columns):
        return None
    if "split" in frame.columns:
        frame = frame[frame["split"] == "test"]
    per_fold = frame.drop_duplicates("fold")
    if per_fold.empty:
        return None
    return _mean_beta(
        np.column_stack(
            [
                per_fold["beta8"].to_numpy(dtype=np.float64),
                np.zeros(len(per_fold)),
                per_fold["beta10"].to_numpy(dtype=np.float64),
            ]
        )
    )


def _fold_betas(out_dir: Path) -> np.ndarray:
    """The mean of the CV folds' β (per fold, then averaged), or zeros when there is no CV.

    ``refit_final`` looks next to and inside its own output for a CV run; ``history.json``
    is authoritative (it holds the exact tuned β per fold) and the oof frame is the
    fallback.
    """
    searched = (out_dir, out_dir / "cv", out_dir.parent)
    for name, finder in (
        ("history.json", _betas_from_history),
        ("oof.parquet", _betas_from_oof),
    ):
        for directory in searched:
            beta = finder(directory / name)
            if beta is not None:
                return beta
    return np.zeros(3, dtype=np.float64)


def refit_final(
    bags: list[Bag],
    unlabelled: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    epochs: int,
    seed: int,
    out_dir: Path,
    *,
    seeds: tuple[int, ...] | None = None,
    beta: np.ndarray | None = None,
    backbone_name: str | None = None,
) -> Path:
    """The "6th model": train on every sv01 fold plus ``train_only`` for ``epochs``.

    No inner fold, no early stopping (``patience`` is set past the last epoch, so the
    final epoch's weights are the bundle). Writes ``final.pt`` and ``config.json`` (the
    config, variant, epochs, backbone, seeds, creation time and β -- the mean of the CV
    folds' β, found next to ``out_dir`` unless given). ``backbone_name`` lets the caller
    name a backbone whose factory is a ``lambda`` (the CLI's model name or ``"tiny"``);
    without it the factory's own name is used, ``"tiny"`` for ``TinyBackbone``.
    Returns ``out_dir``.
    """
    _reject_foldless_bags(bags)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = [bag for bag in bags if bag.grade is not None]
    result = train_one(
        train, [], unlabelled, cache, cfg, backbone_factory,
        seed=int(seed), max_epochs=int(epochs), patience=max(1, int(epochs)),
    )
    _save_state(result.state_dict, out_dir / "final.pt")
    fold_beta = _fold_betas(out_dir) if beta is None else np.asarray(beta, dtype=np.float64)
    config = {
        "cfg": asdict(cfg),
        "variant": _variant_name(cfg),
        "epochs": int(epochs),
        "backbone": _backbone_name(backbone_factory, backbone_name),
        "seeds": [int(value) for value in (seeds if seeds is not None else (seed,))],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "beta": [float(value) for value in fold_beta],
        "trained_epochs": int(result.best_epoch) + 1,
        "train_groups": sorted(int(bag.group) for bag in train),
        "history": result.history,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    return out_dir
