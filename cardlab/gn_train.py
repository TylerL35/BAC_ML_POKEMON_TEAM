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
import os
import shutil
import tempfile
import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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

#: Bags per inference forward pass. Scoring collates one chunk at a time so a test
#: fold's batches stay bounded and fit beside a training job. Measured on an A40:
#: 256 bags asked for 22.14 GiB of activations (the epoch-boundary validation OOM),
#: i.e. ~86 MB per bag; 32 bags is ~2.8 GiB, a wide margin under the ~15 GiB free
#: beside a resident model + optimiser. The bound must stay well under ~150 bags on a
#: 44.4 GiB card that already holds a training job. It changes no result beyond 1
#: float32 ulp; see ``_predict_net``.
PREDICT_CHUNK = 32

__all__ = [
    "TrainResult",
    "amp_plan",
    "collate",
    "holder_mix",
    "merge_shards",
    "predict",
    "prefetch_step",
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


class _StepImages(Dataset):
    """One training step's cached token images, as a ``DataLoader`` worker sees them.

    An item is one ``(photo_id, tile_name)`` key: the worker reads that token's npz
    through ``TokenCache`` and returns ``(pid, index, images)``. It is deliberately pure
    -- no sampling, no augmentation, no rng -- so the parent's random stream cannot
    depend on which worker ran first. The pid rides along so a caller can see the
    decode really happened off the main thread.
    """

    def __init__(self, keys: list[tuple[str, str]], cache: TokenCache):
        self.keys = list(keys)
        self.cache = cache

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int) -> tuple[int, int, TokenImages | None]:
        photo_id, tile_name = self.keys[int(index)]
        return os.getpid(), int(index), self.cache.get(photo_id, tile_name)


class _Prefetched:
    """A ``TokenCache``-shaped view of one step's already-decoded images.

    ``collate`` only asks its cache for ``get(photo_id, tile_name)``; this answers from
    the images a worker decoded. A key that was not prefetched is a bug, not a thin
    cache, so it raises ``KeyError`` instead of silently reading from disk.
    """

    def __init__(self, images: dict[tuple[str, str], TokenImages | None]):
        self.images = images

    def get(self, photo_id: str, tile_name: str) -> TokenImages | None:
        return self.images[(str(photo_id), str(tile_name))]


def _step_keys(bags: list[Bag]) -> list[tuple[str, str]]:
    """The distinct ``(photo_id, tile_name)`` keys the step's bags read, in bag order."""
    seen: set[tuple[str, str]] = set()
    keys: list[tuple[str, str]] = []
    for bag in bags:
        for tok in bag.tokens:
            key = (str(tok.photo_id), str(tok.tile_name))
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def prefetch_step(
    keys: list[tuple[str, str]], cache: TokenCache, load_workers: int
) -> tuple[dict[tuple[str, str], TokenImages | None], set[int]]:
    """Decode ``keys``' cached images on ``load_workers`` workers; ``(by key, pids seen)``.

    Each worker reads its own npz through ``TokenCache``, so the per-token re-read and
    JPEG decode that dominate a training step leave the main thread. The parent gets the
    items back in key order, so the batch it assembles is the sequential one.
    """
    workers = int(load_workers)
    if workers < 1:
        raise ValueError(f"prefetch_step: load_workers must be >= 1, got {load_workers}")
    loader = DataLoader(
        _StepImages(keys, cache),
        batch_size=None,
        num_workers=workers,
        # A private generator: DataLoader draws its per-iteration seed from the generator
        # it is given, and the parent's torch stream must not move (Dropout reads it).
        generator=torch.Generator().manual_seed(0),
    )
    images: dict[tuple[str, str], TokenImages | None] = {}
    pids: set[int] = set()
    for pid, index, image in loader:
        images[keys[int(index)]] = image
        pids.add(int(pid))
    return images, pids


def _collate_step(
    bags: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    rng: np.random.Generator,
    load_workers: int,
) -> dict:
    """``collate`` one training step, reading its images on ``load_workers`` workers.

    The workers only read and decode; every random decision -- which tokens, which
    chunks, the holder augmentation -- stays here, in the parent, in the sequential
    order. That is what keeps the batch (and the loss) identical to ``load_workers=0``,
    which is today's path: the cache read straight from the main thread.
    """
    workers = int(load_workers)
    if workers <= 0:
        return collate(bags, cache, cfg, rng)
    images, _ = prefetch_step(_step_keys(bags), cache, workers)
    return collate(bags, _Prefetched(images), cfg, rng)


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
    net: GraderNet,
    bags: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    device: str,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Evaluate ``net`` on ``bags``: probs, per-bag attention, and the scored group ids.

    ``chunk_size=None`` means ``PREDICT_CHUNK`` read *now*, not when this module was
    imported, so a runtime ``--predict-chunk``/monkeypatch takes effect; an explicit
    value always wins. ``bags`` is scored in consecutive chunks of ``chunk_size`` bags, each collated and
    forwarded on its own, so the largest tensors a forward pass ever builds are bounded
    by ``chunk_size`` instead of by the whole fold. A test split's ~thousands of bags
    used to be one batch: the collate alone asked for 22 GiB and OOM'd a 44.4 GiB A40.

    The result is the single-batch result: ``net.eval()`` pins BatchNorm to its running
    statistics and turns dropout off, and every op works per token/bag with no cross-bag
    reduction, so no bag's row can depend on its neighbours. The attention arrays and
    ``groups`` are bit-identical; ``probs`` can move by 1 float32 ulp because conv/GEMM
    pick their blocking from the batch size and so sum in a different order. ``probs``
    keeps the bags' order, the attention arrays are split per chunk with
    ``_split_attention`` (a bag never straddles two chunks) and are concatenated in the
    same order, and ``groups`` names the scored bags in that order -- bags without a
    cached token are still skipped. Each chunk's tensors are dropped before the next one
    is built, so nothing accumulates on the GPU.
    """
    chunk_size = PREDICT_CHUNK if chunk_size is None else int(chunk_size)
    if int(chunk_size) < 1:
        raise ValueError(f"_predict_net: chunk_size must be >= 1, got {chunk_size}")
    net.eval()
    probs: list[np.ndarray] = []
    attention: list[np.ndarray] = []
    groups: list[int] = []
    with torch.no_grad():
        for start in range(0, len(bags), int(chunk_size)):
            batch = collate(bags[start:start + int(chunk_size)], cache, cfg, None)
            if not batch["groups"]:
                continue
            out = net(_moved(batch, device))
            probs.append(
                corn_probs(out["logits"]).detach().cpu().numpy().astype(np.float32)
            )
            attention.extend(
                _split_attention(
                    out["attention"].detach().cpu().numpy(),
                    batch["token_bag"].numpy(),
                    len(batch["groups"]),
                )
            )
            groups.extend(int(group) for group in batch["groups"])
            # Free this chunk before the next collate allocates: nothing may accumulate.
            del batch, out
    if not probs:
        return np.zeros((0, N_GRADES), dtype=np.float32), [], []
    return np.concatenate(probs, axis=0), attention, groups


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
    #: the resume checkpoint this run loaded (``None`` for a fresh run) and the absolute
    #: epoch it started at, so the caller can record "resumed_from"/"start_epoch".
    resumed_from: str | None = None
    start_epoch: int = 0
    #: ``True`` when the returned weights are the resumed source's, not an epoch this run
    #: trained: no resumed epoch beat the source on the inner-fold validation loss.
    best_from_source: bool = False


def _cpu_state(net: nn.Module) -> dict:
    """A device-independent copy of ``net``'s weights."""
    return {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}


def _sample_unlabelled(pool: list[Bag], count: int, rng: np.random.Generator) -> list[Bag]:
    """One unlabelled bag per labelled bag of the step (sampled with replacement)."""
    if not pool or count <= 0:
        return []
    index = rng.integers(0, len(pool), size=int(count))
    return [pool[int(i)] for i in index]


def amp_plan(device: str, amp: bool) -> tuple[bool, torch.dtype | None, bool]:
    """The mixed-precision plan for ``train_one``: ``(enabled, dtype, needs_scaler)``.

    ``amp`` is CUDA-only. Off CUDA (or with ``amp=False``) it returns
    ``(False, None, False)``, so ``train_one`` uses a plain ``nullcontext`` and the CPU
    path is bit-identical to today. On CUDA it prefers **bfloat16** -- the A40 (Ampere)
    and every later card keep a full fp32 dynamic range in bf16, so no gradient scaler is
    needed -- and falls back to fp16 with a GradScaler on pre-Ampere hardware. The dtype
    is chosen by the device's bf16 support, never by a CUDA version or a hard-coded path.
    """
    if not (bool(amp) and str(device).startswith("cuda")):
        return False, None, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@dataclass
class ResumeSource:
    """What a ``resume_from`` gave the trainer.

    ``weights`` is what training continues from; ``best_state``/``best_loss``/
    ``best_epoch`` are the best-so-far weights the checkpoint recorded (absolute epoch),
    or ``None`` for a legacy bare ``state_dict`` that carries no metadata.
    """

    weights: dict
    start_epoch: int
    origin: str
    best_state: dict | None = None
    best_loss: float | None = None
    best_epoch: int | None = None


def _resume_state(source: Path | dict | None, resume_epoch: int) -> ResumeSource | None:
    """The weights to load, the absolute epoch to start at, where they came from and, when
    the checkpoint carries them, its best-so-far weights.

    ``source`` is a checkpoint as :func:`_write_epoch_checkpoint` writes it, a path to
    one, or a bare state dict (or a path to one). A checkpoint's ``epoch`` is the last
    epoch that finished, so training continues at ``epoch + 1``; a bare state dict has no
    metadata, so ``resume_epoch`` -- the number of epochs its run had already completed
    -- is the start.
    """
    if source is None:
        return None
    if isinstance(source, dict):
        payload, origin = source, str(source.get("resumed_from") or "checkpoint")
    else:
        payload, origin = torch.load(Path(source), map_location="cpu"), str(source)
    if isinstance(payload, dict) and "state_dict" in payload and "epoch" in payload:
        best_state = payload.get("best_state")
        best_loss = payload.get("best_loss")
        best_epoch = payload.get("best_epoch")
        return ResumeSource(
            weights=payload["state_dict"],
            start_epoch=int(payload["epoch"]) + 1,
            origin=str(payload.get("resumed_from") or origin),
            best_state=best_state if isinstance(best_state, dict) else None,
            best_loss=None if best_loss is None else float(best_loss),
            best_epoch=None if best_epoch is None else int(best_epoch),
        )
    return ResumeSource(weights=payload, start_epoch=int(resume_epoch), origin=origin)


def _save_weights_atomic(state_dict: dict, path: Path) -> None:
    """Write a weights-only state dict (CPU tensors) to ``path``, atomically.

    The dict is written to a temp file in the same directory and then ``os.replace``d
    over ``path``, so a reader (or a killed run) never sees a half-written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    try:
        with handle:
            torch.save({key: value.detach().cpu() for key, value in state_dict.items()}, handle)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def _kept_epoch_path(checkpoint: Path, epoch: int, directory: Path) -> Path:
    """``final.epoch.pt`` + epoch 7 -> ``final.e07.pt`` inside ``directory``.

    The kept copy drops the ``.epoch`` marker of the resume checkpoint's name, so the
    per-epoch files sort next to it and cannot be mistaken for a resume checkpoint.
    """
    marker = ".epoch"
    name = Path(checkpoint).name
    stem, found, _suffix = name.partition(marker)
    if not found:  # not the resume checkpoint's name: just drop the suffix
        stem = name.rsplit(".", 1)[0]
    return Path(directory) / f"{stem}.e{int(epoch):02d}.pt"


def _on_cuda(device: str) -> bool:
    """True only when CUDA is usable and the run's device really is a CUDA one."""
    return torch.cuda.is_available() and torch.device(device).type == "cuda"


def _free_cuda_cache(device: str) -> None:
    """Return the CUDA caching allocator's free blocks to the driver.

    A no-op off CUDA, so the CPU and MPS paths are untouched; CUDA is where training
    grows to tens of GiB and the epoch-end validation needs the headroom back.
    """
    if _on_cuda(device):
        torch.cuda.empty_cache()


def _is_out_of_memory(exc: BaseException) -> bool:
    """True for a CUDA OOM in either spelling: the class, or the ``RuntimeError`` text.

    ``torch.cuda.OutOfMemoryError`` is a ``RuntimeError`` subclass, and older torch (and
    some CPU-side allocators) report the same failure as a plain ``RuntimeError`` whose
    message says "out of memory".
    """
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _write_epoch_checkpoint(
    path: Path,
    net: nn.Module,
    best_state: dict | None,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_epoch: int,
    best_loss: float,
    history: list[dict],
    keep_epoch_dir: Path | None = None,
) -> None:
    """Overwrite ``path`` with everything a resumed run needs after ``epoch``.

    ``best_state`` is ``None`` only before the first improvement (e.g. a resume whose
    ``max_epochs`` never runs an epoch); today's weights are then what the run returns.
    The file is overwritten every epoch, never accumulated. ``keep_epoch_dir`` also
    writes this epoch's weights **only** (CPU tensors, no optimizer, no history) into
    ``<dir>/<name>.e{epoch:02d}.pt`` -- one file per epoch, so no epoch is lost when the
    resume checkpoint is overwritten (see :func:`refit_final`).
    """
    current = _cpu_state(net)
    chosen_state = current if best_state is None else best_state
    chosen_epoch = int(epoch) if best_state is None else int(best_epoch)
    chosen_loss = float(best_loss) if best_state is not None else float("inf")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": current,
            "best_state": chosen_state,
            "optimizer": optimizer.state_dict(),
            "epoch": int(epoch),
            "best_epoch": chosen_epoch,
            "best_loss": chosen_loss,
            "history": history,
        },
        path,
    )
    if keep_epoch_dir is not None:
        # The epoch's *own* weights (not best-so-far): the point is to ship any epoch.
        _save_weights_atomic(current, _kept_epoch_path(path, epoch, keep_epoch_dir))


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
    amp: bool = False,
    load_workers: int = 0,
    checkpoint: Path | None = None,
    keep_epoch_dir: Path | None = None,
    resume_from: Path | dict | None = None,
    resume_epoch: int = 4,
) -> TrainResult:
    """Train one fold/seed, early-stopping on the inner fold's log loss.

    The backbone is frozen (rates included) for ``warmup_epochs`` epochs and then
    fine-tuned at ``lr * backbone_lr_mult`` when ``cfg.finetune``, through
    ``set_trainable_stages`` only -- a frozen backbone is additionally held in eval so
    its BatchNorm statistics cannot drift. The grade loss sees labelled bags only;
    ``unlabelled`` bags ride along for the holder adversary alone, one per labelled bag
    per step, with λ ramping linearly from 0 to ``cfg.adv_lambda_max`` over the first
    half of ``max_epochs``. ``patience >= max_epochs`` disables early stopping (the refit).

    ``amp`` enables torch mixed precision, on CUDA only (see :func:`amp_plan`): bf16
    on the A40/Ampere and later, fp16 with a GradScaler on pre-Ampere. Off CUDA the
    autocast context is a plain ``nullcontext``, so the CPU path is bit-identical to
    ``amp=False``.

    ``load_workers`` is how many ``DataLoader`` workers read and decode a step's cached
    token images (:func:`_collate_step`); the default 0 reads them from the main thread,
    which is the sequential trainer. Every random decision stays in this process either
    way, so the same seed trains the same model with any worker count.

    ``checkpoint`` is where to write (overwrite, every epoch) the full training state;
    ``None`` -- the default -- writes nothing and leaves today's behaviour untouched.
    ``keep_epoch_dir`` additionally keeps every epoch as a lean weights-only file next
    to it (see :func:`_write_epoch_checkpoint`); ``None`` writes none of those.
    ``resume_from`` is a checkpoint (or a bare state dict, as a dict or a path): its
    weights are loaded before the first step, the epoch counter starts at its
    ``epoch + 1`` (or at ``resume_epoch`` when it carries no metadata), the warm-up is
    skipped, λ is held at ``cfg.adv_lambda_max`` (the ramp counts as finished) and AdamW
    starts fresh -- recorded as ``"resumed": true`` on every history entry. The source is
    also a candidate for the returned weights: a checkpoint seeds the comparison from its
    recorded ``best_state``/``best_loss``/``best_epoch``, a legacy bare state dict is
    scored once on the inner-fold validation loss first, and ``best_from_source`` says
    whether the returned weights are the source's.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    rng = np.random.default_rng(int(seed))
    device = device or select_device()
    use_amp, amp_dtype, needs_scaler = amp_plan(device, amp)
    scaler = torch.cuda.amp.GradScaler() if needs_scaler else None
    amp_context = (
        torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()
    )

    net = GraderNet(backbone_factory(), cfg, len(MEASURE_KEEP)).to(device)
    resume = _resume_state(resume_from, resume_epoch)
    resumed = resume is not None
    start_epoch = 0 if resume is None else resume.start_epoch
    resumed_from = None if resume is None else resume.origin
    if resumed:
        net.load_state_dict(resume.weights)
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
    best_from_source = False
    stale = 0
    if resumed:
        # The source is a candidate for the returned weights: a resumed run must never
        # ship a model worse than the one it resumed from. A checkpoint seeds the
        # comparison from its recorded best; a legacy bare state dict carries no loss,
        # so score the loaded weights once on the same inner-fold loss the loop uses.
        seed_state, seed_loss, seed_epoch = (
            resume.best_state, resume.best_loss, resume.best_epoch
        )
        if seed_state is None or seed_loss is None or not np.isfinite(seed_loss):
            val_probs, _, val_groups = _predict_net(net, val, cache, cfg, device)
            grade_of = {bag.group: float(bag.grade) for bag in val if bag.grade is not None}
            val_y = np.asarray([grade_of[g] for g in val_groups], dtype=np.float64)
            seed_loss = _log_loss(val_probs, val_y)
            seed_state, seed_epoch = _cpu_state(net), int(start_epoch) - 1
        if seed_state is not None and np.isfinite(seed_loss):
            best_state, best_loss, best_epoch = seed_state, float(seed_loss), int(seed_epoch)
            best_from_source = True
    for epoch in range(int(start_epoch), int(max_epochs)):
        # A resumed run is past its warm-up whatever its absolute epoch says.
        frozen = not (cfg.finetune and (resumed or epoch >= int(warmup_epochs)))
        trainable_tensors = _set_backbone_policy(net, cfg, trainable=not frozen)
        net.train()
        if trainable_tensors == 0:
            net.backbone.eval()  # nothing to train: a frozen backbone must not drift its BatchNorm
        lam = float(cfg.adv_lambda_max) if cfg.use_adversary else 0.0
        if not resumed:  # a resumed run's ramp already finished: λ stays at its maximum
            lam *= min(1.0, epoch / half)

        losses: list[float] = []
        order = rng.permutation(len(labelled))
        for start in range(0, len(order), int(bags_per_step)):
            step = [labelled[int(i)] for i in order[start:start + int(bags_per_step)]]
            step_bags = [*step, *_sample_unlabelled(pool, len(step), rng)]
            batch = _collate_step(step_bags, cache, cfg, rng, load_workers)
            if not batch["groups"]:
                continue
            batch = _moved(batch, device)
            optimizer.zero_grad()
            with amp_context:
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
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach()))

        # Free what the last step held before the validation pass: a fold that has grown
        # to ~33 GiB resident has no headroom left otherwise. Off CUDA those tensors and
        # grads are tiny, so the CPU/MPS path keeps them exactly as it did before.
        if _on_cuda(device):
            batch, out, loss = None, None, None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        try:
            val_probs, _, val_groups = _predict_net(net, val, cache, cfg, device)
            grade_of = {bag.group: float(bag.grade) for bag in val if bag.grade is not None}
            val_y = np.asarray([grade_of[g] for g in val_groups], dtype=np.float64)
            val_loss = _log_loss(val_probs, val_y)
        except RuntimeError as exc:
            # The epoch checkpoint is written below and must survive a validation OOM:
            # losing the epoch is far worse than losing this epoch's comparison.
            if not _is_out_of_memory(exc):
                raise
            print(
                f"warning: epoch-end validation ran out of memory; epoch {epoch} "
                "checkpointed with val_loss=nan",
                flush=True,
            )
            _free_cuda_cache(device)
            val_loss = float("nan")
            val_probs = np.zeros((0, 3), np.float32)
            val_groups = []
        entry = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_loss": val_loss,
            "adv_lambda": lam,
            "backbone_trainable": trainable_tensors,
        }
        if resumed:
            entry["resumed"] = True
        history.append(entry)

        improved = np.isfinite(val_loss) and val_loss < best_loss - 1e-9
        if improved:
            best_state, best_loss, best_epoch, stale = _cpu_state(net), val_loss, epoch, 0
            best_from_source = False
        else:
            stale += 1
        if checkpoint is not None:
            _write_epoch_checkpoint(
                Path(checkpoint), net, best_state, optimizer, epoch, best_epoch, best_loss,
                history, keep_epoch_dir=keep_epoch_dir,
            )
        if not improved and stale >= int(patience):
            break

    if best_state is None:  # no inner fold to stop on (the refit): keep the last epoch
        best_state = _cpu_state(net)
        best_epoch = len(history) - 1
        # With no epoch run, the last "epoch"'s weights are the loaded source's.
        best_from_source = bool(resumed)
    net.load_state_dict(best_state)
    val_probs, _, val_groups = _predict_net(net, val, cache, cfg, device)
    return TrainResult(
        state_dict=best_state,
        best_epoch=int(max(best_epoch, 0)),
        history=history,
        val_probs=val_probs,
        val_groups=list(val_groups),
        resumed_from=resumed_from,
        start_epoch=int(start_epoch),
        best_from_source=bool(best_from_source),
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


@dataclass
class FoldSeedRecord:
    """Everything one (fold, seed) run contributes to a CV: its probs and its history.

    ``state_dict`` is present right after training and dropped (set to ``None``) once
    the caller has persisted it, so a full CV never holds 15 backbones in memory. The
    probs are what β is tuned on (``val_*``) and what the oof frames are built from
    (``test_*``/``seen_*``/``raw_*``); each ``*_groups`` list names the scored bag ids
    in ``*_probs``'s row order, so rows are matched by group, never by position.
    """

    fold: int
    seed: int
    best_epoch: int
    history: list[dict]
    val_probs: np.ndarray
    val_groups: list[int]
    test_probs: np.ndarray
    test_groups: list[int]
    seen_probs: np.ndarray
    seen_groups: list[int]
    raw_probs: np.ndarray
    raw_groups: list[int]
    state_dict: dict | None = None
    #: resume bookkeeping (``optimizer_state``/``resumed_from``/``start_epoch``) when this
    #: (fold, seed) continued a checkpoint; ``None`` for a fresh run.
    resume: dict | None = None


def _train_fold_seed(
    fold: int,
    seed: int,
    train: list[Bag],
    val: list[Bag],
    unlabelled: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    test: list[Bag],
    seen: list[Bag],
    raw_test: list[Bag],
    device: str | None,
    train_kw: dict,
    amp: bool,
    checkpoint: Path | None = None,
    resume_from: Path | None = None,
) -> FoldSeedRecord:
    """Train one (fold, seed) and score its test, seen and raw bags; return the record."""
    result = train_one(
        train, val, unlabelled, cache, cfg, backbone_factory, seed=seed, amp=amp,
        checkpoint=checkpoint, resume_from=resume_from, **train_kw,
    )
    test_probs, _, test_groups = predict_scored(
        result.state_dict, test, cache, cfg, backbone_factory, device
    )
    seen_probs, _, seen_groups = predict_scored(
        result.state_dict, seen, cache, cfg, backbone_factory, device
    )
    if raw_test:
        raw_probs, _, raw_groups = predict_scored(
            result.state_dict, raw_test, cache, cfg, backbone_factory, device
        )
    else:
        raw_probs = np.zeros((0, N_GRADES), dtype=np.float32)
        raw_groups = []
    return FoldSeedRecord(
        fold=fold,
        seed=seed,
        best_epoch=int(result.best_epoch),
        history=result.history,
        val_probs=np.asarray(result.val_probs),
        val_groups=list(result.val_groups),
        test_probs=test_probs,
        test_groups=test_groups,
        seen_probs=seen_probs,
        seen_groups=seen_groups,
        raw_probs=raw_probs,
        raw_groups=raw_groups,
        state_dict=result.state_dict,
        resume=None if result.resumed_from is None else {
            "optimizer_state": f"reset at epoch {int(result.start_epoch)}",
            "resumed_from": str(result.resumed_from),
            "start_epoch": int(result.start_epoch),
            "best_from_source": bool(result.best_from_source),
        },
    )


def _assemble(
    records: list[FoldSeedRecord],
    bags: list[Bag],
    out_dir: Path,
    seed_values: tuple[int, ...],
) -> pd.DataFrame:
    """The seed-averaging and β-tuning stage, shared by ``run_cv`` and ``merge_shards``.

    For each fold it verifies the seeds agree on which bags were scored, averages the
    seeds' test/seen/raw/val probs, re-tunes β on the seed-averaged inner-val probs and
    writes ``oof.parquet``, ``oof_raw.parquet`` and ``history.json`` -- the exact output
    an unsharded ``run_cv`` writes, so a merge and a full run are interchangeable.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_fold: dict[int, list[FoldSeedRecord]] = {}
    for record in records:
        by_fold.setdefault(int(record.fold), []).append(record)
    # Fail closed: every fold must average the identical seed set. A shard that dies
    # mid-run leaves one fold short of a seed; merging it would silently average that
    # fold over fewer seeds and skew β and the oof.
    folds_in_order = sorted(by_fold)
    reference_fold = folds_in_order[0]
    reference_seeds = sorted({int(record.seed) for record in by_fold[reference_fold]})
    for fold in folds_in_order[1:]:
        fold_seeds = sorted({int(record.seed) for record in by_fold[fold]})
        if fold_seeds != reference_seeds:
            raise ValueError(
                "the folds were averaged over different seed sets: "
                f"fold {fold} has seeds {fold_seeds}, "
                f"fold {reference_fold} has seeds {reference_seeds}"
            )

    rows: list[dict] = []
    raw_rows: list[dict] = []
    history: dict[str, dict] = {}
    betas: dict[str, list[float]] = {}
    skipped: dict[str, dict[str, list[int]]] = {}
    for fold in sorted(by_fold):
        fold_records = sorted(by_fold[fold], key=lambda record: int(record.seed))
        inner = (fold + 1) % N_FOLDS
        test = [bag for bag in bags if not bag.train_only and bag.fold == fold]
        val = [bag for bag in bags if not bag.train_only and bag.fold == inner]
        train = [bag for bag in bags if bag.train_only or bag.fold not in (fold, inner)]
        seen = [bag for bag in train if bag.grade is not None and not bag.train_only]
        raw_test = [view for view in (raw_view(bag) for bag in test) if view is not None]

        val_groups = list(fold_records[0].val_groups)
        test_scored = list(fold_records[0].test_groups)
        seen_scored = list(fold_records[0].seen_groups)
        raw_scored = list(fold_records[0].raw_groups)
        for record in fold_records[1:]:
            if list(record.val_groups) != val_groups:
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the validation bags")
            if list(record.test_groups) != test_scored:
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the scored test bags")
            if list(record.seen_groups) != seen_scored:
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the scored seen bags")
            if list(record.raw_groups) != raw_scored:
                raise ValueError(f"run_cv: fold {fold} seeds disagree on the scored raw bags")

        test_mean = np.mean(np.stack([record.test_probs for record in fold_records]), axis=0)
        seen_mean = np.mean(np.stack([record.seen_probs for record in fold_records]), axis=0)
        val_mean = np.mean(np.stack([record.val_probs for record in fold_records]), axis=0)
        grade_of = {bag.group: float(bag.grade) for bag in val}
        beta = tune_bias(
            val_mean,
            np.asarray([grade_of[g] for g in val_groups], dtype=np.float64),
        )
        betas[f"f{fold}"] = [float(value) for value in beta]
        rows.extend(_oof_rows(test, test_mean, beta, fold, "test", test_scored))
        rows.extend(_oof_rows(seen, seen_mean, beta, fold, "train_seen", seen_scored))
        if raw_test and raw_scored:
            raw_mean = np.mean(np.stack([record.raw_probs for record in fold_records]), axis=0)
            raw_rows.extend(_oof_rows(raw_test, raw_mean, beta, fold, "test", raw_scored))
        skipped[f"f{fold}"] = {
            "test": [bag.group for bag in test if bag.group not in set(test_scored)],
            "train_seen": [bag.group for bag in seen if bag.group not in set(seen_scored)],
            "raw": [bag.group for bag in test if raw_view(bag) is None],
        }
        for record in fold_records:
            history[f"f{record.fold}_s{record.seed}"] = {
                "best_epoch": int(record.best_epoch),
                "history": record.history,
                **(record.resume or {}),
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


def _save_shard_probs(record: FoldSeedRecord, folds_dir: Path) -> None:
    """A shard's raw probs per (fold, seed): what the merge averages and re-tunes β on."""
    np.savez(
        folds_dir / f"f{record.fold}_s{record.seed}.npz",
        test_probs=np.asarray(record.test_probs, dtype=np.float32),
        test_groups=np.asarray(record.test_groups, dtype=np.int64),
        val_probs=np.asarray(record.val_probs, dtype=np.float32),
        val_groups=np.asarray(record.val_groups, dtype=np.int64),
        seen_probs=np.asarray(record.seen_probs, dtype=np.float32),
        seen_groups=np.asarray(record.seen_groups, dtype=np.int64),
        raw_probs=np.asarray(record.raw_probs, dtype=np.float32),
        raw_groups=np.asarray(record.raw_groups, dtype=np.int64),
    )


def _write_shard_manifest(records: list[FoldSeedRecord], out_dir: Path, seed_values: tuple[int, ...]) -> None:
    """The partial ``shard.json``: this shard's folds/seeds history (no β, no skipped)."""
    folds: dict[str, dict] = {}
    for record in records:
        folds[f"f{record.fold}_s{record.seed}"] = {
            "best_epoch": int(record.best_epoch),
            "history": record.history,
            **(record.resume or {}),
        }
    (out_dir / "shard.json").write_text(
        json.dumps({"seeds": list(seed_values), "folds": folds}, indent=2)
    )


def _load_shard_records(shards: list[Path]) -> list[FoldSeedRecord]:
    """Read every (fold, seed) record a set of partial run dirs saved."""
    records: list[FoldSeedRecord] = []
    seen: set[tuple[int, int]] = set()
    for shard in shards:
        shard = Path(shard)
        manifest_path = shard / "shard.json"
        if not manifest_path.exists():
            raise ValueError(f"merge_shards: {shard} is not a partial run dir (no shard.json)")
        manifest = json.loads(manifest_path.read_text())
        for key, entry in manifest.get("folds", {}).items():
            fold_text, seed_text = key[1:].split("_s")
            fold, seed = int(fold_text), int(seed_text)
            if (fold, seed) in seen:
                raise ValueError(f"merge_shards: (fold, seed) {(fold, seed)} appears in two shards")
            seen.add((fold, seed))
            npz_path = shard / "folds" / f"{key}.npz"
            if not npz_path.exists():
                raise ValueError(f"merge_shards: {npz_path} is missing from shard {shard}")
            with np.load(npz_path) as probs:
                records.append(
                    FoldSeedRecord(
                        fold=fold,
                        seed=seed,
                        best_epoch=int(entry["best_epoch"]),
                        history=entry["history"],
                        val_probs=np.asarray(probs["val_probs"]),
                        val_groups=probs["val_groups"].tolist(),
                        test_probs=np.asarray(probs["test_probs"]),
                        test_groups=probs["test_groups"].tolist(),
                        seen_probs=np.asarray(probs["seen_probs"]),
                        seen_groups=probs["seen_groups"].tolist(),
                        raw_probs=np.asarray(probs["raw_probs"]),
                        raw_groups=probs["raw_groups"].tolist(),
                        resume={
                            key: entry[key]
                            for key in (
                                "optimizer_state", "resumed_from", "start_epoch",
                                "best_from_source",
                            )
                            if key in entry
                        } or None,
                    )
                )
    return records


def merge_shards(
    shards: list[Path],
    out_dir: Path,
    bags: list[Bag],
    seeds: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Combine partial run dirs into exactly what an unsharded ``run_cv`` would write.

    It averages the seeds' test probs per fold, re-tunes β per fold on the seed-averaged
    inner-validation probs, and writes the same ``oof.parquet`` / ``oof_raw.parquet`` /
    ``history.json``, copying the shards' ``folds/f{f}_s{seed}.pt`` checkpoints next to
    them. ``bags`` must be the bags the shards trained on (the CLI rebuilds them from the
    same manifest). ``seeds`` names the full seed list recorded in ``history.json``; the
    sorted union of the shards' seeds otherwise. Returns the assembled oof frame.
    """
    _reject_foldless_bags(bags)
    shard_paths = [Path(shard) for shard in shards]
    records = _load_shard_records(shard_paths)
    missing = [fold for fold in range(N_FOLDS) if fold not in {int(r.fold) for r in records}]
    if missing:
        raise ValueError(f"merge_shards: the shards do not cover folds {missing}")

    out_dir = Path(out_dir)
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    for shard in shard_paths:
        source = shard / "folds"
        if source.exists():
            for checkpoint in source.glob("*.pt"):
                destination = folds_dir / checkpoint.name
                if not destination.exists():
                    shutil.copy2(checkpoint, destination)

    seed_values = (
        tuple(sorted({int(record.seed) for record in records}))
        if seeds is None
        else tuple(int(seed) for seed in seeds)
    )
    return _assemble(records, bags, out_dir, seed_values)


def resolve_resume_checkpoint(source: Path, fold: int, seed: int) -> Path:
    """The checkpoint to resume *this* (fold, seed) from.

    ``source`` is either a checkpoint file (used for every fold/seed) or a run dir, in
    which case ``folds/f{fold}_s{seed}.pt`` is resolved and a ``.epoch.pt`` written by
    ``checkpoint_every_epoch`` is preferred over it. A missing file raises rather than
    silently starting from epoch 0.
    """
    source = Path(source)
    if source.is_dir():
        folds = source / "folds"
        preferred = folds / f"f{fold}_s{seed}.epoch.pt"
        plain = folds / f"f{fold}_s{seed}.pt"
        for candidate in (preferred, plain):
            if candidate.exists():
                return candidate
        raise ValueError(
            f"gn_train: {source} has no checkpoint for fold {fold} seed {seed} "
            f"(looked for {preferred.name} and {plain.name})"
        )
    if not source.exists():
        raise ValueError(f"gn_train: no resume checkpoint at {source}")
    return source


def run_cv(
    bags: list[Bag],
    unlabelled: list[Bag],
    cache: TokenCache,
    cfg: GraderNetConfig,
    backbone_factory: Callable[[], nn.Module],
    seeds: tuple[int, ...],
    out_dir: Path,
    folds: tuple[int, ...] | None = None,
    shard: bool = False,
    amp: bool = False,
    load_workers: int = 0,
    checkpoint_every_epoch: bool = False,
    resume_from: Path | None = None,
    resume_epoch: int = 4,
    **train_kw,
) -> pd.DataFrame | None:
    """Run the 5 outer folds with inner-fold validation; write and return the oof frame.

    For each outer fold *f*: train on every bag whose ``fold`` is neither *f* nor
    ``(f+1) % 5`` plus all ``train_only`` bags, validate on fold ``(f+1) % 5``, test on
    fold *f*. Each seed is trained separately, the seeds' test probs are averaged into
    the fold's ensemble, and β is tuned on the seed-averaged inner-fold probs. The fold's
    own labelled training bags are scored too (``split = "train_seen"``) for the
    seen-vs-unseen gap. Also scores each test bag's raw view (non-slab tokens only,
    via ``raw_view``) with the same fold models and β, for the raw-card metric.

    With ``folds`` (a subset of 0-4) and/or ``shard=True`` it writes a **partial run
    dir** instead: each (fold, seed) keeps its checkpoint and its raw test/val/seen/raw
    probs (``folds/f{f}_s{seed}.npz``) plus a ``shard.json`` manifest, so ``merge_shards``
    can reproduce the full run. A shard writes no ``oof.parquet`` / ``history.json`` and
    returns ``None``. The unsharded default writes ``oof.parquet``, ``oof_raw.parquet``,
    ``folds/f{f}_s{seed}.pt`` and ``history.json``; bags with no non-slab token are
    recorded under ``history.json["skipped"]["f{f}"]["raw"]`` and never scored as raw.

    ``load_workers`` is forwarded to every ``train_one`` (see :func:`_collate_step`): 0
    keeps the sequential assembly, k reads each step's token images on k workers. It is
    the same seed stream either way, so a CV is reproducible at any worker count.

    ``checkpoint_every_epoch`` makes each (fold, seed) overwrite
    ``folds/f{fold}_s{seed}.epoch.pt`` after every epoch. ``resume_from`` continues every
    (fold, seed) from a checkpoint: a run dir (see :func:`resolve_resume_checkpoint`) or
    one file for all of them, starting at ``epoch + 1`` or ``resume_epoch`` when the file
    has no metadata. The resumed run writes its own ``out_dir`` and never the source's.
    """
    _reject_foldless_bags(bags)
    out_dir = Path(out_dir)
    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    fold_values = tuple(range(N_FOLDS)) if folds is None else tuple(int(fold) for fold in folds)
    seed_values = tuple(int(seed) for seed in seeds)
    device = train_kw.get("device")
    train_kw["load_workers"] = int(load_workers)
    train_kw["resume_epoch"] = int(resume_epoch)

    records: list[FoldSeedRecord] = []
    for fold in fold_values:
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
        for seed in seed_values:
            record = _train_fold_seed(
                fold, seed, train, val, unlabelled, cache, cfg, backbone_factory,
                test, seen, raw_test, device, train_kw, amp,
                checkpoint=(
                    folds_dir / f"f{fold}_s{seed}.epoch.pt" if checkpoint_every_epoch else None
                ),
                resume_from=(
                    resolve_resume_checkpoint(resume_from, fold, seed)
                    if resume_from is not None else None
                ),
            )
            _save_state(record.state_dict, folds_dir / f"f{fold}_s{seed}.pt")
            if shard:
                _save_shard_probs(record, folds_dir)
            record.state_dict = None  # persisted; free the backbone before the next seed
            records.append(record)

    if shard:
        _write_shard_manifest(records, out_dir, seed_values)
        return None
    return _assemble(records, bags, out_dir, seed_values)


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
    amp: bool = False,
    load_workers: int = 0,
    checkpoint_every_epoch: bool = False,
    refit_only: bool = False,
    resume_from: Path | dict | None = None,
    resume_epoch: int = 4,
) -> Path:
    """The "6th model": train on every sv01 fold plus ``train_only`` for ``epochs``.

    No inner fold, no early stopping (``patience`` is set past the last epoch, so the
    final epoch's weights are the bundle). Writes ``final.pt`` and ``config.json`` (the
    config, variant, epochs, backbone, seeds, creation time and β -- the mean of the CV
    folds' β, found next to ``out_dir`` unless given). ``backbone_name`` lets the caller
    name a backbone whose factory is a ``lambda`` (the CLI's model name or ``"tiny"``);
    without it the factory's own name is used, ``"tiny"`` for ``TinyBackbone``.
    ``checkpoint_every_epoch`` overwrites the resume checkpoint ``final.epoch.pt`` after
    every epoch **and** keeps that epoch's weights, next to it, as a lean weights-only
    ``final.e{epoch:02d}.pt`` (``final.e00.pt`` .. ``final.e39.pt`` for 40 epochs), so the
    run can ship any epoch it reached -- the median CV best epoch is usually not the last.
    Without the flag nothing is written beyond ``final.pt``/``config.json``.
    ``refit_only`` records that this bundle came from ``train-grader-net --refit-only``
    (no CV in front of it) instead of the tail of a CV run. ``resume_from`` and
    ``resume_epoch`` are forwarded to :func:`train_one` unchanged (see there): a resumed
    refit continues at its checkpoint's absolute epoch, so the kept copies keep their
    absolute numbers (``final.e02.pt`` .. rather than a restart at ``final.e00.pt``).
    Returns ``out_dir``.
    """
    _reject_foldless_bags(bags)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = [bag for bag in bags if bag.grade is not None]
    result = train_one(
        train, [], unlabelled, cache, cfg, backbone_factory,
        seed=int(seed), max_epochs=int(epochs), patience=max(1, int(epochs)), amp=amp,
        load_workers=int(load_workers),
        checkpoint=out_dir / "final.epoch.pt" if checkpoint_every_epoch else None,
        keep_epoch_dir=out_dir if checkpoint_every_epoch else None,
        resume_from=resume_from, resume_epoch=int(resume_epoch),
    )
    _save_state(result.state_dict, out_dir / "final.pt")
    fold_beta = _fold_betas(out_dir) if beta is None else np.asarray(beta, dtype=np.float64)
    config = {
        "cfg": asdict(cfg),
        "variant": _variant_name(cfg),
        "refit_only": bool(refit_only),
        "epochs": int(epochs),
        "backbone": _backbone_name(backbone_factory, backbone_name),
        "seeds": [int(value) for value in (seeds if seeds is not None else (seed,))],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "beta": [float(value) for value in fold_beta],
        "trained_epochs": int(result.best_epoch) + 1,
        "train_groups": sorted(int(bag.group) for bag in train),
        "history": result.history,
    }
    if result.resumed_from is not None:
        config.update(
            optimizer_state=f"reset at epoch {int(result.start_epoch)}",
            resumed_from=str(result.resumed_from),
            start_epoch=int(result.start_epoch),
            # With start_epoch and trained_epochs (the absolute best epoch + 1) this says
            # whether the bundle is the source's or a resumed epoch's.
            best_from_source=bool(result.best_from_source),
        )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    return out_dir
