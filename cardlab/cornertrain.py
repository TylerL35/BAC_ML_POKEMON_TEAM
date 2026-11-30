"""Step 1, Task 4: train the corner network and save a self-describing bundle.

The bundle is ``model.pt`` (state dict), ``config.json`` (backbone, input size, decoder
width, row counts, seed, creation time, and the backbone fine-tuning settings) and
``metrics.json`` (one entry per epoch). The backbone is fine-tuned at a lower learning
rate, after a frozen warmup, unless ``freeze_backbone`` keeps it frozen for the whole run
(the ablation). Augmentation is geometric only -- 90-degree turns, flips and scale jitter
-- and every corner is re-ordered after each transform, because ``geometry.order_quad`` is
the vocabulary the rest of the pipeline trusts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from cardlab.cornerdata import HOLDERS, CornerSample, read_shards
from cardlab.cornernet import (
    CornerNet,
    TinyBackbone,
    corner_loss,
    letterbox,
    soft_argmax,
    to_letterbox,
)
from cardlab.geometry import order_quad

_HEATMAP_STRIDE = 4


def select_device() -> str:
    """CUDA when available, else MPS, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_image(path: object) -> np.ndarray | None:
    if not isinstance(path, str) or not Path(path).exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def rotate_sample(sample: CornerSample, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate the image and its quad by ``k`` quarter turns counter-clockwise."""
    k = int(k) % 4
    image = sample.image
    quad = np.asarray(sample.quad, dtype=np.float32).reshape(4, 2).copy()
    for _ in range(k):
        height, width = image.shape[:2]
        image = np.ascontiguousarray(np.rot90(image, 1))
        quad = np.stack([quad[:, 1], (width - 1) - quad[:, 0]], axis=1)
    return image, order_quad(quad)


def flip_sample(sample: CornerSample) -> tuple[np.ndarray, np.ndarray]:
    """Flip the image left-right and mirror its quad, keeping ``order_quad`` order."""
    image = np.ascontiguousarray(sample.image[:, ::-1])
    width = image.shape[1]
    quad = np.asarray(sample.quad, dtype=np.float32).reshape(4, 2).copy()
    quad[:, 0] = (width - 1) - quad[:, 0]
    return image, order_quad(quad)


def _scale_sample(sample: CornerSample, factor: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = sample.image.shape[:2]
    image = cv2.resize(
        sample.image,
        (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
        interpolation=cv2.INTER_LINEAR,
    )
    quad = np.asarray(sample.quad, dtype=np.float32).reshape(4, 2) * float(factor)
    return image, order_quad(quad)


def _augment(sample: CornerSample, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    image, quad = rotate_sample(sample, int(rng.integers(0, 4)))
    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1])
        quad = np.stack([(image.shape[1] - 1) - quad[:, 0], quad[:, 1]], axis=1)
        quad = order_quad(quad)
    factor = float(rng.uniform(0.9, 1.1))
    image, quad = _scale_sample(
        CornerSample(image, quad, sample.holder, sample.n_cards, sample.in_frame), factor
    )
    return image, quad


@dataclass
class _Item:
    sample: CornerSample
    pseudo: bool = False


class CornerDataset(Dataset):
    """Corner samples as network tensors: letterboxed image plus heatmap targets."""

    def __init__(
        self,
        items: list[_Item],
        input_px: int,
        pseudo_weight: float = 0.5,
        augment: bool = True,
        seed: int = 0,
    ):
        self.items = items
        self.input_px = int(input_px)
        self.pseudo_weight = float(pseudo_weight)
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        sample = item.sample
        image, quad = sample.image, np.asarray(sample.quad, dtype=np.float32)
        if self.augment:
            rng = np.random.default_rng((self.seed, int(index)))
            image, quad = _augment(sample, rng)
        tensor, scale, pad = letterbox(image, self.input_px)
        heat = to_letterbox(quad, scale, pad) / float(_HEATMAP_STRIDE)
        return {
            "image": tensor,
            "quad_hm": torch.from_numpy(heat.astype(np.float32)),
            "holder": torch.tensor(
                HOLDERS.index(sample.holder) if sample.holder in HOLDERS else 0, dtype=torch.long
            ),
            "multi": torch.tensor(1.0 if sample.n_cards >= 2 else 0.0),
            "in_frame": torch.from_numpy(np.asarray(sample.in_frame, dtype=np.float32)),
            "weight": torch.tensor(self.pseudo_weight if item.pseudo else 1.0, dtype=torch.float32),
        }


def _pseudo_samples(pseudo: pd.DataFrame) -> list[CornerSample]:
    samples: list[CornerSample] = []
    if pseudo is None or len(pseudo) == 0:
        return samples
    for row in pseudo.to_dict("records"):
        image = _load_image(row.get("local_path"))
        if image is None or row.get("quad") is None:
            continue
        quad = np.asarray(row["quad"], dtype=np.float32).reshape(4, 2)
        holder = str(row.get("holder") or "none")
        samples.append(
            CornerSample(
                image=image,
                quad=order_quad(quad),
                holder=holder if holder in HOLDERS else "none",
                n_cards=1,
                in_frame=np.ones(4, dtype=bool),
            )
        )
    return samples


def build_dataset(
    shards: list[Path],
    pseudo: pd.DataFrame,
    input_px: int,
    pseudo_weight: float = 0.5,
    augment: bool = True,
    seed: int = 0,
) -> CornerDataset:
    """Synthetic shard samples (weight 1) plus pseudo-labelled real photos (lower weight)."""
    items = [_Item(sample) for sample in read_shards(shards)]
    items.extend(_Item(sample, pseudo=True) for sample in _pseudo_samples(pseudo))
    return CornerDataset(items, input_px, pseudo_weight, augment=augment, seed=seed)


def _batches(dataset: CornerDataset, batch_size: int, shuffle: bool, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        generator=generator if shuffle else None,
        drop_last=len(dataset) > batch_size and len(dataset) % batch_size == 1,
    )


def _set_backbone_trainable(net: CornerNet, trainable: bool) -> None:
    """Freeze or unfreeze the backbone in place; the optimizer already holds its params.

    Freezing also puts the backbone in eval mode, so a frozen run cannot drift its
    BatchNorm running statistics (a ``requires_grad=False`` parameter is only half a
    freeze). Must be called *after* ``net.train()``, which resets the mode of every
    submodule.
    """
    for parameter in net.backbone.parameters():
        parameter.requires_grad_(bool(trainable))
    net.backbone.train(bool(trainable))


def _median_px(net: CornerNet, loader: DataLoader, device: str) -> float:
    errors: list[float] = []
    net.eval()
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            out = net(image)
            pred = soft_argmax(out["heatmaps"]).cpu().numpy() * _HEATMAP_STRIDE
            truth = batch["quad_hm"].numpy() * _HEATMAP_STRIDE
            inside = batch["in_frame"].numpy() > 0.5
            distance = np.linalg.norm(pred - truth, axis=-1)
            errors.extend(distance[inside].tolist())
    return float(np.median(errors)) if errors else float("nan")


def train_corner(
    shards: list[Path],
    pseudo: pd.DataFrame,
    out_dir: Path,
    *,
    input_px: int,
    epochs: int,
    batch_size: int,
    lr: float = 3e-4,
    pseudo_weight: float = 0.5,
    val_frac: float = 0.05,
    backbone_factory: Callable[[], nn.Module],
    seed: int = 0,
    backbone_name: str | None = None,
    device: str | None = None,
    backbone_lr_mult: float = 0.1,
    freeze_backbone: bool = False,
    warmup_epochs: int = 1,
) -> Path:
    """Train, validate and write the bundle; returns ``out_dir``.

    The backbone is fine-tuned at ``lr * backbone_lr_mult`` while every other weight
    uses ``lr``. It stays frozen for the first ``warmup_epochs`` epochs, and
    ``freeze_backbone=True`` keeps it frozen for the whole run (the ablation).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or select_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic = [_Item(sample) for sample in read_shards(shards)]
    if not synthetic:
        raise ValueError("train_corner: the shards contain no samples")
    n_val = min(len(synthetic) - 1, max(1, int(round(val_frac * len(synthetic))))) if len(synthetic) > 1 else 0
    n_val = max(0, n_val)
    val_items = synthetic[len(synthetic) - n_val:] if n_val else []
    train_items = synthetic[: len(synthetic) - n_val] if n_val else synthetic
    train_items = train_items + [_Item(sample, pseudo=True) for sample in _pseudo_samples(pseudo)]

    train_ds = CornerDataset(train_items, input_px, pseudo_weight, augment=True, seed=seed)
    val_ds = CornerDataset(val_items, input_px, 1.0, augment=False, seed=seed)
    train_loader = _batches(train_ds, batch_size, True, seed)
    val_loader = _batches(val_ds, max(1, batch_size), False, seed) if len(val_ds) else None

    net = CornerNet(backbone_factory()).to(device)
    backbone_parameters = list(net.backbone.parameters())
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": float(lr) * float(backbone_lr_mult)},
            {"params": [p for p in net.parameters() if id(p) not in backbone_ids], "lr": float(lr)},
        ],
        lr=float(lr),
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    warmup = max(0, int(warmup_epochs))

    metrics: list[dict] = []
    for epoch in range(int(epochs)):
        net.train()
        _set_backbone_trainable(net, not freeze_backbone and epoch >= warmup)
        losses: list[float] = []
        for batch in train_loader:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            optimizer.zero_grad()
            loss, _ = corner_loss(net(batch["image"]), batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        val_loss = float("nan")
        val_px = float("nan")
        if val_loader is not None:
            net.eval()
            seen: list[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
                    value, _ = corner_loss(net(batch["image"]), batch)
                    seen.append(float(value))
            val_loss = float(np.mean(seen)) if seen else float("nan")
            val_px = _median_px(net, val_loader, device)
        metrics.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else float("nan"),
                "val_loss": val_loss,
                "val_median_px": val_px,
            }
        )

    torch.save(net.state_dict(), out_dir / "model.pt")
    if backbone_name is None:
        backbone_name = "tiny" if backbone_factory is TinyBackbone else getattr(
            backbone_factory, "__name__", "backbone"
        )
    config = {
        "backbone": backbone_name,
        "input_px": int(input_px),
        "decoder_ch": int(net.decoder_ch),
        "train_rows": len(train_items),
        "seed": int(seed),
        "backbone_trainable": not bool(freeze_backbone),
        "backbone_lr_mult": float(backbone_lr_mult),
        "warmup_epochs": int(warmup),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return out_dir
