"""Step 1, Task 3: the corner heatmap network, its letterbox and its loss.

The design (spec 4.2) is a heatmap keypoint detector: the photo is letterboxed to a
512-px square, a small FPN over ConvNeXt-Tiny features predicts four corner heatmaps at
stride 4, and a soft-argmax turns each heatmap into a sub-pixel corner. Auxiliary heads
keep the two failure reasons registration already reports: more than one card, and a
corner outside the frame.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TinyBackbone(nn.Module):
    """Four strided conv stages with strides 4/8/16/32 (the offline test stand-in)."""

    stage_channels = (8, 16, 32, 64)

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 8, 7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.stage0 = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True)
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stage0(self.stem(x))
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        return [s0, s1, s2, s3]


class HfBackbone(nn.Module):
    """A Hugging Face ConvNeXt (DINOv3) as four stage feature maps, strides 4/8/16/32."""

    def __init__(self, model, trainable: bool = False):
        super().__init__()
        self.model = model
        self.trainable = bool(trainable)
        hidden = getattr(model.config, "hidden_sizes", None)
        if hidden is None:
            hidden = [getattr(model.config, "hidden_size", 768)] * 4
        self.stage_channels = tuple(int(c) for c in hidden)
        if not self.trainable:
            self.model.eval()
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True):  # noqa: D401 - frozen stays frozen, trainable follows
        if self.trainable:
            super().train(mode)
            self.model.train(mode)
        else:
            super().train(False)
            self.model.eval()
        return self

    def save_pretrained(self, path) -> None:
        """Save the wrapped model so ``AutoModel.from_pretrained(path)`` can reload it."""
        self.model.save_pretrained(path)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = self.model(pixel_values=x, output_hidden_states=True)
        states = getattr(out, "hidden_states", None)
        if states is None or len(states) < 4:
            raise ValueError("hf_backbone: the model returned no stage hidden states")
        # ConvNeXt: (embeddings, stage0, stage1, stage2, stage3); stages are strides 4/8/16/32.
        return list(states[-4:])


def hf_backbone(model_name: str, trainable: bool = False) -> HfBackbone:
    """Load a Hugging Face ConvNeXt as a corner-network backbone (frozen by default)."""
    from transformers import AutoModel

    return HfBackbone(AutoModel.from_pretrained(model_name), trainable=trainable)


class CornerNet(nn.Module):
    """FPN corner detector at stride 4 plus holder, multi-card and in-frame heads."""

    def __init__(self, backbone: nn.Module, decoder_ch: int = 128):
        super().__init__()
        self.backbone = backbone
        channels = tuple(int(c) for c in getattr(backbone, "stage_channels"))
        self.decoder_ch = int(decoder_ch)
        self.lateral = nn.ModuleList(
            nn.Conv2d(c, self.decoder_ch, 1) for c in channels
        )
        self.smooth = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(self.decoder_ch, self.decoder_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(self.decoder_ch),
                nn.ReLU(inplace=True),
            )
            for _ in channels
        )
        self.head = nn.Sequential(
            nn.Conv2d(self.decoder_ch, self.decoder_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.decoder_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.decoder_ch, 4, 1),
        )
        self.aux = nn.Sequential(
            nn.Linear(int(channels[-1]), 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4 + 1 + 4),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        merged = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            merged = F.interpolate(merged, size=feats[i].shape[-2:], mode="nearest")
            merged = merged + self.lateral[i](feats[i])
            merged = self.smooth[i](merged)
        heatmaps = self.head(merged)

        pooled = feats[-1].mean(dim=(2, 3))
        logits = self.aux(pooled)
        return {
            "heatmaps": heatmaps,
            "holder_logits": logits[:, :4],
            "multi_logit": logits[:, 4:5],
            "inframe_logits": logits[:, 5:9],
        }


def letterbox(img: np.ndarray, size: int = 512) -> tuple[torch.Tensor, float, tuple[int, int]]:
    """Resize the long side to ``size`` and centre-pad to a square; ImageNet-normalised CHW."""
    img = np.asarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    size = int(size)
    scale = size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = ((rgb - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(chw)), float(scale), (int(pad_x), int(pad_y))


def to_letterbox(points: np.ndarray, scale: float, pad: tuple[int, int]) -> np.ndarray:
    """Source-image points -> letterbox pixels."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    return pts * float(scale) + np.asarray(pad, dtype=np.float32).reshape(1, 2)


def from_letterbox(points: np.ndarray, scale: float, pad: tuple[int, int]) -> np.ndarray:
    """Letterbox pixels -> source-image points (the exact inverse of ``to_letterbox``)."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    return (pts - np.asarray(pad, dtype=np.float32).reshape(1, 2)) / float(scale)


def soft_argmax(heatmaps: torch.Tensor) -> torch.Tensor:
    """Soft-argmax per heatmap: ``(B, 4, 2)`` as ``(x, y)`` in heatmap pixels."""
    b, n, h, w = heatmaps.shape
    flat = heatmaps.reshape(b, n, h * w)
    weights = torch.softmax(flat, dim=-1).reshape(b, n, h, w)
    device, dtype = heatmaps.device, heatmaps.dtype
    xs = torch.arange(w, device=device, dtype=dtype)
    ys = torch.arange(h, device=device, dtype=dtype)
    x = (weights.sum(dim=2) * xs).sum(dim=-1)
    y = (weights.sum(dim=3) * ys).sum(dim=-1)
    return torch.stack([x, y], dim=-1)


def _gaussian_targets(
    quad: torch.Tensor, height: int, width: int, sigma: float
) -> torch.Tensor:
    """Gaussian heatmap targets for the corners ``quad`` (heatmap pixels)."""
    ys = torch.arange(height, device=quad.device, dtype=quad.dtype).view(1, 1, height, 1)
    xs = torch.arange(width, device=quad.device, dtype=quad.dtype).view(1, 1, 1, width)
    cx = quad[..., 0].view(-1, 4, 1, 1)
    cy = quad[..., 1].view(-1, 4, 1, 1)
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    return torch.exp(-dist2 / (2.0 * float(sigma) ** 2))


def _weighted(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.to(values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1e-6)


def corner_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    sigma: float = 2.0,
    w_aux: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted heatmap BCE + in-frame soft-argmax L1 + ``w_aux`` x the auxiliary heads."""
    heatmaps = out["heatmaps"]
    b, _, height, width = heatmaps.shape
    quad = batch["quad_hm"].to(heatmaps.device, heatmaps.dtype)
    weight = batch["weight"].to(heatmaps.device, heatmaps.dtype)
    in_frame = batch["in_frame"].to(heatmaps.device, heatmaps.dtype)

    target = _gaussian_targets(quad, height, width, sigma)
    bce = F.binary_cross_entropy_with_logits(heatmaps, target, reduction="none").mean(dim=(1, 2, 3))
    heatmap_loss = _weighted(bce, weight)

    pred = soft_argmax(heatmaps)
    per_corner = (pred - quad).abs().sum(dim=-1)  # (B, 4)
    valid = in_frame.clamp(0.0, 1.0)
    # Normalise by the four corners, not by the in-frame count: excluding a corner must
    # not rescale the loss of the corners that are inside the frame.
    l1_per_row = (per_corner * valid).sum(dim=1) / 4.0
    l1 = _weighted(l1_per_row, weight)

    holder = F.cross_entropy(
        out["holder_logits"], batch["holder"].to(heatmaps.device), reduction="none"
    )
    multi = F.binary_cross_entropy_with_logits(
        out["multi_logit"].squeeze(1), batch["multi"].to(heatmaps.device, heatmaps.dtype),
        reduction="none",
    )
    inframe = F.binary_cross_entropy_with_logits(
        out["inframe_logits"], batch["in_frame"].to(heatmaps.device, heatmaps.dtype),
        reduction="none",
    ).mean(dim=1)
    aux = _weighted(holder, weight) + _weighted(multi, weight) + _weighted(inframe, weight)

    total = heatmap_loss + l1 + float(w_aux) * aux
    return total, {
        "loss": float(total.detach()),
        "heatmap": float(heatmap_loss.detach()),
        "l1": float(l1.detach()),
        "aux": float(aux.detach()),
    }
