"""Step 1, Task 5: run the corner network and put its quad through the existing gates.

The network never registers by itself. ``quad_gate_reason`` repeats rules v2's own
thresholds in the same order, and a passing quad still goes through
``_finalize_registration`` (warp, orientation, back detection, identity), so a network
quad can never bypass a gate or change what "registered" means.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardlab.config import Settings
from cardlab.cornerdata import HOLDERS
from cardlab.cornernet import (
    CornerNet,
    TinyBackbone,
    from_letterbox,
    hf_backbone,
    letterbox,
    soft_argmax,
)
from cardlab.cornertrain import select_device
from cardlab.geometry import order_quad, quad_metrics, true_aspect_error


@dataclass
class CornerPrediction:
    """One network answer: a quad (or none), the holder guess and the two flags."""

    quad: np.ndarray | None
    holder: str
    n_cards: int
    in_frame: np.ndarray
    confidence: float


def _build_backbone(name: str):
    return TinyBackbone() if name == "tiny" else hf_backbone(name)


class NetCornerFinder:
    """Load a ``corner-train`` bundle and predict corners for one photo at a time."""

    name = "cornernet"

    def __init__(self, checkpoint: Path, device: str | None = None):
        self.checkpoint = Path(checkpoint).name
        directory = Path(checkpoint)
        config_path = directory / "config.json"
        model_path = directory / "model.pt"
        if not config_path.exists() or not model_path.exists():
            raise FileNotFoundError(f"no corner bundle at {directory}")
        self.config = json.loads(config_path.read_text())
        self.input_px = int(self.config.get("input_px", 512))
        backbone = _build_backbone(str(self.config.get("backbone", "tiny")))
        self.net = CornerNet(backbone, decoder_ch=int(self.config.get("decoder_ch", 128)))
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.device = device or select_device()
        self.net.to(self.device).eval()

    def predict(self, img: np.ndarray) -> CornerPrediction:
        """Corners in source pixels plus the holder/multi/cut-off heads."""
        tensor, scale, pad = letterbox(img, self.input_px)
        with torch.no_grad():
            out = self.net(tensor.unsqueeze(0).to(self.device))
        heatmaps = out["heatmaps"]
        stride = self.input_px / float(heatmaps.shape[-1])
        points = soft_argmax(heatmaps)[0].detach().cpu().numpy() * stride
        quad = from_letterbox(points, scale, pad).astype(np.float32)

        probabilities = torch.softmax(heatmaps.reshape(1, 4, -1), dim=-1)
        confidence = float(probabilities.max(dim=-1).values.mean().item())
        holder_index = int(out["holder_logits"][0].argmax().item())
        multi = float(torch.sigmoid(out["multi_logit"][0, 0]).item())
        in_frame = torch.sigmoid(out["inframe_logits"][0]).detach().cpu().numpy() > 0.5
        return CornerPrediction(
            quad=order_quad(quad),
            holder=HOLDERS[holder_index] if holder_index < len(HOLDERS) else "none",
            n_cards=2 if multi > 0.5 else 1,
            in_frame=np.asarray(in_frame, dtype=bool),
            confidence=confidence,
        )


def quad_gate_reason(
    quad: np.ndarray, image_shape: tuple, settings: Settings
) -> str | None:
    """The first rules-v2 gate a quad fails, or ``None`` when it may register.

    The order and thresholds are the rules' own: convex, the edge margin, the raw angle,
    the area ratio, the perspective-corrected card aspect, then the final angle.
    """
    q = order_quad(np.asarray(quad, dtype=np.float32))
    metrics = quad_metrics(q, image_shape)
    if not metrics.convex:
        return "not_convex"
    height, width = int(image_shape[0]), int(image_shape[1])
    margin = float(settings.edge_margin_px)
    if (
        float(q[:, 0].min()) < margin
        or float(q[:, 0].max()) > width - 1.0 - margin
        or float(q[:, 1].min()) < margin
        or float(q[:, 1].max()) > height - 1.0 - margin
    ):
        return "cut_off"
    if metrics.max_angle_err_deg > settings.raw_angle_tol_deg:
        return "angle"
    if not (settings.area_ratio_min <= metrics.area_ratio <= settings.area_ratio_max_v2):
        return "area"
    if (
        true_aspect_error(q, image_shape, settings.card_aspect, settings.focal_range)
        > settings.aspect_tol
    ):
        return "aspect"
    if metrics.max_angle_err_deg > settings.angle_tol_deg:
        return "angle"
    return None


def net_registration(img, pristine, holder_hint, settings, corner_finder):
    """Run the finder and the gates; returns ``(Registration | None, failure reason)``."""
    from cardlab.register import _finalize_registration, _refine_segment_quad

    prediction = corner_finder.predict(img)
    if prediction.n_cards >= 2:
        return None, "multi_card"
    if prediction.quad is None or not bool(np.asarray(prediction.in_frame).all()):
        return None, "cut_off"
    quad = _refine_segment_quad(img, prediction.quad)
    reason = quad_gate_reason(quad, img.shape[:2], settings)
    if reason is not None:
        return None, reason
    holder = prediction.holder if prediction.holder in ("none", "sleeve", "toploader", "slab") else "unknown"
    return (
        _finalize_registration(img, pristine, holder, quad, register_method="net"),
        None,
    )
