"""Image embeddings from a frozen ImageNet ConvNeXt-Tiny (CPU friendly)."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

EMBED_DIM = 768
_IN_W, _IN_H = 224, 320
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@lru_cache(maxsize=1)
def _model():
    import torch
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

    m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    m.classifier[2] = torch.nn.Identity()   # keep LayerNorm + flatten, drop the ImageNet head
    return m.eval()


def _prep(card_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(card_bgr, (_IN_W, _IN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)


def embed(cards_bgr: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """L2-normalised embeddings, shape (n, 768)."""
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(cards_bgr), batch_size):
            x = torch.from_numpy(np.stack([_prep(c) for c in cards_bgr[i: i + batch_size]]))
            out.append(_model()(x).numpy())
    e = np.concatenate(out) if out else np.zeros((0, EMBED_DIM), np.float32)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
