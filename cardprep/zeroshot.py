"""Zero-shot class probabilities from SigLIP image/text similarity (used for pre-labels and as a baseline)."""

import numpy as np

from cardprep.classes import CLASSES, PROMPTS
from cardprep.embed import Embedder


class ZeroShot:
    def __init__(self, embedder: Embedder):
        self.prompts = [(c, p) for c in CLASSES for p in PROMPTS[c]]
        self.text = embedder.texts([p for _, p in self.prompts])
        self.scale, self.bias = embedder.logit_scale_bias()

    def probs(self, image_embs: np.ndarray) -> np.ndarray:
        """(n, len(CLASSES)) softmax over each class's best prompt logit."""
        logits = image_embs @ self.text.T * self.scale + self.bias
        per_class = np.stack(
            [logits[:, [i for i, (c, _) in enumerate(self.prompts) if c == cls]].max(axis=1) for cls in CLASSES],
            axis=1,
        )
        z = per_class - per_class.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
