"""SigLIP 2 image/text embeddings with an on-disk cache per run."""

import logging
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

log = logging.getLogger(__name__)


def _device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def _features(out) -> torch.Tensor:
    # transformers>=5 returns a model output; older versions return the tensor directly
    return out.pooler_output if hasattr(out, "pooler_output") else out


class Embedder:
    def __init__(self, model_name: str, batch_size: int = 16):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = _device()

    @cached_property
    def _model(self):
        from transformers import AutoModel, AutoProcessor

        log.info("loading %s on %s", self.model_name, self.device)
        model = AutoModel.from_pretrained(self.model_name).eval().to(self.device)
        return model, AutoProcessor.from_pretrained(self.model_name)

    @torch.no_grad()
    def images(self, paths: list[Path]) -> np.ndarray:
        model, proc = self._model
        out = []
        for i in range(0, len(paths), self.batch_size):
            batch = [Image.open(p).convert("RGB") for p in paths[i : i + self.batch_size]]
            inputs = proc(images=batch, return_tensors="pt").to(self.device)
            out.append(_features(model.get_image_features(**inputs)).float().cpu())
            log.info("embedded %d/%d", min(i + self.batch_size, len(paths)), len(paths))
        return _l2norm(torch.cat(out).numpy()) if out else np.zeros((0, 0), np.float32)

    @torch.no_grad()
    def texts(self, texts: list[str]) -> np.ndarray:
        model, proc = self._model
        inputs = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(self.device)
        return _l2norm(_features(model.get_text_features(**inputs)).float().cpu().numpy())

    def logit_scale_bias(self) -> tuple[float, float]:
        model, _ = self._model
        return model.logit_scale.exp().item(), model.logit_bias.item()


def _l2norm(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    return dict(zip(data["item_ids"].tolist(), data["embeddings"]))


def save_embeddings(path: Path, embs: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(embs)
    np.savez(path, item_ids=np.array(ids), embeddings=np.stack([embs[i] for i in ids]))


def embed_manifest(manifest: pd.DataFrame, cache_path: Path, embedder: Embedder) -> dict[str, np.ndarray]:
    """Embed every processed image in a stage-1 manifest; reuses cache and duplicate photos."""
    embs = load_embeddings(cache_path)
    rows = manifest[manifest["processed_path"].notna()]

    by_sha: dict[str, str] = {}
    todo: list[tuple[str, Path]] = []
    for r in rows.itertuples():
        if r.itemId in embs:
            by_sha.setdefault(r.sha256, r.itemId)
            continue
        if r.sha256 in by_sha:
            continue  # same photo as another item; copied below
        by_sha[r.sha256] = r.itemId
        todo.append((r.itemId, Path(r.processed_path)))

    if todo:
        vecs = embedder.images([p for _, p in todo])
        embs.update({item_id: v for (item_id, _), v in zip(todo, vecs)})
    for r in rows.itertuples():
        if r.itemId not in embs:
            embs[r.itemId] = embs[by_sha[r.sha256]]

    save_embeddings(cache_path, embs)
    log.info("%d embeddings (%d new) -> %s", len(embs), len(todo), cache_path)
    return embs
