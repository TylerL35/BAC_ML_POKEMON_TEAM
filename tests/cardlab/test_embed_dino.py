# tests/cardlab/test_embed_dino.py
"""Committed tests for the DINOv3 pooling rules and the SigLIP loader path.

These lock in the two self-review fixes with a monkeypatched fake model: the global
average pool comes from ``pooler_output`` when present, falls back to the mean of the
*patch* tokens (never the CLS) when only ``last_hidden_state`` is returned, and fails
loudly on an ambiguous shape. No download, no torch model construction beyond tiny
tensors, and no writes outside ``tmp_path``/fakes.
"""
import types

import numpy as np
import pytest
import torch

from cardlab.embed import DinoV3Encoder, SiglipEncoder

DINO = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
SIGLIP = "google/siglip2-base-patch16-224"


class _FakeDino:
    """A callable stand-in for the loaded model: ``eval()``/``to()`` chain, then call."""

    def __init__(self, output_fn):
        self._output_fn = output_fn

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, pixel_values=None, **kwargs):
        return self._output_fn(pixel_values)


def _unit_rows(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0).astype(np.float32)


def test_dinov3_pooler_output_exact_per_shape_and_input_order(monkeypatch):
    import transformers

    # A mixed-shape batch: two images of one shape, two of another, interleaved.
    images = [
        np.zeros((8, 8, 3), np.uint8),
        np.zeros((4, 4, 3), np.uint8),
        np.zeros((8, 8, 3), np.uint8),
        np.zeros((4, 4, 3), np.uint8),
    ]
    pooler_by_shape = {
        (8, 8): np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]], np.float32),
        (4, 4): np.array([[0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 5.0]], np.float32),
    }
    expected = _unit_rows(
        np.array(
            [[2, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 5]], np.float32
        )
    )

    def output_fn(pixel_values):
        shape = (int(pixel_values.shape[-2]), int(pixel_values.shape[-1]))
        return types.SimpleNamespace(pooler_output=torch.from_numpy(pooler_by_shape[shape]))

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda name: _FakeDino(output_fn))
    out = DinoV3Encoder(DINO).embed(images)

    assert out.dtype == np.float32
    assert out.shape == (4, 4)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.allclose(out, expected, atol=1e-6)


def test_dinov3_without_pooler_pools_only_patch_tokens(monkeypatch):
    import transformers

    # (2 images, 1 CLS + 4 patch tokens, dim 3): the CLS rows are clearly different
    # from the patch rows so including them would change the result.
    hidden = torch.tensor(
        [
            [[9.0, 9.0, 9.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
            [[8.0, 8.0, 8.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [0.0, 2.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    expected = _unit_rows(hidden[:, 1:].mean(dim=1).numpy())

    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        lambda name: _FakeDino(lambda pixel_values: types.SimpleNamespace(last_hidden_state=hidden)),
    )
    out = DinoV3Encoder(DINO).embed([np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8, 3), np.uint8)])

    assert out.dtype == np.float32
    assert out.shape == (2, 3)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.allclose(out, expected, atol=1e-6)
    # The CLS rows would drag the mean away, so this also proves they were excluded.
    assert not np.allclose(out, _unit_rows(hidden.mean(dim=1).numpy()), atol=1e-6)


def test_dinov3_ambiguous_token_sequence_raises(monkeypatch):
    import transformers

    hidden = torch.zeros((1, 1, 4), dtype=torch.float32)  # one token: no patches, no CLS

    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        lambda name: _FakeDino(lambda pixel_values: types.SimpleNamespace(last_hidden_state=hidden)),
    )
    with pytest.raises(ValueError, match=DINO):
        DinoV3Encoder(DINO).embed([np.zeros((8, 8, 3), np.uint8)])


def test_siglip_goes_through_cardprep_loader(monkeypatch):
    import cardprep.embed as ce

    known = np.array([[2.0, 0.0, 0.0, 0.0]], np.float32)
    seen = {}

    class FakeEmbedder:
        def __init__(self, model_name):
            seen["model_name"] = model_name
            self.model_name = model_name
            self.device = "cpu"

        @property
        def _model(self):
            seen["_model"] = True
            model = types.SimpleNamespace(get_image_features=lambda **kw: None)

            class FakeProcessor:
                def __call__(self, images=None, return_tensors=None):
                    return types.SimpleNamespace(to=lambda device: {})

            return model, FakeProcessor()

    monkeypatch.setattr(ce, "Embedder", FakeEmbedder)
    monkeypatch.setattr(ce, "_features", lambda out: torch.from_numpy(known))

    enc = SiglipEncoder(SIGLIP)
    out = enc.embed([np.zeros((16, 16, 3), np.uint8)])

    assert seen["model_name"] == SIGLIP
    assert seen["_model"] is True
    assert enc.model_name == SIGLIP
    assert out.dtype == np.float32
    assert out.shape == (1, 4)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    assert np.allclose(out, np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), atol=1e-6)
