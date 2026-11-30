"""Task 1: HfBackbone can be trained and saved."""
import torch

from cardlab.cornernet import HfBackbone
from tests.cardlab.tiny_hf import tiny_convnext


def test_trainable_flag_controls_grads():
    assert all(p.requires_grad for p in HfBackbone(tiny_convnext(), trainable=True).parameters())
    assert not any(p.requires_grad for p in HfBackbone(tiny_convnext()).parameters())

def test_train_mode_follows_trainable():
    b = HfBackbone(tiny_convnext(), trainable=True); b.train(); assert b.model.training
    assert b.train() is b  # train() must return the module so net.train() chaining works
    b.eval(); assert not b.model.training
    f = HfBackbone(tiny_convnext()); f.train(); assert not f.model.training
    f.eval(); assert not f.model.training

def test_save_pretrained_roundtrip(tmp_path):
    from transformers import AutoModel
    b = HfBackbone(tiny_convnext(), trainable=True); b.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(loaded(pixel_values=x).pooler_output, b.model.eval()(pixel_values=x).pooler_output, atol=1e-6)

def test_stage_outputs_strides():
    feats = HfBackbone(tiny_convnext())(torch.zeros(1, 3, 128, 128))
    assert [f.shape[-1] for f in feats] == [32, 16, 8, 4]
