"""Task 3: corner heatmaps, letterboxing, soft-argmax and the training loss."""
import numpy as np
import pytest
import torch

from cardlab.cornernet import (
    CornerNet,
    TinyBackbone,
    corner_loss,
    from_letterbox,
    letterbox,
    soft_argmax,
    to_letterbox,
)


def tiny_batch():
    """Four 128-px images with a known heatmap-space quad and one target per row."""
    n = 4
    x = torch.rand(n, 3, 128, 128)
    quad = torch.tensor([[8.0, 8.0], [24.0, 8.0], [24.0, 24.0], [8.0, 24.0]])
    batch = {
        "quad_hm": quad.unsqueeze(0).repeat(n, 1, 1),
        "holder": torch.zeros(n, dtype=torch.long),
        "multi": torch.zeros(n),
        "in_frame": torch.ones(n, 4),
        "weight": torch.ones(n),
    }
    return x, batch


def test_shapes_with_tiny_backbone():
    out = CornerNet(TinyBackbone())(torch.zeros(2, 3, 256, 256))
    assert out["heatmaps"].shape == (2, 4, 64, 64)
    assert out["holder_logits"].shape == (2, 4) and out["multi_logit"].shape == (2, 1)
    assert out["inframe_logits"].shape == (2, 4)


def test_soft_argmax_recovers_peak():
    hm = torch.full((1, 4, 32, 32), -50.0)
    hm[0, 2, 10, 21] = 50.0
    assert torch.allclose(soft_argmax(hm)[0, 2], torch.tensor([21.0, 10.0]), atol=1e-3)


def test_letterbox_roundtrip():
    img = np.zeros((900, 1600, 3), np.uint8)
    _, scale, pad = letterbox(img, 512)
    pts = np.array([[0, 0], [1599, 0], [1599, 899], [0, 899]], float)
    assert np.allclose(from_letterbox(to_letterbox(pts, scale, pad), scale, pad), pts)


def test_overfits_one_batch():
    torch.manual_seed(0)
    net = CornerNet(TinyBackbone())
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    x, batch = tiny_batch()
    first = corner_loss(net(x), batch)[0].item()
    loss = None
    for _ in range(60):
        opt.zero_grad()
        loss, _ = corner_loss(net(x), batch)
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first


def test_out_of_frame_corner_excluded_from_l1():
    x, batch = tiny_batch()
    out = CornerNet(TinyBackbone())(x)
    moved = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
    moved["in_frame"][:, 1] = 0.0
    unmoved = {key: value.clone() if torch.is_tensor(value) else value for key, value in moved.items()}
    moved["quad_hm"][:, 1, :] += torch.tensor([10.0, 5.0])
    assert corner_loss(out, unmoved)[1]["l1"] == pytest.approx(corner_loss(out, moved)[1]["l1"])
    kept = {key: value.clone() if torch.is_tensor(value) else value for key, value in moved.items()}
    kept["in_frame"][:, 1] = 1.0
    assert corner_loss(out, moved)[1]["l1"] != pytest.approx(corner_loss(out, kept)[1]["l1"])


def test_tiny_backbone_stage_strides():
    feats = TinyBackbone()(torch.zeros(1, 3, 128, 128))
    assert [f.shape[-1] for f in feats] == [32, 16, 8, 4]
    assert TinyBackbone.stage_channels == (8, 16, 32, 64)
