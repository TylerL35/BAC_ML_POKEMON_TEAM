"""Fix plan Task 2: fine-tune the corner backbone, and keep a frozen ablation."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from cardlab import cornerfind
from cardlab.cornernet import HfBackbone, TinyBackbone
from cardlab.cornertrain import train_corner
from tests.cardlab.tiny_hf import tiny_convnext


def _write_shard(path, n=2, size=96, seed=0):
    rng = np.random.default_rng(seed)
    payload = {}
    quads = []
    for i in range(n):
        image = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        payload[f"img_{i}"] = encoded.reshape(-1)
        quads.append([[16, 16], [size - 16, 18], [size - 18, size - 16], [14, size - 18]])
    payload.update(
        quad=np.asarray(quads, np.float32),
        holder=np.asarray(["none"] * n, dtype="U16"),
        n_cards=np.ones(n, np.int16),
        in_frame=np.ones((n, 4), bool),
        n=np.asarray([n], np.int64),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


@pytest.fixture
def tiny_shards(tmp_path):
    return [_write_shard(tmp_path / "synth" / f"shard-{i:05d}.npz", seed=i) for i in range(8)]


def empty_pseudo():
    return pd.DataFrame(columns=["photo_id", "local_path", "quad", "holder"])


def trainable_tiny():
    return HfBackbone(tiny_convnext(), trainable=True)


def snapshot(model) -> dict:
    """The initial backbone weights, cloned, as ``model.state_dict()`` keys."""
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def backbone_delta(out: Path, before: dict) -> float:
    """Sum of absolute weight differences between ``model.pt`` and the snapshot."""
    state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    return float(
        sum(
            (state[f"backbone.model.{key}"].float() - value.float()).abs().sum()
            for key, value in before.items()
        )
    )


def backbone_state_equal(backbone, state: dict, prefix: str = "backbone.") -> bool:
    own = {key: value.detach().cpu() for key, value in backbone.state_dict().items()}
    return bool(own) and all(
        torch.equal(value, state[prefix + key].cpu()) for key, value in own.items()
    )


def buffer_snapshot(backbone) -> dict:
    """The backbone's non-parameter state (BatchNorm running stats), cloned."""
    parameters = set(dict(backbone.named_parameters()))
    return {
        key: value.detach().clone()
        for key, value in backbone.state_dict().items()
        if key not in parameters
    }


def backbone_buffers_moved(out: Path, before: dict) -> set:
    """Backbone buffers whose saved bytes differ from the snapshot (exact, not approximate)."""
    state = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    moved = set()
    for key, value in before.items():
        after = state[f"backbone.{key}"].cpu()
        assert after.shape == value.shape
        if after.contiguous().numpy().tobytes() != value.contiguous().numpy().tobytes():
            moved.add(key)
    return moved


def capture_optimizer(monkeypatch):
    """Record the AdamW param groups as they are built, before the scheduler steps."""
    seen = type("Seen", (), {"param_groups": []})()
    original = torch.optim.AdamW

    def recording(*args, **kwargs):
        optimizer = original(*args, **kwargs)
        seen.param_groups = [dict(group) for group in optimizer.param_groups]
        return optimizer

    monkeypatch.setattr(torch.optim, "AdamW", recording)
    return seen


def test_backbone_changes_when_finetuned(tmp_path, tiny_shards):
    before = snapshot(tiny_convnext())
    out = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "m",
        input_px=64,
        epochs=2,
        batch_size=4,
        backbone_factory=trainable_tiny,
        warmup_epochs=0,
    )
    assert backbone_delta(out, before) > 0
    assert json.loads((out / "config.json").read_text())["backbone_trainable"] is True


def test_freeze_backbone_keeps_weights(tmp_path, tiny_shards):
    before = snapshot(tiny_convnext())
    out = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "m",
        input_px=64,
        epochs=2,
        batch_size=4,
        backbone_factory=trainable_tiny,
        freeze_backbone=True,
    )
    assert backbone_delta(out, before) == 0
    assert json.loads((out / "config.json").read_text())["backbone_trainable"] is False


def test_warmup_then_unfreeze(tmp_path, tiny_shards):
    before = snapshot(tiny_convnext())
    out1 = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "one",
        input_px=64,
        epochs=1,
        batch_size=4,
        backbone_factory=trainable_tiny,
        warmup_epochs=1,
    )
    assert backbone_delta(out1, before) == 0
    out2 = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "two",
        input_px=64,
        epochs=2,
        batch_size=4,
        backbone_factory=trainable_tiny,
        warmup_epochs=1,
    )
    assert backbone_delta(out2, before) > 0


def test_frozen_backbone_keeps_batchnorm_buffers(tmp_path, tiny_shards):
    """A frozen backbone is also in eval mode, so BatchNorm running stats never move."""
    before = buffer_snapshot(TinyBackbone())
    assert before, "TinyBackbone carries no buffers, so this test would prove nothing"

    frozen = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "frozen",
        input_px=64,
        epochs=2,
        batch_size=4,
        backbone_factory=TinyBackbone,
        freeze_backbone=True,
    )
    assert backbone_buffers_moved(frozen, before) == set()

    warmed = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "warmup",
        input_px=64,
        epochs=1,
        batch_size=4,
        backbone_factory=TinyBackbone,
        warmup_epochs=1,
    )
    assert backbone_buffers_moved(warmed, before) == set()

    live = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "live",
        input_px=64,
        epochs=1,
        batch_size=4,
        backbone_factory=TinyBackbone,
        warmup_epochs=0,
    )
    assert backbone_buffers_moved(live, before) != set()


def test_param_group_lrs(tmp_path, tiny_shards, monkeypatch):
    seen = capture_optimizer(monkeypatch)
    train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "m",
        input_px=64,
        epochs=1,
        batch_size=4,
        lr=1e-3,
        backbone_lr_mult=0.1,
        backbone_factory=trainable_tiny,
        warmup_epochs=0,
    )
    assert sorted(group["lr"] for group in seen.param_groups) == [1e-4, 1e-3]


def test_finder_loads_finetuned_backbone_weights(tmp_path, tiny_shards, monkeypatch):
    out = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "m",
        input_px=64,
        epochs=2,
        batch_size=4,
        backbone_factory=trainable_tiny,
        warmup_epochs=0,
    )
    monkeypatch.setattr(cornerfind, "_build_backbone", lambda name: HfBackbone(tiny_convnext()))
    finder = cornerfind.NetCornerFinder(out)
    assert backbone_state_equal(
        finder.net.backbone, torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    )
