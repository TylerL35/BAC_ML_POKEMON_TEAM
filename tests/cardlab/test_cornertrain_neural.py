"""Task 4: the corner training loop, its augmentation and its bundle."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from cardlab.cornerdata import CornerSample
from cardlab.cornernet import TinyBackbone
from cardlab.cornertrain import build_dataset, flip_sample, train_corner
from cardlab.geometry import order_quad


def _write_shard(path, n=12, size=160, seed=0):
    rng = np.random.default_rng(seed)
    payload = {}
    quads = []
    for i in range(n):
        image = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        payload[f"img_{i}"] = encoded.reshape(-1)
        quads.append([[20, 20], [size - 20, 22], [size - 22, size - 20], [18, size - 18]])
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
    return [_write_shard(tmp_path / "shard-00000.npz")]


def empty_pseudo():
    return pd.DataFrame(columns=["photo_id", "local_path", "quad", "holder"])


@pytest.fixture
def pseudo_two_rows(tmp_path):
    rows = []
    for i in range(2):
        path = tmp_path / f"pseudo{i}.png"
        cv2.imwrite(str(path), np.full((160, 160, 3), 100 + i, np.uint8))
        rows.append(
            {
                "photo_id": f"q{i}",
                "local_path": str(path),
                "quad": [20.0, 20.0, 140.0, 20.0, 140.0, 140.0, 20.0, 140.0],
                "holder": "none",
            }
        )
    return pd.DataFrame(rows)


def test_train_two_epochs_writes_bundle(tmp_path, tiny_shards):
    out = train_corner(
        tiny_shards,
        empty_pseudo(),
        tmp_path / "m",
        input_px=128,
        epochs=2,
        batch_size=4,
        backbone_factory=TinyBackbone,
    )
    cfg = json.loads((out / "config.json").read_text())
    m = json.loads((out / "metrics.json").read_text())
    assert (out / "model.pt").exists() and cfg["input_px"] == 128 and len(m) == 2
    assert {"train_loss", "val_loss", "val_median_px"} <= set(m[0])


def test_flip_keeps_corner_order():
    sample = CornerSample(
        image=np.zeros((100, 100, 3), np.uint8),
        quad=np.array([[10, 10], [90, 10], [90, 90], [10, 90]], np.float32),
        holder="none",
        n_cards=1,
        in_frame=np.ones(4, bool),
    )
    _img, quad = flip_sample(sample)
    assert np.allclose(quad, order_quad(quad))
    assert np.allclose(quad, [[9, 10], [89, 10], [89, 90], [9, 90]])


def test_pseudo_rows_get_pseudo_weight(tmp_path, tiny_shards, pseudo_two_rows):
    ds = build_dataset(tiny_shards, pseudo_two_rows, input_px=128, pseudo_weight=0.5)
    assert len(ds) == 14
    assert sorted({float(ds[i]["weight"]) for i in range(len(ds))}) == [0.5, 1.0]


def test_rotation_keeps_quad_order():
    from cardlab.cornertrain import rotate_sample

    sample = CornerSample(
        image=np.zeros((100, 120, 3), np.uint8),
        quad=np.array([[10, 10], [100, 10], [100, 90], [10, 90]], np.float32),
        holder="none",
        n_cards=1,
        in_frame=np.ones(4, bool),
    )
    for k in range(4):
        image, quad = rotate_sample(sample, k)
        assert image.shape[:2] == ((120, 100) if k % 2 else (100, 120))
        assert np.allclose(quad, order_quad(quad))
