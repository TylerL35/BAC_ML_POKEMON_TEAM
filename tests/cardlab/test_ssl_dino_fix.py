"""Fix plan Task 3: ssl-train self-distils DINO into a trainable, saveable backbone."""
import json
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from cardlab import cli
from cardlab.config import Settings
from cardlab.cornernet import HfBackbone, TinyBackbone
from cardlab.embed import DinoV3Encoder, _dino_input, _pooled, _unit_rows
from cardlab.ssl import ssl_train
from tests.cardlab.tiny_hf import tiny_convnext


def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, data_root=tmp_path)


def tiny_crop_table(tmp_path, n=16) -> pd.DataFrame:
    """``n`` random 96-px PNG crops on disk (no registration, so the whole image is used)."""
    directory = tmp_path / "crops"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        path = directory / f"crop-{i}.png"
        assert cv2.imwrite(str(path), rng.integers(0, 255, (96, 96, 3), dtype=np.uint8))
        rows.append(
            {
                "photo_id": f"p{i}",
                "sha256": f"s{i}",
                "local_path": str(path),
                "tile_name": "corner_tl",
            }
        )
    return pd.DataFrame(rows)


def read_one_crop(crops: pd.DataFrame) -> np.ndarray:
    return cv2.imread(str(crops.iloc[0]["local_path"]), cv2.IMREAD_COLOR)


def trainable_tiny() -> HfBackbone:
    return HfBackbone(tiny_convnext(), trainable=True)


class FrozenTinyEncoder:
    """The tiny ConvNeXt at its seeded initialisation, pooled exactly like ``DinoV3Encoder``."""

    def __init__(self):
        self.model = tiny_convnext().eval()

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        batch = torch.from_numpy(np.stack([_dino_input(image) for image in images]))
        with torch.no_grad():
            output = self.model(pixel_values=batch)
        return _unit_rows(_pooled(output, "tiny-convnext"))


def run_ssl(tmp_path, **overrides) -> Path:
    kwargs = dict(
        steps=8,
        batch_size=4,
        backbone_factory=trainable_tiny,
        settings=settings(tmp_path),
        device="cpu",
    )
    kwargs.update(overrides)
    return ssl_train(tiny_crop_table(tmp_path), tmp_path / "ssl", **kwargs)


def test_ssl_end_to_end_tiny_hf(tmp_path):
    crops = tiny_crop_table(tmp_path, n=16)
    out = ssl_train(
        crops,
        tmp_path / "ssl",
        steps=8,
        batch_size=4,
        backbone_factory=trainable_tiny,
        settings=settings(tmp_path),
        device="cpu",
    )
    assert (out / "config.json").exists()
    enc_new = DinoV3Encoder(str(out), device="cpu")
    enc_old = FrozenTinyEncoder()  # same tiny init, untrained
    crop = read_one_crop(crops)
    assert not np.allclose(enc_new.embed([crop]), enc_old.embed([crop]), atol=1e-6)


def test_ssl_metrics_report_teacher_std(tmp_path):
    out = run_ssl(tmp_path)
    m = json.loads((out / "ssl_metrics.json").read_text())
    assert set(m[-1]) == {"step", "loss", "teacher_std", "teacher_entropy"}
    assert np.isfinite(m[-1]["loss"])
    assert np.isfinite(m[-1]["teacher_std"])
    assert np.isfinite(m[-1]["teacher_entropy"])
    assert json.loads((out / "ssl_config.json").read_text())["objective"] == "dino"


def test_ssl_train_refuses_unsaveable_backbone(tmp_path):
    with pytest.raises(TypeError, match="save_pretrained"):
        ssl_train(
            tiny_crop_table(tmp_path),
            tmp_path / "ssl",
            steps=2,
            batch_size=2,
            backbone_factory=TinyBackbone,
            settings=settings(tmp_path),
            device="cpu",
        )


BUNDLE = "ssl-adapted"


def write_bundle_with_metrics(tmp_path, teacher_std: float) -> Path:
    out = tmp_path / BUNDLE
    out.mkdir(parents=True, exist_ok=True)
    metrics = [
        {"step": 0, "loss": 1.0, "teacher_std": teacher_std, "teacher_entropy": 1.0},
        {"step": 7, "loss": 0.9, "teacher_std": teacher_std, "teacher_entropy": 1.0},
    ]
    (out / "ssl_metrics.json").write_text(json.dumps(metrics))
    (out / "ssl_config.json").write_text(json.dumps({"objective": "dino"}))
    return out


class _FakeEncoder:
    """Stands in for ``DinoV3Encoder``; only its directory name reaches the cache helpers."""

    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device


def run_gate_with_fake_encoders(tmp_path, adapted_better: bool) -> None:
    """Run ``ssl-gate`` with the embedding work faked away (offline, no downloads)."""
    config = settings(tmp_path)
    config.dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"photo_id": []}).to_parquet(
        config.dataset_dir / "manifest.parquet", index=False
    )

    def fake_metrics(table, vectors, probe_settings):
        if "adapted" not in str(vectors):
            return {"balanced": 0.5, "log_loss": 0.9, "n": 10}
        if adapted_better:
            return {"balanced": 0.9, "log_loss": 0.1, "n": 10}
        return {"balanced": 0.1, "log_loss": 5.0, "n": 10}

    with (
        mock.patch.object(cli, "get_settings", lambda: config),
        mock.patch("cardlab.embed.DinoV3Encoder", _FakeEncoder),
        mock.patch("cardlab.embed.run", lambda *args, **kwargs: None),
        mock.patch("cardlab.embed._model_dir", lambda settings, name: Path(str(name))),
        mock.patch("cardlab.embed._load_index", lambda path: path),
        mock.patch("cardlab.embed._load_vectors", lambda path: str(path)),
        mock.patch("cardlab.probe.training_table", lambda index, manifest: None),
        mock.patch("cardlab.ssl.heldout_probe_metrics", fake_metrics),
    ):
        cli.ssl_gate(model_path=tmp_path / BUNDLE)


def test_gate_flags_collapse(tmp_path, capsys):
    write_bundle_with_metrics(tmp_path, teacher_std=0.0)
    run_gate_with_fake_encoders(tmp_path, adapted_better=True)
    out = capsys.readouterr().out
    assert "teacher_std: 0.0" in out
    assert "COLLAPSED" in out
    assert "ADOPT" not in out


def test_gate_adopts_when_teacher_has_not_collapsed(tmp_path, capsys):
    write_bundle_with_metrics(tmp_path, teacher_std=0.05)
    run_gate_with_fake_encoders(tmp_path, adapted_better=True)
    out = capsys.readouterr().out
    assert "COLLAPSED" not in out
    assert "ADOPT" in out


def write_bundle(tmp_path, metrics_text: str) -> Path:
    out = tmp_path / BUNDLE
    out.mkdir(parents=True, exist_ok=True)
    (out / "ssl_metrics.json").write_text(metrics_text)
    (out / "ssl_config.json").write_text(json.dumps({"objective": "dino"}))
    return out


def test_gate_flags_nan_teacher_std_as_collapsed(tmp_path, capsys):
    write_bundle(
        tmp_path,
        json.dumps(
            [
                {"step": 0, "loss": 1.0, "teacher_std": 0.05, "teacher_entropy": 1.0},
                {
                    "step": 7,
                    "loss": float("nan"),
                    "teacher_std": float("nan"),
                    "teacher_entropy": 1.0,
                },
            ]
        ),
    )
    run_gate_with_fake_encoders(tmp_path, adapted_better=True)
    out = capsys.readouterr().out
    assert "teacher_std: nan" in out
    assert "COLLAPSED" in out
    assert "ADOPT" not in out


def test_gate_flags_missing_teacher_std_as_collapsed(tmp_path, capsys):
    write_bundle(
        tmp_path,
        json.dumps([{"step": 7, "loss": 0.9, "teacher_entropy": 1.0}]),
    )
    run_gate_with_fake_encoders(tmp_path, adapted_better=True)
    out = capsys.readouterr().out
    assert "teacher_std: None" in out
    assert "COLLAPSED" in out
    assert "ADOPT" not in out


def test_gate_fails_closed_on_malformed_metrics(tmp_path, capsys):
    write_bundle(tmp_path, '[{"step": 7, "loss": 0.9, "teacher_std": 0.05')
    run_gate_with_fake_encoders(tmp_path, adapted_better=True)
    captured = capsys.readouterr()
    assert "COLLAPSED" in captured.out
    assert "ADOPT" not in captured.out
    assert "Traceback" not in captured.err
