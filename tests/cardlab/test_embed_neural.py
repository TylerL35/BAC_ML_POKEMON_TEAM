"""Task 12: ``embed --model-path`` keeps adapted vectors in their own cache."""
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

import cardlab.embed as embed_module
from cardlab.cli import app
from cardlab.config import Settings

runner = CliRunner()


class FakeEncoder:
    def __init__(self, model_name):
        self.model_name = model_name
        self.device = None

    def embed(self, images):
        return None


def test_model_path_uses_its_own_cache_directory(tmp_path, monkeypatch):
    captured = {}

    def fake_encoder(model_name, device=None):
        return FakeEncoder(model_name)

    def fake_run(settings, encoder, limit=None):
        captured["model_name"] = encoder.model_name
        path = embed_module._model_dir(settings, encoder.model_name) / "index.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"photo_id": [], "tile_name": []}).to_parquet(path, index=False)
        return path, 0, 0

    monkeypatch.setattr(embed_module, "DinoV3Encoder", fake_encoder)
    monkeypatch.setattr(embed_module, "run", fake_run)
    monkeypatch.setenv("CARDLAB_DATA_ROOT", str(tmp_path))
    model_dir = tmp_path / "models" / "ssl-dinov3-2026-12-01"
    result = runner.invoke(app, ["embed", "--model-path", str(model_dir)])
    assert result.exit_code == 0, result.output
    assert captured["model_name"] == str(model_dir)
    settings = Settings(_env_file=None, data_root=tmp_path)
    assert "ssl-dinov3-2026-12-01" in embed_module._model_dir(settings, captured["model_name"]).name


def test_model_and_model_path_are_mutually_exclusive(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDLAB_DATA_ROOT", str(tmp_path))
    result = runner.invoke(
        app, ["embed", "--model", "siglip", "--model-path", str(tmp_path / "m")]
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()
