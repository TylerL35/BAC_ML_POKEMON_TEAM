# tests/cardlab/test_train_grader_cli.py
"""``cardlab train-grader`` trains on whichever embedding caches are present.

The command must not hard-require both encoders: a missing (empty) cache for one
model is skipped with a short message, and when no cache exists it still trains
the measure-only grader. These tests drive the real Typer command against a tiny
tmp data root, no downloads, no real data.
"""
import json

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from cardlab import cli
from cardlab.config import Settings
from cardlab.embed import _INDEX_COLUMNS, _safe_model_name
from cardlab.grader import GraderBundle
from cardlab.regions import REGION_NAMES

_KIND = {
    **{c: "corner" for c in ("corner_tl", "corner_tr", "corner_bl", "corner_br")},
    **{e: "edge" for e in ("edge_t", "edge_l", "edge_r", "edge_b")},
    "surface_art": "surface",
}


def _manifest(n_cards=15, per_card=12, seed=0):
    rng = np.random.default_rng(seed)
    grades = [8.0, 9.0, 10.0]
    rows = []
    for c in range(n_cards):
        g = float(grades[c % 3])
        for i in range(per_card):
            for name in REGION_NAMES:
                rows.append({
                    "photo_id": f"p{c}-{i}",
                    "group": f"g{c}-{i}",
                    "card_id": f"sv01-{c:03d}",
                    "fold": c % 5,
                    "tile_name": name,
                    "is_back": False,
                    "gradable": True,
                    "holder": "slab",
                    "anomaly_border": rng.random(),
                    "anomaly_silhouette": rng.random(),
                    "whitening_frac": rng.random() * 0.1,
                    "outline_dev_mm": rng.random(),
                    "sharpness": 0.001 + 0.001 * rng.random(),
                    "glare_frac": 0.0,
                    "centering_lr": 0.5,
                    "centering_tb": 0.5,
                    "centering_measurable": True,
                    "px_per_mm": 14.0,
                    "label_lo": g,
                    "label_hi": g,
                    "label_source_rank": 1,
                })
    return pd.DataFrame(rows)


def _write_manifest(settings, manifest):
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(settings.dataset_dir / "manifest.parquet", index=False)


def _write_dinov3_cache(settings, manifest):
    model_dir = settings.embeddings_dir / _safe_model_name(settings.embed_model)
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for photo_id in sorted(manifest["photo_id"].unique()):
        for name in REGION_NAMES:
            rows.append({
                "photo_id": photo_id,
                "tile_name": name,
                "kind": _KIND[name],
                "sha256": f"sha-{photo_id}-{name}",
                "model_name": settings.embed_model,
                "row": len(rows),
            })
    index = pd.DataFrame(rows, columns=_INDEX_COLUMNS)
    vectors = rng.standard_normal((len(index), 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index.to_parquet(model_dir / "index.parquet", index=False)
    np.save(model_dir / "vectors.npy", vectors)


def _run(tmp_path, monkeypatch, manifest):
    settings = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    _write_manifest(settings, manifest)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    result = CliRunner().invoke(cli.app, ["train-grader"])
    return settings, result


def _bundle_metrics(settings):
    bundles = sorted(settings.models_dir.glob("grader-*"))
    assert len(bundles) == 1
    return GraderBundle.load(bundles[0]).metrics


def test_dinov3_cache_skips_missing_siglip(tmp_path, monkeypatch):
    manifest = _manifest()
    _write_dinov3_cache(Settings(_env_file=None, data_root=tmp_path), manifest)
    settings, result = _run(tmp_path, monkeypatch, manifest)

    assert result.exit_code == 0, result.output
    variants = _bundle_metrics(settings)["variants"]
    assert "measure" in variants
    assert "measure+dinov3" in variants
    assert "measure+siglip" not in variants
    assert "skipping measure+siglip" in result.output


def test_no_caches_trains_measure_only(tmp_path, monkeypatch):
    settings, result = _run(tmp_path, monkeypatch, _manifest())

    assert result.exit_code == 0, result.output
    variants = _bundle_metrics(settings)["variants"]
    assert set(variants) == {"measure"}
    assert "measure-only" in result.output
