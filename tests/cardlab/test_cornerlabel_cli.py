# tests/cardlab/test_cornerlabel_cli.py
"""``cardlab corner-label`` must write the benchmark sample parquet it reports.

``Settings.guard_write`` only validates and resolves a path; it does not create the
file. So the command used to print "benchmark sample: N photos -> .../bench_sample.parquet"
while writing nothing, which permanently blocks ``cardlab corner-import``. These tests
drive the real Typer commands against a tiny tmp data root, no network, no real data.
"""
import json

import cv2
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from cardlab import cli
from cardlab.config import Settings

runner = CliRunner()

HOLDERS = ("none", "sleeve", "toploader", "slab")
PER_HOLDER = 120
POINTS = [[10, 10], [110, 12], [108, 150], [8, 148]]


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_root=tmp_path)


@pytest.fixture
def measured_settings(settings, monkeypatch):
    """A ``measured.parquet`` with enough rows per holder to fill the default strata."""
    settings.measured_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for holder in HOLDERS:
        for i in range(PER_HOLDER):
            path = settings.measured_path.parent / "photos" / f"{holder}-{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.zeros((200, 200, 3), np.uint8))
            failed = i >= PER_HOLDER - 20
            rows.append(
                {
                    "photo_id": f"{holder}-{i}",
                    "local_path": str(path),
                    "sha256": f"sha-{holder}-{i:03d}",
                    "holder": holder,
                    "register_reason": "aspect" if failed else None,
                    "register_method": "rules",
                    "quad": None if failed else [10.0, 10.0, 110.0, 12.0, 108.0, 150.0, 8.0, 148.0],
                    "register_quality": 0.0 if failed else 0.9,
                    "identity_score": 0.9,
                }
            )
    pd.DataFrame(rows).to_parquet(settings.measured_path, index=False)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    return settings


def test_corner_label_writes_sample_parquet(measured_settings):
    sample_path = measured_settings.corner_dir / "bench_sample.parquet"
    assert not sample_path.exists()

    result = runner.invoke(cli.app, ["corner-label"])
    assert result.exit_code == 0, result.output
    assert sample_path.exists(), result.output

    sample = pd.read_parquet(sample_path)
    assert len(sample) == 300
    assert set(sample["holder"]) == set(HOLDERS)
    assert "local_path" in sample.columns


def test_corner_label_sample_round_trips_into_corner_import(measured_settings):
    result = runner.invoke(cli.app, ["corner-label"])
    assert result.exit_code == 0, result.output

    sample = pd.read_parquet(measured_settings.corner_dir / "bench_sample.parquet")
    photo_id = str(sample.loc[0, "photo_id"])
    labels = {
        "labels": [{"photo_id": photo_id, "points": POINTS, "skip": False}],
    }
    labels_path = measured_settings.measured_path.parent / "labels.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")

    result = runner.invoke(cli.app, ["corner-import", str(labels_path)])
    assert result.exit_code == 0, result.output
    assert measured_settings.corner_bench_path.exists(), result.output
    bench = pd.read_parquet(measured_settings.corner_bench_path)
    assert list(bench["photo_id"]) == [photo_id]
