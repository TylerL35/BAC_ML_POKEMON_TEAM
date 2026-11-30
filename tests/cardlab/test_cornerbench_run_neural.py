"""Task 6: ``run_bench`` sweeps the benchmark photos in one registration mode."""
import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.cornerbench import run_bench
from cardlab.cornerfind import CornerPrediction
from cardlab.synth import place, render_card


class FakeFinder:
    name = "fake"
    checkpoint = "fake"

    def __init__(self, quads):
        self.quads = quads
        self.calls = 0

    def predict(self, img):
        self.calls += 1
        return CornerPrediction(self.quads[self.calls - 1], "none", 1, np.ones(4, bool), 1.0)


def _bench(tmp_path, n=6):
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.photos_dir.mkdir(parents=True)
    rows, measured, quads = [], [], []
    for i in range(n):
        scene = place(render_card(art_seed=i), canvas=(1800, 1800))
        path = settings.photos_dir / f"b{i}.png"
        cv2.imwrite(str(path), scene.image)
        rows.append(
            {
                "photo_id": f"b{i}",
                "sha256": f"sha{i}",
                "holder": "none",
                "quad": [float(v) for v in scene.quad.reshape(-1)],
            }
        )
        measured.append(
            {"photo_id": f"b{i}", "local_path": str(path), "card_id": "sv01-253"}
        )
        quads.append(scene.quad.astype(np.float32))
    settings.corner_bench_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(settings.corner_bench_path, index=False)
    settings.photos_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(measured).to_parquet(settings.measured_path, index=False)
    return settings, quads


def test_run_bench_reports_every_row_and_parity(tmp_path):
    settings, quads = _bench(tmp_path)
    result = run_bench(settings, FakeFinder(quads), "first")
    assert result["all"]["n"] == 6
    assert isinstance(result["parity"], dict) and set(result["parity"]) == {"none"}
    assert result["all"]["median_mm"] < 1.0


def test_run_bench_rules_mode_needs_no_finder(tmp_path):
    settings, _ = _bench(tmp_path)
    result = run_bench(settings, None, "rules")
    assert result["all"]["n"] == 6 and result["rescued"] == 0
