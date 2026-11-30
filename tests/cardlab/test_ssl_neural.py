"""Task 13: self-supervised crops, defect-safe augmentation and the SSL gate."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.cornernet import TinyBackbone
from cardlab.ssl import (
    DinoSSL,
    defect_safe_augment,
    heldout_probe_metrics,
    ssl_crop_table,
    ssl_train,
)

PAL_ID = "sv02"


def manifest_rows(rows):
    return pd.DataFrame(
        [
            {
                "photo_id": f"p{i}",
                "sha256": sha,
                "card_set_id": set_id,
                "local_path": f"/photos/{i}.png",
                "tile_name": "corner_tl",
                "gradable": True,
            }
            for i, (set_id, sha) in enumerate(rows)
        ]
    )


def test_ssl_crops_exclude_test_set_sha256():
    table = ssl_crop_table(manifest_rows([("sv01", "sha_a"), (PAL_ID, "sha_a"), (PAL_ID, "sha_b")]), "sv01")
    assert set(table["sha256"]) == {"sha_b"}
    assert list(table.columns) == ["photo_id", "sha256", "local_path", "tile_name"]


def line_contrast(image: np.ndarray) -> float:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    columns = grey.mean(axis=0)
    rows = grey.mean(axis=1)
    return float(max(columns.max() - columns.min(), rows.max() - rows.min()))


def test_augment_keeps_thin_white_edge():
    tile = np.full((128, 128, 3), 120, np.uint8)
    tile[:, 61:63] = 250
    for i in range(50):
        out = defect_safe_augment(tile, np.random.default_rng(i))
        assert line_contrast(out) >= 0.8 * line_contrast(tile)


def _tiny_crops(tmp_path):
    rows = []
    rng = np.random.default_rng(0)
    for i in range(8):
        path = tmp_path / f"c{i}.png"
        cv2.imwrite(str(path), rng.integers(0, 255, (96, 96, 3), dtype=np.uint8))
        rows.append({"photo_id": f"p{i}", "sha256": f"s{i}", "local_path": str(path), "tile_name": "corner_tl"})
    return pd.DataFrame(rows)


def test_dino_loss_drops_on_tiny_run(tmp_path):
    out = ssl_train(
        _tiny_crops(tmp_path),
        tmp_path / "m",
        steps=40,
        batch_size=4,
        lr=1e-3,
        backbone_factory=TinyBackbone,
        settings=Settings(_env_file=None, data_root=tmp_path),
    )
    losses = json.loads((out / "ssl_metrics.json").read_text())
    assert losses[-1]["loss"] < losses[0]["loss"]
    assert (out / "ssl_config.json").exists()


def _distance(module: DinoSSL) -> float:
    return float(
        sum(
            (a - b).detach().pow(2).sum().item()
            for a, b in zip(module.student.parameters(), module.teacher.parameters())
        )
    )


def test_ema_update_moves_teacher_toward_student():
    model = DinoSSL(TinyBackbone, out_dim=64)
    with __import__("torch").no_grad():
        for parameter in model.student.parameters():
            parameter.add_(0.5)
    before = _distance(model)
    model.ema_update(0.9)
    assert _distance(model) < before


def separable_by_fold_table():
    rows = []
    for fold, grade in enumerate((8.0, 9.0, 10.0)):
        for i in range(10):
            feature = [0.0, 0.0, 0.0]
            feature[fold] = 1.0
            rows.append(
                {
                    "photo_id": f"f{fold}-{i}",
                    "tile_name": "corner_tl",
                    "kind": "corner",
                    "fold": fold,
                    "grade": grade,
                    "row": len(rows),
                    "x": feature,
                }
            )
    table = pd.DataFrame(rows)
    vectors = np.stack(table.pop("x").to_numpy()).astype(np.float32)
    return table, vectors


def test_heldout_probe_metrics_never_sees_own_fold():
    table, vectors = separable_by_fold_table()
    out = heldout_probe_metrics(table, vectors, Settings(_env_file=None))
    assert out["balanced"] < 0.2
    assert out["n"] == 30


def test_crop_table_keeps_only_gradable_tiles():
    manifest = manifest_rows([("sv01", "a"), (PAL_ID, "b")])
    manifest.loc[1, "gradable"] = False
    assert ssl_crop_table(manifest, "sv01").empty


def test_non_gradable_test_sha_still_excluded():
    manifest = manifest_rows([("sv01", "sha_a"), (PAL_ID, "sha_a")])
    manifest.loc[0, "gradable"] = False
    assert ssl_crop_table(manifest, "sv01").empty
