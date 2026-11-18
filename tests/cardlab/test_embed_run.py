"""``embed.run`` joins ``registered.parquet``'s geometry before embedding.

``measured.parquet`` is deliberately lean (``MEASURED_CARRY`` only), so ``from_row``
cannot rebuild a quad from it alone; the geometry columns live in
``registered.parquet`` and ``run`` must attach them by ``photo_id``. These tests build
a tiny tmp data root (no downloads, no real data) and drive ``run`` with the
``FakeEncoder``.
"""
import cv2
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.embed import run
from cardlab.pipeline import photo_columns, process_photo
from cardlab.regions import REGION_NAMES
from cardlab.synth import place, render_card
from tests.cardlab.fakes_stage2 import FakeEncoder


def _write(path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _measured_row(pid: str, sha: str, local_path, result) -> dict:
    """A ``measured.parquet`` row: carry columns only, never the stage-2 geometry."""
    columns = photo_columns(result)
    return {
        "photo_id": pid,
        "sha256": sha,
        "local_path": str(local_path),
        "grader": "PSA",
        "grade_raw": 10.0,
        "match_confidence": "high",
        "holder": columns["holder"],
        "is_back": columns["is_back"],
        "identity_score": columns["identity_score"],
        "register_quality": columns["register_quality"],
        "register_reason": columns["register_reason"],
        "register_method": columns["register_method"],
    }


def _registered_row(pid: str, result) -> dict:
    """A ``registered.parquet`` row carrying the full stage-2 geometry."""
    columns = photo_columns(result)
    return {
        "photo_id": pid,
        "quad_xy": columns["quad_xy"],
        "warp_matrix": columns["warp_matrix"],
        "native_w": columns["native_w"],
        "native_h": columns["native_h"],
        "orientation": columns["orientation"],
        "holder": columns["holder"],
        "is_back": columns["is_back"],
        "identity_score": columns["identity_score"],
        "aspect_error": columns["aspect_error"],
        "register_quality": columns["register_quality"],
        "register_reason": columns["register_reason"],
        "register_method": columns["register_method"],
    }


def _tile_rows(pid: str, result) -> list[dict]:
    return [
        {"photo_id": pid, "tile_name": tile["tile_name"], "gradable": True}
        for tile in result.tiles
    ]


def test_run_joins_registration_and_writes_vectors(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.photos_dir.mkdir(parents=True)

    measured_rows, registered_rows, tiles = [], [], []
    for pid, art_seed in (("p1", 1), ("p2", 2)):
        image = place(render_card(art_seed=art_seed)).image
        path = settings.photos_dir / f"{pid}.png"
        cv2.imwrite(str(path), image)
        result = process_photo(image, None, "unknown", settings)
        measured_rows.append(_measured_row(pid, f"sha-{pid}", path, result))
        registered_rows.append(_registered_row(pid, result))
        tiles += _tile_rows(pid, result)

    _write(settings.measured_path, pd.DataFrame(measured_rows))
    _write(settings.registered_path, pd.DataFrame(registered_rows))
    _write(settings.tiles_path, pd.DataFrame(tiles))

    index_path, n_photos, n_vectors = run(settings, FakeEncoder(), limit=2)
    index = pd.read_parquet(index_path)
    vectors = np.load(index_path.with_name("vectors.npy"))

    assert n_photos == 2
    assert n_vectors == 18
    assert len(index) == 18
    assert vectors.shape[0] == 18
    assert set(index.photo_id) == {"p1", "p2"}
    assert sorted(index.tile_name) == sorted(REGION_NAMES * 2)


def test_run_without_registered_returns_cleanly_with_empty_index(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.photos_dir.mkdir(parents=True)

    image = place(render_card()).image
    path = settings.photos_dir / "p1.png"
    cv2.imwrite(str(path), image)
    result = process_photo(image, None, "unknown", settings)

    _write(settings.measured_path, pd.DataFrame([_measured_row("p1", "sha-p1", path, result)]))
    _write(settings.tiles_path, pd.DataFrame(_tile_rows("p1", result)))
    # No registered.parquet: the photos must be skipped, not crash.

    index_path, n_photos, n_vectors = run(settings, FakeEncoder(), limit=2)

    assert n_photos == 1
    assert n_vectors == 0
    assert not index_path.exists()
