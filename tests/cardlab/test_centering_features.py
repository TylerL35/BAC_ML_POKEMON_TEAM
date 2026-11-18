# tests/cardlab/test_centering_features.py
"""Task 5: listing centering, the align-mode features and the grader --centering flag.

The tile frame and the training manifest are built the way ``test_grader.py`` builds
them (one row per photo, region and side), with Task 3's ``ctr_*`` columns added.
"""
import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from cardlab.centering import CTR_COLUMNS
from cardlab.centering_listing import listing_centering
from cardlab.cli import app
from cardlab.config import Settings
from cardlab.grader import CENTERING_EXTRA, GraderBundle, grader_features, train_grader
from cardlab.regions import REGION_NAMES
from cardlab.scorer import listing_features

#: three photos: front A (conf .7, lr .55), front B (conf .9, lr .58), back C (conf .8, lr .45).
_PHOTOS = [
    {"photo_id": "p0-0", "side": "front", "confidence": 0.70, "lr": 0.55, "tb": 0.50, "sharp": 0.0010},
    {"photo_id": "p0-1", "side": "front", "confidence": 0.90, "lr": 0.58, "tb": 0.52, "sharp": 0.0009},
    {"photo_id": "p0-2", "side": "back", "confidence": 0.80, "lr": 0.45, "tb": 0.55, "sharp": 0.0011},
]


def _same(a: float, b: float) -> bool:
    """True when both values are NaN, or when they are equal."""
    a_nan, b_nan = np.isnan(a), np.isnan(b)
    if a_nan or b_nan:
        return bool(a_nan and b_nan)
    return a == b


def _tiles(photos=None) -> pd.DataFrame:
    """One region row per photo (``REGION_NAMES``), carrying that photo's ``ctr_*`` values."""
    photos = _PHOTOS if photos is None else photos
    rows = []
    for photo in photos:
        for index, name in enumerate(REGION_NAMES):
            rows.append({
                "photo_id": photo["photo_id"], "tile_name": name,
                "is_back": photo["side"] == "back", "gradable": True, "holder": "none",
                "anomaly_border": 0.1, "anomaly_silhouette": 0.1, "whitening_frac": 0.01,
                "outline_dev_mm": 0.1, "sharpness": photo["sharp"] + 0.00001 * index,
                "glare_frac": 0.0,
                "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True,
                "px_per_mm": 14.0,
                "ctr_side": photo["side"], "ctr_lr": photo["lr"], "ctr_tb": photo["tb"],
                "ctr_borders_mm": (0.0, 0.0, 0.0, 0.0), "ctr_method": "align",
                "ctr_confidence": photo["confidence"], "ctr_reason": None,
                "ctr_affine": None, "ctr_rot180": False, "ctr_ms": 1.0,
            })
    return pd.DataFrame(rows)


def _manifest(n_cards=15, per_card=12, seed=0) -> pd.DataFrame:
    """``test_grader.py``'s manifest, with both sides and the ``ctr_*`` columns added."""
    rng = np.random.default_rng(seed)
    rows = []
    grades = [8.0, 9.0, 10.0]
    for c in range(n_cards):
        for i in range(per_card):
            g = float(rng.choice(grades))
            for side in ("front", "back"):
                for name in REGION_NAMES:
                    rows.append({
                        "photo_id": f"p{c}-{i}", "group": f"g{c}-{i}", "card_id": f"sv01-{c:03d}",
                        "fold": c % 5, "tile_name": name, "is_back": side == "back",
                        "gradable": True, "holder": "slab",
                        "anomaly_border": rng.random(), "anomaly_silhouette": rng.random(),
                        "whitening_frac": rng.random() * 0.1, "outline_dev_mm": rng.random(),
                        "sharpness": 0.001 + 0.001 * rng.random(), "glare_frac": 0.0,
                        "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True,
                        "px_per_mm": 14.0,
                        "ctr_side": side, "ctr_lr": 0.58 if side == "front" else 0.45,
                        "ctr_tb": 0.5, "ctr_borders_mm": (0.0, 0.0, 0.0, 0.0),
                        "ctr_method": "align", "ctr_confidence": 0.9, "ctr_reason": None,
                        "ctr_affine": None, "ctr_rot180": False, "ctr_ms": 1.0,
                        "label_lo": g, "label_hi": g, "label_source_rank": 1,
                    })
    return pd.DataFrame(rows)


@pytest.fixture
def tiles():
    return _tiles()


@pytest.fixture
def manifest():
    return _manifest()


def test_listing_centering_picks_highest_confidence_per_side(tiles):
    got = listing_centering(tiles)
    assert (got["front_lr"], got["front_conf"], got["back_lr"]) == (0.58, 0.9, 0.45)


def test_listing_centering_without_ctr_columns_is_nan(tiles):
    assert all(np.isnan(v) for v in listing_centering(tiles.drop(columns=CTR_COLUMNS)).values())


def test_listing_centering_breaks_confidence_ties_by_sharpness():
    photos = [
        {"photo_id": "a", "side": "front", "confidence": 0.8, "lr": 0.55, "tb": 0.5, "sharp": 0.0010},
        {"photo_id": "b", "side": "front", "confidence": 0.8, "lr": 0.60, "tb": 0.5, "sharp": 0.0020},
    ]
    got = listing_centering(_tiles(photos))
    assert (got["front_lr"], got["front_conf"]) == (0.60, 0.8)


def test_listing_centering_ignores_photos_without_a_finite_lr():
    photos = [
        {"photo_id": "a", "side": "front", "confidence": 0.99, "lr": float("nan"), "tb": 0.5, "sharp": 0.002},
        {"photo_id": "b", "side": "front", "confidence": 0.60, "lr": 0.55, "tb": 0.5, "sharp": 0.001},
    ]
    got = listing_centering(_tiles(photos))
    assert (got["front_lr"], got["front_conf"]) == (0.55, 0.60)


def test_edge_mode_is_unchanged_and_align_only_moves_centering(tiles):
    edge, default, align = (
        listing_features(tiles, "edge"), listing_features(tiles), listing_features(tiles, "align")
    )
    assert edge.keys() == default.keys() and all(_same(edge[k], default[k]) for k in edge)
    assert align["centering_lr_dev"] == pytest.approx(0.08)
    assert all(_same(edge[k], align[k]) for k in edge if not k.startswith("centering_"))
    with pytest.raises(ValueError):
        listing_features(tiles, "bogus")


def test_grader_features_back_columns(tiles):
    assert grader_features(tiles, False, "align")["back_centering_lr_dev"] == pytest.approx(0.05)
    assert np.isnan(grader_features(tiles, False, "edge")["back_centering_lr_dev"])


def test_bundle_keeps_centering_and_old_bundles_load_as_edge(tmp_path, manifest):
    settings = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    b = train_grader(manifest, settings, nn={}, probes={}, centering="align")
    assert b.centering == "align" and set(CENTERING_EXTRA) <= set(b.feature_columns)
    b.save(tmp_path / "g")
    assert GraderBundle.load(tmp_path / "g").centering == "align"
    refs = json.loads((tmp_path / "g" / "refs.json").read_text())
    refs.pop("centering")
    (tmp_path / "g" / "refs.json").write_text(json.dumps(refs))
    assert GraderBundle.load(tmp_path / "g").centering == "edge"


def test_cli_rejects_unknown_centering():
    assert CliRunner().invoke(app, ["train-grader", "--centering", "bogus"]).exit_code == 2


def test_cli_defaults_to_align_and_appends_the_tag(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=5)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    _manifest(n_cards=15, per_card=1).to_parquet(
        settings.dataset_dir / "manifest.parquet", index=False
    )
    monkeypatch.setattr("cardlab.cli.get_settings", lambda: settings)

    result = CliRunner().invoke(app, ["train-grader", "--tag", "smoke"])

    assert result.exit_code == 0, result.output
    bundles = sorted(settings.models_dir.glob("grader-*-smoke"))
    assert len(bundles) == 1
    bundle = GraderBundle.load(bundles[0])
    assert bundle.centering == "align"
    assert set(CENTERING_EXTRA) <= set(bundle.feature_columns)
