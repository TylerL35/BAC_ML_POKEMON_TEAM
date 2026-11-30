"""Task 5 (train_grader amendment): the shipped grader exposes its held-out predictions.

``GraderBundle.heldout`` is a frame with one row per trained physical-card group and
the columns ``group, pred`` -- the chosen variant's out-of-fold prediction -- so
``compare_shipped`` can join GraderNet's oof to the shipped grader on the same groups.
The addition must not change any existing output: the saved bundle is untouched, only
the in-memory bundle gains a field.
"""
import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.grader import train_grader
from cardlab.regions import REGION_NAMES

S = Settings(_env_file=None, grader_min_per_grade=20)


def _manifest(n_cards=15, per_card=12, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    grades = [8.0, 9.0, 10.0]
    rows = []
    for c in range(n_cards):
        for i in range(per_card):
            g = float(rng.choice(grades))
            border = (10 - g) / 2 + rng.normal(0, 0.02)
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
                    "anomaly_border": border,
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
                    "nn_p10": float(g == 10.0) * 0.8 + 0.1,
                    "nn_grade": g + rng.normal(0, 0.2),
                })
    return pd.DataFrame(rows)


def _nn(manifest: pd.DataFrame) -> dict:
    cols = manifest[["nn_p10", "nn_grade"]].assign(nn_p8=np.nan, nn_p9=np.nan)
    return {"dinov3": {k: cols for k in [0, 1, 2, 3, 4, "final"]}}


def test_train_grader_exposes_per_group_heldout_predictions():
    manifest = _manifest()
    bundle = train_grader(manifest, S, nn=_nn(manifest))

    assert bundle.heldout is not None
    assert list(bundle.heldout.columns) == ["group", "pred"]
    assert len(bundle.heldout) == manifest["group"].nunique()
    assert bundle.heldout["pred"].isin([8.0, 9.0, 10.0]).all()
    assert sorted(bundle.heldout["group"]) == sorted(manifest["group"].unique())


def test_loaded_bundle_defaults_heldout_to_none(tmp_path):
    """The saved bundle is unchanged: load never reads a heldout frame."""
    from cardlab.grader import GraderBundle

    manifest = _manifest()
    bundle = train_grader(manifest, S, nn=_nn(manifest))
    bundle.save(tmp_path / "g")
    assert GraderBundle.load(tmp_path / "g").heldout is None
