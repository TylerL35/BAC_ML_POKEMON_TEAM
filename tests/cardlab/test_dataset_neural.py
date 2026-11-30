"""Task 11: re-matching, train_only rows, frozen sv01 folds and cross-set leaks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardlab.config import Settings
from cardlab.dataset import (
    always9_baseline,
    find_cross_set_leaks,
    run as dataset_run,
)
from cardlab.grader import train_grader
from cardlab.regions import REGION_NAMES
from cardlab.sets import SETS
from cardlab.sources import rematch_card

PAL_ID = next(set_id for set_id, info in SETS.items() if info.code == "PAL")


def _measured(cards, prefix="p", other=False):
    rows = []
    for i, card in enumerate(cards):
        pid = f"{prefix}{i}"
        rows.append(
            {
                "photo_id": pid,
                "item_group": f"{prefix}item{i}",
                "sha256": f"{prefix}sha{i}",
                "phash": f"{i:016x}",
                "psa_cert": None,
                "card_id": card,
                "card_set_id": "sv01" if not other else PAL_ID,
                "card_local_id": card.split("-")[-1],
                "title": "x",
                "match_confidence": "high",
                "grader": "PSA",
                "grade_raw": 9.0 + (i % 2),
                "grade_source": "title",
                "raw_condition": None,
                "label_source_rank": 1,
                "holder": "slab",
                "is_back": False,
                "px_per_mm": 14.0,
            }
        )
    return pd.DataFrame(rows)


def run_dataset(tmp_path, measured):
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.cardlab_dir.mkdir(parents=True, exist_ok=True)
    measured.to_parquet(settings.measured_path, index=False)
    pd.DataFrame({"photo_id": measured["photo_id"], "gradable": True}).to_parquet(
        settings.scores_path, index=False
    )
    dataset_run(settings)
    return settings


def read_splits(tmp_path):
    return json.loads(
        (Path(tmp_path) / "cardlab" / "dataset" / "splits.json").read_text()
    )


def sv01_cards(n=30):
    return [f"sv01-{i:03d}" for i in range(n)]


def test_rematch_card():
    scope = pd.DataFrame(
        {"card_id": ["sv01-254", f"{PAL_ID}-254"], "set_id": ["sv01", PAL_ID], "local_id": ["254", "254"]}
    )
    assert rematch_card("Iono 254/193 Paldea Evolved PSA 10", scope) == f"{PAL_ID}-254"
    assert rematch_card("Pokemon Miraidon SVP 013 Promo PSA 9", scope) is None
    assert rematch_card("Iono 254/193 Paldea Evolved Obsidian Flames PSA 10", scope) is None


def test_sv01_folds_survive_row_reordering(tmp_path):
    run_dataset(tmp_path, _measured(sv01_cards()))
    first = read_splits(tmp_path)
    shuffled = _measured(sv01_cards()).sample(frac=1.0, random_state=3).reset_index(drop=True)
    other = _measured([f"{PAL_ID}-{i:03d}" for i in range(3)], prefix="o", other=True)
    run_dataset(tmp_path, pd.concat([shuffled, other], ignore_index=True))
    assert read_splits(tmp_path) == first
    assert len(first["by_card"]) == 30


def test_other_set_rows_are_train_only(tmp_path):
    other = _measured([f"{PAL_ID}-{i:03d}" for i in range(3)], prefix="o", other=True)
    settings = run_dataset(tmp_path, pd.concat([_measured(sv01_cards()), other], ignore_index=True))
    manifest = pd.read_parquet(settings.dataset_dir / "manifest.parquet")
    train = manifest[manifest["card_set_id"] != "sv01"]
    mine = manifest[manifest["card_set_id"] == "sv01"]
    assert bool(train["train_only"].all()) and bool(train["fold"].isna().all())
    assert not bool(mine["train_only"].any())


def test_frozen_split_missing_card_raises(tmp_path):
    run_dataset(tmp_path, _measured(sv01_cards(10)))
    more = pd.concat(
        [_measured(sv01_cards(10)), _measured(["sv01-999"], prefix="z")], ignore_index=True
    )
    with pytest.raises(ValueError, match="sv01-999"):
        run_dataset(tmp_path, more)


def _manifest_rows():
    return pd.DataFrame(
        {
            "photo_id": ["a", "b", "c"],
            "group": [0, 1, 2],
            "sha256": ["s1", "s1", "s3"],
            "phash_cluster": [0, 1, 2],
            "fold": pd.array([0, pd.NA, 1], dtype="Int64"),
            "train_only": [False, True, False],
            "card_set_id": ["sv01", PAL_ID, "sv01"],
        }
    )


def test_cross_set_leak_detected():
    leaks = find_cross_set_leaks(_manifest_rows(), "sv01")
    assert list(leaks["kind"]) == ["sha256"]
    assert list(leaks["key"]) == ["s1"]


def test_train_only_row_with_a_fold_is_a_leak():
    rows = _manifest_rows()
    rows.loc[1, "fold"] = 2
    leaks = find_cross_set_leaks(rows, "sv01")
    assert "fold" in set(leaks["kind"])


def _grader_manifest(n_cards=15, per_card=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cards):
        for i in range(per_card):
            g = float(rng.choice([8.0, 9.0, 10.0]))
            border = (10 - g) / 2 + rng.normal(0, 0.02)
            for name in REGION_NAMES:
                rows.append(
                    {
                        "photo_id": f"p{c}-{i}",
                        "group": f"g{c}-{i}",
                        "card_id": f"sv01-{c:03d}",
                        "card_set_id": "sv01",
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
                    }
                )
    return pd.DataFrame(rows)


def test_existing_grader_ignores_train_only():
    settings = Settings(_env_file=None, grader_min_per_grade=20)
    mine = _grader_manifest()
    other = mine.copy()
    other["photo_id"] = "x" + other["photo_id"].astype(str)
    other["group"] = "x" + other["group"].astype(str)
    other["card_set_id"] = PAL_ID
    other["fold"] = pd.NA
    with_other = train_grader(pd.concat([mine, other], ignore_index=True), settings)
    without = train_grader(mine, settings)
    assert with_other.metrics["variants"][with_other.variant]["n_per_grade"] == without.metrics[
        "variants"
    ][without.variant]["n_per_grade"]


def test_always9_baseline():
    manifest = pd.DataFrame(
        {
            "group": [0, 1, 2, 3],
            "fold": [0, 1, 2, 3],
            "train_only": [False] * 4,
            "label_lo": [8.0, 9.0, 9.0, 10.0],
            "label_hi": [8.0, 9.0, 9.0, 10.0],
        }
    )
    out = always9_baseline(manifest)
    assert out["exact"] == 0.5 and out["n"] == 4
    assert out["per_grade"] == {8.0: 1, 9.0: 2, 10.0: 1}
