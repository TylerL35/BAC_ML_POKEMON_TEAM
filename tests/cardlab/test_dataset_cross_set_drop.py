"""`dataset.run(drop_cross_set_duplicates=...)`: exclude the train-only side of a shared group.

The pod hit the cross-set leak guard with 22 physical groups holding sv01 (test) photos and
`train_only` photos. The owner-approved fix is an opt-in flag that drops the `train_only`
rows of a shared `group` -- never of a shared `sha256`/`phash_cluster` (the same photo) and
never a `train_only` row that carries a fold (an assignment bug). The default stays a raise.
"""
import pandas as pd
import pytest

from cardlab.config import Settings
from cardlab.dataset import run as dataset_run
from cardlab.sets import SETS

PAL_ID = next(set_id for set_id, info in SETS.items() if info.code == "PAL")


def _measured(cards, prefix="p", start=0, set_ids=None):
    """One row per card: unique keys, so only the keys a test shares join rows."""
    rows = []
    for i, card in enumerate(cards):
        n = start + i
        rows.append(
            {
                "photo_id": f"{prefix}{n}",
                "item_group": f"{prefix}item{n}",
                "sha256": f"{prefix}sha{n}",
                "phash": f"{n:016x}",
                "psa_cert": None,
                "card_id": card,
                "card_set_id": set_ids[i] if set_ids else "sv01",
                "card_local_id": card.split("-")[-1],
                "title": "x",
                "match_confidence": "high",
                "grader": "PSA",
                "grade_raw": 9.0 + (n % 2),
                "grade_source": "title",
                "raw_condition": None,
                "label_source_rank": 1,
                "holder": "slab",
                "is_back": False,
                "px_per_mm": 14.0,
            }
        )
    return pd.DataFrame(rows)


def _corpus(*frames):
    return pd.concat(frames, ignore_index=True)


def _sv01(n=6):
    return _measured([f"sv01-{i:03d}" for i in range(n)])


def _train_only(n=1, prefix="o", start=0):
    return _measured(
        [f"{PAL_ID}-{i:03d}" for i in range(n)],
        prefix=prefix,
        start=start,
        set_ids=[PAL_ID] * n,
    )


def _run(data_root, measured, **kwargs):
    """Write the two input frames under `data_root` and run the real `dataset.run`."""
    settings = Settings(_env_file=None, data_root=data_root)
    settings.cardlab_dir.mkdir(parents=True, exist_ok=True)
    measured.to_parquet(settings.measured_path, index=False)
    pd.DataFrame({"photo_id": measured["photo_id"], "gradable": True}).to_parquet(
        settings.scores_path, index=False
    )
    return settings, dataset_run(settings, **kwargs)


def _shared_group(measured):
    """`measured` with the train-only row moved into the first sv01 photo's physical group."""
    frame = measured.copy()
    frame.loc[frame["card_set_id"] != "sv01", "item_group"] = frame.loc[0, "item_group"]
    return frame


def test_shared_group_flag_drops_only_the_train_only_side(tmp_path):
    measured = _shared_group(_corpus(_sv01(), _train_only()))
    settings, paths = _run(tmp_path, measured, drop_cross_set_duplicates=True)
    manifest = pd.read_parquet(paths["manifest"])
    shared = manifest.loc[manifest["photo_id"] == "p0", "group"].unique()
    assert len(shared) == 1
    assert manifest["photo_id"].is_unique
    # the train-only photo of the shared group is gone, the sv01 photo survives
    assert "o0" not in set(manifest["photo_id"])
    assert "p0" in set(manifest["photo_id"])
    kept_train_only = manifest.loc[manifest["train_only"].astype(bool)]
    assert not bool((kept_train_only["group"] == shared[0]).any())
    # every other row keeps its train_only/fold semantics
    test_rows = manifest.loc[~manifest["train_only"].astype(bool)]
    assert bool(test_rows["fold"].notna().all())
    assert bool(kept_train_only["fold"].isna().all())
    # the surviving sv01 photo keeps its label block
    row = manifest[manifest["photo_id"] == "p0"].iloc[0]
    assert float(row["label_lo"]) == float(row["label_hi"]) == 9.0


def test_shared_sha256_still_raises_with_the_flag_on(tmp_path):
    measured = _corpus(_sv01(), _train_only())
    measured.loc[measured["card_set_id"] != "sv01", "sha256"] = measured.loc[0, "sha256"]
    with pytest.raises(ValueError, match="sha256"):
        _run(tmp_path, measured, drop_cross_set_duplicates=True)


def test_train_only_row_carrying_a_fold_still_raises_with_the_flag_on(tmp_path, monkeypatch):
    import cardlab.dataset as dataset_module

    real_build_manifest = dataset_module.build_manifest

    def build_and_misfold(*args, **kwargs):
        manifest = real_build_manifest(*args, **kwargs)
        manifest.loc[manifest["train_only"].astype(bool).idxmax(), "fold"] = 0
        return manifest

    monkeypatch.setattr(dataset_module, "build_manifest", build_and_misfold)
    measured = _corpus(_sv01(), _train_only())
    with pytest.raises(ValueError, match="fold"):
        _run(tmp_path, measured, drop_cross_set_duplicates=True)


def test_shared_group_still_raises_by_default(tmp_path, capsys):
    measured = _shared_group(_corpus(_sv01(), _train_only()))
    with pytest.raises(ValueError, match="group"):
        _run(tmp_path, measured)
    assert "dropped" not in capsys.readouterr().out


def test_no_leaks_flag_on_matches_flag_off(tmp_path):
    measured = _corpus(_sv01(), _train_only())
    _, off = _run(tmp_path / "off", measured)
    _, on = _run(tmp_path / "on", measured, drop_cross_set_duplicates=True)
    quiet = pd.read_parquet(off["manifest"])
    opted_in = pd.read_parquet(on["manifest"])
    pd.testing.assert_frame_equal(opted_in, quiet)
