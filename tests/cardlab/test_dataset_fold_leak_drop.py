"""`dataset.run(drop_fold_leak_rows=...)`: exclude rows whose near-duplicates straddle folds.

The frozen `by_card` split cannot be re-cut, so 80 phash clusters span more than one fold.
The opt-in flag excludes the fold-carrying rows of a straddling `group`/`phash_cluster`
instead; a shared `sha256` (the same photo twice) is a data bug and still raises, as does
the default, and `train_only` rows carry no fold so they are never dropped by this flag.
"""
import json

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
                "grade_raw": 9.0,
                "grade_source": "title",
                "raw_condition": None,
                "label_source_rank": 1,
                "holder": "slab",
                "is_back": False,
                "px_per_mm": 14.0,
            }
        )
    return pd.DataFrame(rows)


def _set_phash(frame, photo_id, phash):
    frame.loc[frame["photo_id"] == photo_id, "phash"] = phash
    return frame


def _run(data_root, measured, folds, max_hamming=0, **kwargs):
    """Write the frozen split and the two input frames under `data_root`, then run for real.

    `max_hamming` is the grouping distance. The pod runs it tighter than the 6 bits the
    manifest's `phash_cluster` column uses, which is exactly how a cluster can straddle two
    folds while no physical group does.
    """
    settings = Settings(_env_file=None, data_root=data_root, phash_max_hamming=max_hamming)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    settings.frozen_splits_path.write_text(json.dumps({"by_card": folds}))
    measured.to_parquet(settings.measured_path, index=False)
    pd.DataFrame({"photo_id": measured["photo_id"], "gradable": True}).to_parquet(
        settings.scores_path, index=False
    )
    return settings, dataset_run(settings, **kwargs)


def _leaking_corpus():
    """p0/p1 share a phash cluster across folds; p4/p5 are a clean cluster in one fold.

    `gA` holds p0 (card sv01-000, fold 0) and the two sv01-001 photos, so its majority card
    is sv01-001 and the group rides in fold 1 -- which is what pushes p0 out of its own
    card's fold and makes the p0/p1 perceptual cluster straddle folds.
    """
    measured = _measured(["sv01-000", "sv01-000", "sv01-001", "sv01-001", "sv01-000", "sv01-000"])
    measured.loc[measured["photo_id"].isin(["p0", "p2", "p3"]), "item_group"] = "gA"
    _set_phash(measured, "p0", "0000000000000000")
    _set_phash(measured, "p1", "0000000000000001")
    _set_phash(measured, "p2", "0000ff0000000000")
    _set_phash(measured, "p3", "00ff000000000000")
    _set_phash(measured, "p4", "0000000000ff0000")
    _set_phash(measured, "p5", "0000000000ff0001")
    return measured


FOLDS = {"sv01-000": 0, "sv01-001": 1}


def test_flag_drops_the_rows_of_a_straddling_phash_cluster(tmp_path, capsys):
    settings, paths = _run(tmp_path, _leaking_corpus(), FOLDS, drop_fold_leak_rows=True)
    manifest = pd.read_parquet(paths["manifest"])
    photos = set(manifest["photo_id"])
    # the straddling cluster's fold-carrying rows are gone from the written manifest
    assert "p0" not in photos and "p1" not in photos
    # the clean cluster in one fold, and the other fold-carrying photos, survive
    assert {"p4", "p5"} <= photos
    assert bool(manifest["fold"].notna().all())
    assert set(manifest["photo_id"]) == {"p2", "p3", "p4", "p5"}
    assert "dropped 2 rows" in capsys.readouterr().out


def test_shared_sha256_still_raises_with_the_flag_on(tmp_path, capsys, monkeypatch):
    import cardlab.dataset as dataset_module

    real_build_manifest = dataset_module.build_manifest

    def build_and_split_a_physical_group(*args, **kwargs):
        """Force the two rows of one shared `sha256` into two folds, as a bad input would."""
        manifest = real_build_manifest(*args, **kwargs)
        manifest.loc[manifest["photo_id"] == "p0", "fold"] = 0
        manifest.loc[manifest["photo_id"] == "p1", "fold"] = 1
        return manifest

    monkeypatch.setattr(dataset_module, "build_manifest", build_and_split_a_physical_group)
    measured = _measured(["sv01-000", "sv01-001"])
    measured.loc[measured["photo_id"] == "p1", "sha256"] = measured.loc[0, "sha256"]
    with pytest.raises(ValueError, match="sha256"):
        _run(tmp_path, measured, FOLDS, drop_fold_leak_rows=True)
    assert "dropped" not in capsys.readouterr().out


def test_straddling_cluster_still_raises_by_default(tmp_path, capsys):
    with pytest.raises(ValueError, match="phash_cluster"):
        _run(tmp_path, _leaking_corpus(), FOLDS)
    assert "dropped" not in capsys.readouterr().out


def test_train_only_rows_are_never_dropped_by_the_flag(tmp_path):
    other = _measured(
        [f"{PAL_ID}-000", f"{PAL_ID}-001"], prefix="o", start=100, set_ids=[PAL_ID] * 2
    )
    measured = pd.concat([_leaking_corpus(), other], ignore_index=True)
    settings, paths = _run(tmp_path, measured, FOLDS, drop_fold_leak_rows=True)
    manifest = pd.read_parquet(paths["manifest"])
    kept = manifest.loc[manifest["train_only"].astype(bool)]
    assert set(kept["photo_id"]) == {"o100", "o101"}
    assert bool(kept["fold"].isna().all())
    # the fold leak itself was still resolved by dropping the test-set side
    test_rows = manifest.loc[manifest["fold"].notna()]
    per_cluster = test_rows.groupby("phash_cluster")["fold"].nunique()
    assert not bool((per_cluster > 1).any())


def test_no_leaks_flag_on_matches_flag_off(tmp_path):
    measured = _measured([f"sv01-{i:03d}" for i in range(5)])
    for n in range(5):
        _set_phash(measured, f"p{n}", f"{n * 0x1000:016x}")
    folds = {f"sv01-{i:03d}": i for i in range(5)}
    _, off = _run(tmp_path / "off", measured, folds, max_hamming=6)
    _, on = _run(tmp_path / "on", measured, folds, max_hamming=6, drop_fold_leak_rows=True)
    quiet = pd.read_parquet(off["manifest"])
    opted_in = pd.read_parquet(on["manifest"])
    pd.testing.assert_frame_equal(opted_in, quiet)
