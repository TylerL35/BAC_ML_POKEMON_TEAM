# tests/cardlab/test_gn_data.py
"""GraderNet Task 1: one bag of region tokens per physical card, built offline."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from cardlab.gn_data import (
    MEASURE_KEEP,
    build_bags,
    measure_vector,
    unlabelled_raw_bags,
)
from cardlab.regions import REGION_NAMES, SharpnessRefs

#: the test set whose photos must never reach the holder adversary's unlabelled pool.
TEST_SET = "sv01"
#: the sha256 an unlabelled other-set listing shares with one sv01 photo.
SHARED_SHA = "sha_shared_with_sv01"
#: measurements the *dropped* rows of group 8 carry. Deliberately unlike the kept rows'
#: (sharpness 0.01, px_per_mm 14.0) and sharper than them, so a measurement vector built
#: from every row of the group must differ from one built from the kept rows only.
DROPPED_SHARPNESS = 0.9
DROPPED_PX_PER_MM = 3.5


def _row(
    group,
    photo_id,
    card_id,
    card_set_id,
    tile_name,
    *,
    is_back=False,
    gradable=True,
    holder="slab",
    sha256=None,
    grade=None,
    fold=None,
    train_only=False,
    sharpness=0.01,
    glare_frac=0.0,
    px_per_mm=14.0,
):
    """One manifest row (photo × tile) with every column ``gn_data`` reads."""
    labelled = grade is not None
    return {
        "photo_id": photo_id,
        "sha256": sha256 or f"sha_{photo_id}",
        "local_path": f"/offline/photos/{photo_id}.jpg",
        "tile_name": tile_name,
        "canonical_box": None,
        "native_box": None,
        "px": 4000,
        "sharpness": sharpness,
        "glare_frac": glare_frac,
        "whitening_frac": 0.02,
        "outline_dev_mm": 0.1,
        "anomaly_border": 0.2,
        "anomaly_silhouette": 0.2,
        "centering_lr": 0.5,
        "centering_tb": 0.5,
        "centering_measurable": True,
        "px_per_mm": px_per_mm,
        "holder": holder,
        "is_back": is_back,
        "card_id": card_id,
        "card_set_id": card_set_id,
        "group": group,
        "fold": fold,
        "train_only": train_only,
        "gradable": gradable,
        "gradable_reason": "blur" if gradable is False else None,
        "label_lo": float(grade) if labelled else np.nan,
        "label_hi": float(grade) if labelled else np.nan,
        "label_source_rank": 1 if labelled else 0,
    }


def manifest_fixture() -> pd.DataFrame:
    """Nine groups covering every branch ``build_bags`` and the unlabelled pool decide."""
    rows: list[dict] = []

    def add(group, photo_id, card_id, set_id, tiles=("corner_tl", "surface_art"), **kw):
        for name in tiles:
            rows.append(_row(group, photo_id, card_id, set_id, name, **kw))

    # groups 0-2: the three sv01 grades, with a front and a back view each.
    for group, grade, fold in ((0, 8.0, 0), (1, 9.0, 1), (2, 10.0, 2)):
        card = f"sv01-{group:03d}"
        for i in range(2):
            photo = f"p{group}-{i}"
            add(group, photo, card, TEST_SET, grade=grade, fold=fold)
            rows.append(
                _row(group, photo, card, TEST_SET, "corner_tl", is_back=True, grade=grade, fold=fold)
            )
    # group 1's back view has no glare or resolution measurement (NaN quality).
    rows.append(
        _row(
            1,
            "p1-nan",
            "sv01-001",
            TEST_SET,
            "corner_tl",
            is_back=True,
            grade=9.0,
            fold=1,
            glare_frac=np.nan,
            px_per_mm=np.nan,
        )
    )
    # group 0 also has a tile whose gradability was never decided: not a token.
    rows.append(
        _row(0, "p0-null", "sv01-000", TEST_SET, "corner_tl", grade=8.0, fold=0, gradable=pd.NA)
    )
    # group 3: unlabelled sv01 photos, one of which shares its sha256 with group 7.
    add(3, "p3-0", "sv01-003", TEST_SET, sha256=SHARED_SHA, fold=3)
    # group 4: labelled, but every tile is ungradable.
    add(4, "p4-0", "sv01-004", TEST_SET, grade=9.0, fold=4, gradable=False)
    # groups 5-6: labelled other-set cards, train-only with no fold.
    add(5, "p5-0", "sv03-005", "sv03", grade=9.0, train_only=True, holder="none")
    add(6, "p6-0", "sv04-006", "sv04", grade=10.0, train_only=True, holder="none")
    # group 7: unlabelled other-set card whose only token shares the sv01 sha256.
    add(7, "p7-0", "sv04-007", "sv04", sha256=SHARED_SHA, train_only=True)
    # group 8: unlabelled other-set card with raw, slab and sv01 tokens.
    add(8, "p8-0", "sv03-008", "sv03", train_only=True, holder="none")
    add(8, "p8-1", "sv03-009", "sv03", tiles=("corner_tl",), train_only=True, holder="none")
    add(
        8,
        "p8-slab",
        "sv03-008",
        "sv03",
        tiles=("corner_tl",),
        train_only=True,
        holder="slab",
        sharpness=DROPPED_SHARPNESS,
        px_per_mm=DROPPED_PX_PER_MM,
    )
    rows.append(
        _row(
            8,
            "p8-sv01",
            "sv01-003",
            TEST_SET,
            "corner_tl",
            fold=3,
            sharpness=DROPPED_SHARPNESS,
            px_per_mm=DROPPED_PX_PER_MM,
        )
    )
    # group 9: unlabelled and ungradable -- the label is the counted reason.
    add(9, "p9-0", "sv01-009", TEST_SET, fold=0, gradable=False)

    frame = pd.DataFrame(rows)
    frame["group"] = frame["group"].astype("Int64")
    frame["fold"] = frame["fold"].astype("Int64")
    frame["train_only"] = frame["train_only"].astype(bool)
    return frame


def refs_fixture() -> SharpnessRefs:
    """Per-tile references, plus one card-specific corner reference for group 0."""
    return SharpnessRefs(
        version="test",
        by_card_tile={"sv01-000|corner_tl": 0.02, "sv01-000|surface_art": 0.02},
        by_tile={"corner_tl": 0.01, "surface_art": 0.01},
    )


def n_groups(manifest: pd.DataFrame) -> int:
    return int(manifest["group"].dropna().nunique())


def test_one_bag_per_labelled_group():
    bags, counts = build_bags(manifest_fixture(), refs_fixture())
    assert sorted(b.grade for b in bags if not b.train_only) == [8.0, 9.0, 10.0]
    assert counts["no_label"] >= 1 and counts["no_gradable_tokens"] == 1


def test_tokens_are_gradable_and_sided():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    t = bags[0].tokens[0]
    assert t.side in ("front", "back") and t.tile_name in REGION_NAMES and len(t.quality) == 3


def test_measure_vector_has_no_holder_columns():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    assert len(bags[0].measure) == len(MEASURE_KEEP)
    assert not any(c.startswith("holder_") for c in MEASURE_KEEP)


def test_train_only_bags_have_no_fold():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    other = [b for b in bags if b.card_set_id != "sv01"]
    assert other and all(b.train_only and b.fold is None for b in other)


def test_empty_and_missing_bags_are_counted():
    _, counts = build_bags(manifest_fixture(), refs_fixture())
    assert counts["bags"] + counts["no_label"] + counts["no_gradable_tokens"] == n_groups(manifest_fixture())


def test_unlabelled_pool_excludes_sv01_by_set_and_sha():
    pool = unlabelled_raw_bags(manifest_fixture(), refs_fixture(), "sv01")
    shas = {t.sha256 for b in pool for t in b.tokens}
    assert "sha_shared_with_sv01" not in shas and all(b.card_set_id != "sv01" for b in pool)
    assert all(t.holder != "slab" for b in pool for t in b.tokens)


def test_unlabelled_pool_keeps_only_raw_other_set_tokens():
    pool = unlabelled_raw_bags(manifest_fixture(), refs_fixture(), "sv01")
    assert [b.group for b in pool] == [8]
    bag = pool[0]
    assert bag.grade is None and bag.fold is None and bag.train_only is True
    assert sorted(t.photo_id for t in bag.tokens) == ["p8-0", "p8-0", "p8-1"]


def test_unlabelled_pool_measure_uses_kept_rows_only():
    """The pool bag's measure must not aggregate the rows the pool filtered out.

    Builds the vector from the group's full row set and the pool leaks sv01/slab
    measurements into the holder adversary; the token filter alone would not stop it.
    """
    manifest = manifest_fixture()
    pool = {bag.group: bag for bag in unlabelled_raw_bags(manifest, refs_fixture(), TEST_SET)}
    bag = pool[8]
    rows = manifest[manifest["group"] == 8]
    kept = rows[(rows["holder"] != "slab") & (rows["card_set_id"] != TEST_SET)]
    assert len(kept) == 3 and len(rows) == 5   # the fixture has both dropped kinds

    kept_measure = measure_vector(kept)
    # the fixture must be able to tell the two apart, or the assertion below is vacuous
    assert not np.array_equal(measure_vector(rows), kept_measure, equal_nan=True)

    np.testing.assert_array_equal(bag.measure, kept_measure)
    # spot-check the columns the dropped rows would otherwise win (sharpest front view,
    # sharpest front photo with measurable centering).
    sharpness = MEASURE_KEEP.index("front__corner_tl__sharpness")
    assert bag.measure[sharpness] == pytest.approx(0.01)
    assert bag.measure[MEASURE_KEEP.index("px_per_mm")] == pytest.approx(14.0)


def test_null_gradable_is_not_a_token():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    assert all(t.photo_id != "p0-null" for bag in bags for t in bag.tokens)


def test_quality_is_sharpness_over_reference_and_nan_becomes_zero():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    by_group = {b.group: b for b in bags}
    front = [
        t for t in by_group[0].tokens if t.side == "front" and t.tile_name == "corner_tl"
    ][0]
    assert front.quality[0] == pytest.approx(0.5) and front.quality[1:] == (0.0, 14.0)
    unmeasured = [t for t in by_group[1].tokens if t.photo_id == "p1-nan"][0]
    assert unmeasured.quality[1:] == (0.0, 0.0)


def test_measure_is_float32_and_keeps_nan():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    measure = bags[0].measure
    assert measure.dtype == np.float32 and measure.shape == (len(MEASURE_KEEP),)
    assert np.isnan(measure).any()   # group 0 has no back surface_art tiles


def test_bags_and_tokens_are_ordered_by_group_and_photo():
    bags, _ = build_bags(manifest_fixture(), refs_fixture())
    assert [b.group for b in bags] == sorted(b.group for b in bags)
    photos = [t.photo_id for t in bags[0].tokens]
    assert photos == sorted(photos)


def test_tokenref_is_frozen():
    t = build_bags(manifest_fixture(), refs_fixture())[0][0].tokens[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.holder = "slab"
