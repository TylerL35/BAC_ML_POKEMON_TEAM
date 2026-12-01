"""Task 6: attention pictures for slides.

Offline only: synthetic bags, a token cache filled with small random squares and a
``TinyBackbone`` CV run for the one test that reads fold checkpoints. The sheet's
panel order is exposed as ``attention_sheet.last_layout`` so these tests can check the
layout without OCR (the plan's Step 1 test does exactly that).

Two alignments are pinned here by name, because both are easy to get wrong:

- attention belongs to the tokens that are **in the cache**, not to every ``Bag.tokens``
  entry (``collate`` skips uncached tokens, so a bag's attention is shorter than its
  token list whenever the cache is thin);
- a token's several edge chunks are stacked in the panel, not silently dropped.
"""
import cv2
import numpy as np
import pandas as pd
import pytest

from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import run_cv
from cardlab.gn_viz import attention_sheet, fold_attention, select_pictures, write_pictures

#: the synthetic token images are tiny: the sheet is a layout subject, not a model.
TOKEN_PX = 16
GRADES = (8.0, 9.0, 10.0)
#: a completely flat grade distribution: the sheet only needs a true grade and probs.
PROBS = np.array([0.1, 0.6, 0.3], dtype=np.float32)
REGIONS = ("corner_tl", "corner_tr", "surface_art")


# ---------------------------------------------------------------- fixtures


def token(photo_id: str, tile_name: str, holder: str = "slab", side: str = "front") -> TokenRef:
    return TokenRef(
        photo_id=photo_id,
        sha256=f"sha_{photo_id}",
        local_path=f"/offline/photos/{photo_id}.png",
        tile_name=tile_name,
        side=side,
        holder=holder,
        quality=(0.9, 0.0, 14.0),
    )


def images(seed: int, chunks: int = 1) -> TokenImages:
    gen = np.random.default_rng(seed)
    photo = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8) for _ in range(chunks)]
    ref = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8) for _ in range(chunks)]
    return TokenImages(photo=photo, ref=ref, ref_available=True, ref_aligned=False)


def bag3(group: int = 1, grade: float = 9.0) -> Bag:
    """Three tokens in a fixed order: corner_tl, corner_tr, surface_art."""
    tokens = [token(f"p{group}_{i}", region) for i, region in enumerate(REGIONS)]
    return Bag(
        group=group,
        card_id=f"sv01-{group:03d}",
        card_set_id="sv01",
        grade=grade,
        fold=0,
        train_only=False,
        tokens=tokens,
        measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )


def cache(tmp_path) -> TokenCache:
    """A cache holding every token of ``bag3()``."""
    return filled_cache(tmp_path / "cache", [bag3()])


def filled_cache(root, bags: list[Bag], chunks: int = 1) -> TokenCache:
    cache = TokenCache(root)
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index, chunks))
    return cache


def oof_frame(correct: int = 6, wrong: int = 6) -> pd.DataFrame:
    """``correct`` correct and ``wrong`` wrong ``test`` rows per grade, shuffled order."""
    rows = []
    group = 1
    for grade in GRADES:
        other = 10.0 if grade < 10.0 else 8.0
        for count, pred in ((correct, grade), (wrong, other)):
            for _ in range(count):
                rows.append(
                    {
                        "group": group,
                        "fold": 0,
                        "grade": grade,
                        "p8": 0.2,
                        "p9": 0.5,
                        "p10": 0.3,
                        "pred": pred,
                        "beta8": 0.0,
                        "beta10": 0.0,
                        "split": "test",
                        "holder_mix": "slab",
                    }
                )
                group += 1
    return pd.DataFrame(rows).sample(frac=1.0, random_state=7).reset_index(drop=True)


def picture_rows(groups: list[int]) -> pd.DataFrame:
    """The selection frame ``write_pictures`` consumes, one row per group."""
    return pd.DataFrame(
        {
            "group": groups,
            "grade": [8.0 + (index % len(GRADES)) for index in range(len(groups))],
            "pred": [8.0] * len(groups),
            "correct": [True] * len(groups),
            "p8": [0.2] * len(groups),
            "p9": [0.5] * len(groups),
            "p10": [0.3] * len(groups),
        }
    )


# ---------------------------------------------------------------- attention_sheet


def test_attention_sheet_orders_panels_by_weight(tmp_path):
    """The plan's Step 1 test: the heaviest token's panel comes first."""
    bag = bag3()
    img = attention_sheet(
        bag, np.array([0.1, 0.7, 0.2]), cache(tmp_path), 9.0, PROBS, top_k=2
    )

    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    assert attention_sheet.last_layout == [bag.tokens[1].tile_name, bag.tokens[2].tile_name]


def test_attention_follows_the_cached_tokens_not_the_whole_bag(tmp_path):
    """A thin cache shortens attention: index it by cached tokens, never by ``bag.tokens``."""
    bag = bag3()
    thin = TokenCache(tmp_path / "thin")
    for index in (0, 2):
        tok = bag.tokens[index]
        thin.put(tok.photo_id, tok.tile_name, images(index))

    attention_sheet(bag, np.array([0.2, 0.8]), thin, 9.0, PROBS, top_k=3)

    assert attention_sheet.last_layout == [bag.tokens[2].tile_name, bag.tokens[0].tile_name]


def test_attention_sheet_with_nothing_cached_still_draws_the_header(tmp_path):
    """A bag whose tokens were all missed is a header-only sheet, not a crash."""
    img = attention_sheet(
        bag3(), np.zeros(0), TokenCache(tmp_path / "empty"), 9.0, PROBS, top_k=2
    )

    assert img.ndim == 3 and img.dtype == np.uint8 and img.shape[0] > 0
    assert attention_sheet.last_layout == []


def test_attention_sheet_rejects_misaligned_attention(tmp_path):
    """One weight per cached token; a shorter array is a caller bug, not a silent skew."""
    with pytest.raises(ValueError) as raised:
        attention_sheet(bag3(), np.array([0.1, 0.9]), cache(tmp_path), 9.0, PROBS, top_k=2)

    message = str(raised.value)
    assert "3" in message and "2" in message


def test_attention_sheet_stacks_every_chunk_of_an_edge_token(tmp_path):
    """An edge token's chunks all appear: the panel is taller with two chunks."""
    one = token("edge_one", "edge_top")
    two = token("edge_two", "edge_top")
    single = Bag(
        group=2, card_id="sv01-002", card_set_id="sv01", grade=9.0, fold=0,
        train_only=False, tokens=[one], measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )
    double = Bag(
        group=3, card_id="sv01-003", card_set_id="sv01", grade=9.0, fold=0,
        train_only=False, tokens=[two], measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )
    single_cache = filled_cache(tmp_path / "single", [single], chunks=1)
    double_cache = filled_cache(tmp_path / "double", [double], chunks=2)

    thin = attention_sheet(single, np.array([1.0]), single_cache, 9.0, PROBS, top_k=1)
    thick = attention_sheet(double, np.array([1.0]), double_cache, 9.0, PROBS, top_k=1)

    assert thick.shape[0] > thin.shape[0] + TOKEN_PX
    assert attention_sheet.last_layout == [two.tile_name]


# ---------------------------------------------------------------- selection


def test_select_pictures_takes_four_correct_and_four_wrong_per_grade():
    picked = select_pictures(oof_frame(), per_grade=4)

    assert {"group", "grade", "correct"} <= set(picked.columns)
    assert picked["group"].is_unique
    for grade in GRADES:
        rows = picked[picked["grade"] == grade]
        assert len(rows) == 8
        assert int(rows["correct"].sum()) == 4
        assert int((~rows["correct"]).sum()) == 4


def test_select_pictures_is_order_stable_and_ignores_seen_rows():
    frame = oof_frame()
    seen = frame.head(4).copy()
    seen["split"] = "train_seen"
    seen["group"] = seen["group"] + 1000
    frame = pd.concat([frame, seen], ignore_index=True).sample(frac=1.0, random_state=3)

    first = select_pictures(frame, per_grade=4)
    second = select_pictures(frame.sample(frac=1.0, random_state=11), per_grade=4)

    assert list(first["group"]) == list(second["group"])
    assert not set(first["group"]) & set(seen["group"])


def test_select_pictures_returns_fewer_when_unavailable():
    frame = oof_frame()
    only_two = frame[(frame["grade"] == 8.0) & (frame["pred"] == 8.0)].head(2)

    picked = select_pictures(only_two, per_grade=4)
    empty = select_pictures(frame.iloc[:0], per_grade=4)

    assert len(picked) == 2
    assert empty.empty and {"group", "correct"} <= set(empty.columns)


# ---------------------------------------------------------------- writing


def test_write_pictures_writes_one_png_per_group(tmp_path):
    bags = [bag3(1, 9.0), bag3(2, 8.0)]
    tokens = filled_cache(tmp_path / "cache", bags)
    attention = {1: np.array([0.2, 0.5, 0.3]), 2: np.array([0.6, 0.1, 0.3])}

    written = write_pictures(
        picture_rows([1, 2]), {bag.group: bag for bag in bags}, attention, tokens,
        tmp_path / "pictures",
    )

    assert [path.name for path in written] == ["1.png", "2.png"]
    loaded = np.fromfile(written[0], dtype=np.uint8)
    assert loaded.size > 0
    decoded = cv2.imdecode(loaded, cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.ndim == 3 and decoded.shape[2] == 3
    assert not (tmp_path / "pictures" / "3.png").exists()


def test_write_pictures_skips_groups_without_a_bag_or_attention(tmp_path):
    bag = bag3(1, 9.0)
    tokens = filled_cache(tmp_path / "cache", [bag])

    written = write_pictures(
        picture_rows([1, 2, 3]), {1: bag}, {1: np.array([0.2, 0.5, 0.3])}, tokens,
        tmp_path / "pictures",
    )

    assert [path.name for path in written] == ["1.png"]


# ---------------------------------------------------------------- fold attention

def cv_bags() -> list[Bag]:
    """Two bags per fold (8 and 10) so every fold has test predictions to picture."""
    bags: list[Bag] = []
    group = 1
    for fold in range(5):
        for grade in (8.0, 10.0):
            bags.append(
                Bag(
                    group=group,
                    card_id=f"sv01-{group:03d}",
                    card_set_id="sv01",
                    grade=grade,
                    fold=fold,
                    train_only=False,
                    tokens=[token(f"p{group}_a", "corner_tl"), token(f"p{group}_b", "surface_art")],
                    measure=np.zeros(len(MEASURE_KEEP), np.float32),
                )
            )
            group += 1
    return bags


def test_fold_attention_averages_the_seeds_and_covers_every_test_bag(tmp_path):
    bags = cv_bags()
    tokens = filled_cache(tmp_path / "cache", bags)
    run_cv(
        bags, [], tokens, VARIANTS["A"], TinyBackbone, (0, 1), tmp_path / "run",
        max_epochs=1, device="cpu",
    )

    attention = fold_attention(
        tmp_path / "run", bags, tokens, VARIANTS["A"], TinyBackbone, device="cpu"
    )

    assert set(attention) == {bag.group for bag in bags}
    for bag in bags:
        weights = attention[bag.group]
        assert weights.shape == (len(bag.tokens),)
        assert np.all(weights >= 0) and np.isclose(weights.sum(), 1.0, atol=1e-5)


# ---------------------------------------------------------------- the CLI
def test_grader_net_report_pictures_writes_a_sheet_per_selected_group(tmp_path, monkeypatch):
    """``--pictures N`` renders variant A's test predictions into ``grader_net_pictures``."""
    import json
    import shutil

    from typer.testing import CliRunner

    from cardlab import cli
    from cardlab.config import Settings
    from cardlab.gn_data import build_bags
    from cardlab.gn_train import refit_final
    from cardlab.regions import build_sharpness_refs
    from tests.cardlab.test_gn_data import manifest_fixture

    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_fixture()
    manifest.to_parquet(settings.dataset_dir / "manifest.parquet", index=False)

    bags, _ = build_bags(manifest, build_sharpness_refs(manifest, "manifest"))
    tokens = filled_cache(settings.cardlab_dir / "gn_cache", bags)
    run_dir = settings.models_dir / "grader-net-A-2026-11-30"
    refit_final(
        bags, [], tokens, VARIANTS["A"], TinyBackbone, 1, 0, run_dir, backbone_name="tiny"
    )
    folds = run_dir / "folds"
    folds.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        shutil.copyfile(run_dir / "final.pt", folds / f"f{fold}_s0.pt")

    run_dir.joinpath("cv").mkdir()
    rows = [
        {
            "group": bag.group,
            "fold": bag.fold,
            "grade": bag.grade,
            "p8": 0.2,
            "p9": 0.5,
            "p10": 0.3,
            "pred": bag.grade,
            "beta8": 0.0,
            "beta10": 0.0,
            "split": "test",
            "holder_mix": "slab",
        }
        for bag in bags
        if bag.grade is not None and not bag.train_only
    ]
    pd.DataFrame(rows).to_parquet(run_dir / "cv" / "oof.parquet", index=False)

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    result = CliRunner().invoke(
        cli.app, ["grader-net-report", "--runs", str(run_dir), "--pictures", "12"]
    )

    assert result.exit_code == 0, result.output
    pictures = sorted((settings.dataset_dir / "grader_net_pictures").glob("*.png"))
    # only the sv01 test bags have oof rows; the labelled train-only bags are never scored
    assert {int(path.stem) for path in pictures} == {int(row["group"]) for row in rows}
    assert "pictures: 3" in result.output  # three grades, one available prediction each
    report = json.loads((settings.dataset_dir / "grader_net_report.json").read_text())
    assert report["headline"] == "A"
