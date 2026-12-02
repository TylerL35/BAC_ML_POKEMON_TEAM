"""Task 3: GraderNet inference for one listing, on CPU.

``GraderNetPredictor.predict`` takes what ``score_photos`` already computed for a listing —
the photos, their registration/centering columns and their region rows — and rebuilds the
training-time bag: one token per gradable region tile, paired with the same region of the
card's pristine reference (``gn_tiles.token_images``), the quality scalars and the
holder-free measurement vector (``gn_data`` / ``grader_features``). No augmentation, all
tokens, ``torch.inference_mode()``, the encoder in bounded image chunks.

Offline only: ``TinyBackbone`` in a one-epoch bundle under ``tmp_path``, synthetic photos
from ``cardlab.synth``. No network, no GPU, no real data root.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardlab import gn_infer, gn_train, regions
from cardlab.config import Settings
from cardlab.cornernet import TinyBackbone
from cardlab.gn_bundle import export_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_infer import GraderNetPredictor, listing_photos
from cardlab.gn_model import GRADE_MIN, N_GRADES, VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.pipeline import photo_columns, process_photo
from cardlab.pristine import load_pristine
from cardlab.regions import REGION_NAMES
from tests.cardlab.service_fakes import synthetic_photo, write_pristine

TOKEN_PX = 32
#: the graded classes, in ``GraderNet`` head order (``grader.GRADES``).
GRADES = np.array([8.0, 9.0, 10.0])


# ---------------------------------------------------------------- the tiny bundle


def _images(seed: int) -> TokenImages:
    gen = np.random.default_rng(seed)
    return TokenImages(
        photo=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
        ref=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
        ref_available=True,
        ref_aligned=False,
    )


def _bags() -> list[Bag]:
    out: list[Bag] = []
    for group, grade in enumerate(GRADES, start=1):
        out.append(
            Bag(
                group=group,
                card_id=f"sv01-{group:03d}",
                card_set_id="sv01",
                grade=grade,
                fold=(group - 1) % 3,
                train_only=False,
                tokens=[
                    TokenRef(
                        photo_id=f"p{group}_0",
                        sha256=f"sha{group}",
                        local_path=f"/offline/{group}.png",
                        tile_name=region,
                        side="front",
                        holder="slab",
                        quality=(0.9, 0.0, 14.0),
                    )
                    for region in ("corner_tl", "surface_art")
                ],
                measure=np.zeros(len(MEASURE_KEEP), np.float32),
            )
        )
    return out


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> "object":
    """A one-epoch tiny GraderNet, exported as a bundle (the service's input)."""
    root = tmp_path_factory.mktemp("gn-infer-bundle")
    bag_list = _bags()
    cache = TokenCache(root / "cache")
    for position, bag in enumerate(bag_list):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, _images(1000 * position + index))
    run_dir = gn_train.refit_final(
        bag_list, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, root / "run",
        backbone_name="tiny",
    )
    return export_gradernet(run_dir, root / "bundle", refit=True)


# ---------------------------------------------------------------- listing fixtures


@pytest.fixture
def listing(tmp_path):
    """One synthetic registered front photo, its ``PhotoResult`` and the tile frame."""
    settings = write_pristine(tmp_path)
    image = synthetic_photo()
    pristine = load_pristine(settings.pristine_dir / "sv01" / "001.webp")
    result = process_photo(image, pristine, "unknown", settings)
    # The graded tile frame ``score_photos`` hands the result block: one row per region,
    # carrying the photo's registration/centering columns (what ``gn_data``'s manifest
    # rows carry in training) and the pipeline's gradability verdict.
    rows = pd.DataFrame(
        [
            {**tile, **photo_columns(result), "photo_id": "0", "gradable": True}
            for tile in result.tiles
        ]
    )
    assert len(rows) == len(REGION_NAMES)
    photos = listing_photos([image], [result], rows)
    features = {
        "tiles": rows,
        "card_id": "sv01-001",
        "sharp_refs": regions.build_sharpness_refs(rows, "test"),
        "settings": settings,
        "back_canon": None,
    }
    return {
        "photos": photos,
        "result": result,
        "pristine_canon": pristine.canon_bgr,
        "features": features,
    }


# ---------------------------------------------------------------- predict


def test_predict_returns_the_schema_fields(bundle, listing):
    predictor = GraderNetPredictor.load(bundle)

    out = predictor.predict(
        listing["photos"], listing["pristine_canon"], listing["features"]
    )

    assert out["can_tell"] is True
    assert out["reason"] is None
    assert out["model_kind"] == "gradernet"
    probs = [out["p8"], out["p9"], out["p10"]]
    assert sum(probs) == pytest.approx(1.0, abs=1e-5)
    assert all(0.0 <= p <= 1.0 for p in probs)
    expected = sum(grade * p for grade, p in zip(GRADES, probs))
    assert out["grade"] in (8, 9, 10)
    assert out["score"] == pytest.approx(round(float(expected), 1))
    lo, hi = out["interval"]
    assert lo in GRADES and hi in GRADES and lo <= hi
    covered = sum(p for grade, p in zip(GRADES, probs) if lo <= grade <= hi)
    assert covered >= 0.8 - 1e-9


def test_attention_covers_every_token_and_is_sorted(bundle, listing):
    out = GraderNetPredictor.load(bundle).predict(
        listing["photos"], listing["pristine_canon"], listing["features"]
    )

    attention = out["attention"]
    assert len(attention) == len(REGION_NAMES)  # one token per gradable tile, no cap here
    weights = [entry["weight"] for entry in attention]
    assert sum(weights) == pytest.approx(1.0, abs=1e-5)
    assert weights == sorted(weights, reverse=True)
    for entry in attention:
        assert set(entry) == {"photo_index", "side", "region", "weight"}
        assert entry["photo_index"] == 0
        assert entry["side"] == "front"
        assert entry["region"] in REGION_NAMES


def test_two_calls_are_identical(bundle, listing):
    predictor = GraderNetPredictor.load(bundle)

    first = predictor.predict(listing["photos"], listing["pristine_canon"], listing["features"])
    second = predictor.predict(listing["photos"], listing["pristine_canon"], listing["features"])

    assert first == second


def test_no_gradable_tile_cannot_tell(bundle, listing):
    photos = [dict(photo, tiles=[]) for photo in listing["photos"]]

    out = GraderNetPredictor.load(bundle).predict(
        photos, listing["pristine_canon"], listing["features"]
    )

    assert out["can_tell"] is False
    assert out["grade"] is None
    assert out["p8"] is None and out["p9"] is None and out["p10"] is None
    assert out["attention"] == []
    assert out["reason"]


def test_no_photos_cannot_tell(bundle, listing):
    out = GraderNetPredictor.load(bundle).predict([], None, listing["features"])

    assert out["can_tell"] is False
    assert out["grade"] is None
    assert out["reason"]


def test_holder_is_never_an_input(bundle, listing):
    """The same photos, differing only in the holder label, grade identically."""
    predictor = GraderNetPredictor.load(bundle)
    slab = listing["photos"]
    raw = [
        dict(photo, columns={**photo["columns"], "holder": "raw"})
        for photo in listing["photos"]
    ]
    raw_features = {
        **listing["features"],
        "tiles": listing["features"]["tiles"].assign(holder="raw"),
    }

    first = predictor.predict(slab, listing["pristine_canon"], listing["features"])
    second = predictor.predict(raw, listing["pristine_canon"], raw_features)

    assert (first["p8"], first["p9"], first["p10"]) == (
        second["p8"], second["p9"], second["p10"]
    )
    assert first["grade"] == second["grade"]


def test_beta_from_the_bundle_moves_the_decision(bundle, listing, tmp_path):
    """``grade`` is ``argmax(p + β)`` with β read from the bundle's ``config.json``."""
    import json
    import shutil

    predictor = GraderNetPredictor.load(bundle)
    plain = predictor.predict(listing["photos"], listing["pristine_canon"], listing["features"])
    probs = np.array([plain["p8"], plain["p9"], plain["p10"]])
    target = int(np.argmax(probs))  # where the raw argmax already points

    shifted = tmp_path / "shifted"
    shutil.copytree(bundle, shifted)
    config = json.loads((shifted / "config.json").read_text())
    # Push β hard toward a grade the raw argmax does not pick, then check the decision.
    other = (target + 1) % N_GRADES
    config["beta"] = [0.0, 0.0, 0.0]
    config["beta"][other] = 1e6
    (shifted / "config.json").write_text(json.dumps(config))
    forced = GraderNetPredictor.load(shifted).predict(
        listing["photos"], listing["pristine_canon"], listing["features"]
    )

    assert forced["p8"] == pytest.approx(plain["p8"])
    assert forced["grade"] == int(GRADE_MIN) + other


def test_image_chunking_does_not_change_the_answer(bundle, listing, monkeypatch):
    predictor = GraderNetPredictor.load(bundle)
    whole = predictor.predict(listing["photos"], listing["pristine_canon"], listing["features"])

    monkeypatch.setattr(gn_infer, "IMAGE_CHUNK", 1)
    chunked = predictor.predict(
        listing["photos"], listing["pristine_canon"], listing["features"]
    )

    assert chunked["p8"] == pytest.approx(whole["p8"], abs=1e-6)
    assert chunked["p9"] == pytest.approx(whole["p9"], abs=1e-6)
    assert chunked["p10"] == pytest.approx(whole["p10"], abs=1e-6)
    assert [entry["weight"] for entry in chunked["attention"]] == pytest.approx(
        [entry["weight"] for entry in whole["attention"]], abs=1e-6
    )


def test_uncuttable_tiles_are_skipped_not_fatal(bundle, listing):
    """A tile row whose region box cannot be cut is dropped; the rest still grade."""
    photos = [
        dict(photo, tiles=photo["tiles"] + [{"tile_name": "not_a_region", "gradable": True}])
        for photo in listing["photos"]
    ]

    out = GraderNetPredictor.load(bundle).predict(
        photos, listing["pristine_canon"], listing["features"]
    )

    assert len(out["attention"]) == len(REGION_NAMES)


def test_listing_photos_selects_the_gradable_rows(listing):
    photos = listing_photos(
        [listing["photos"][0]["image"]],
        [listing["result"]],
        pd.DataFrame(
            [
                {"photo_id": "0", "tile_name": "corner_tl", "gradable": True},
                {"photo_id": "0", "tile_name": "corner_tr", "gradable": False},
            ]
        ),
    )

    assert [row["tile_name"] for row in photos[0]["tiles"]] == ["corner_tl"]
