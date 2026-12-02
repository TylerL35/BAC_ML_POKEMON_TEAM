"""Pipeline tests.  Prices here are SYNTHETIC, generated only to exercise the code paths;
nothing in this file says anything about real card values."""
import numpy as np
import pandas as pd
import pytest

from .conftest import has_data, make_photo, make_slab

needs_catalog = pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")
needs_refs = pytest.mark.skipif(not has_data("catalog.parquet", "ref_embeddings.npz"), reason="run `pokeprice refs` first")

RARITY_BASE = {"Common": 0.0, "Uncommon": 0.2, "Rare": 0.6, "Double Rare": 1.3, "Ultra Rare": 2.2,
               "Illustration Rare": 2.6, "Special Illustration Rare": 4.2, "Hyper Rare": 3.2}


def synthetic_listings(n_cards=250, seed=0) -> pd.DataFrame:
    from pokeprice.catalog import load_catalog

    rng = np.random.default_rng(seed)
    cat = load_catalog()
    cards = cat[cat.rarity.isin(RARITY_BASE)].sample(n_cards, random_state=seed)
    rows = []
    for c in cards.itertuples():
        card_level = RARITY_BASE[c.rarity] + rng.normal(0, 0.5)
        for j in range(int(rng.integers(4, 14))):
            graded = rng.random() < 0.35
            grade = float(rng.choice([8, 9, 10], p=[0.15, 0.35, 0.5])) if graded else None
            y = card_level + (0.9 + 0.55 * (grade - 8) if graded else 0.0) + rng.normal(0, 0.2)
            title = f"{c.name} {c.number}/{c.printed_total:03d} {c.set_name}" + (f" PSA {grade:g}" if graded else " NM")
            rows.append({"item_id": f"v1|{c.card_id}|{j}", "card_id": c.card_id, "title": title,
                         "price": float(np.exp(y)) + 1.0, "currency": "USD", "shipping": 0.0,
                         "seller_feedback_score": int(rng.integers(10, 50000)), "seller_feedback_pct": 99.5,
                         "collected": "2026-11-01T00:00:00Z"})
    return pd.DataFrame(rows)


@needs_catalog
def test_clean_listings_filters_junk():
    from pokeprice.dataset import clean_listings

    df = synthetic_listings(30)
    card = df.iloc[0]
    junk = pd.DataFrame([
        {**card, "item_id": "j1", "title": card.title + " lot of 10"},
        {**card, "item_id": "j2", "title": "Totally different card 999/999"},
        {**card, "item_id": "j3", "title": card.title + " Japanese"},
        {**card, "item_id": "j4", "title": card.title + " custom proxy"},
    ])
    out = clean_listings(pd.concat([df, junk], ignore_index=True))
    assert not set(out.item_id) & {"j1", "j2", "j3", "j4"}
    assert len(out) > 0.9 * len(df)
    assert {"grade", "grader", "is_graded", "total_price"} <= set(out.columns)


@needs_catalog
def test_train_and_price_monotone_in_grade(tmp_path, monkeypatch):
    from pokeprice import config, model
    from pokeprice.dataset import clean_listings

    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model.joblib")
    df = clean_listings(synthetic_listings())
    bundle = model.train(df, do_eval=True, save=True)
    assert (tmp_path / "model.joblib").exists()
    m = bundle["metrics"]
    # The model must recover the planted structure, and the report must contain both evaluation regimes.
    assert m["known_cards"]["model"]["median_abs_pct_error"] < 0.35
    assert m["unseen_cards"]["model"]["n"] == len(df)

    card_id = df.card_id.iloc[0]
    rows = pd.DataFrame(
        [{"card_id": card_id, "is_graded": 0.0, "grade": np.nan, "grader": None}]
        + [{"card_id": card_id, "is_graded": 1.0, "grade": float(g), "grader": "PSA"} for g in (7, 8, 9, 10)]
    )
    p = model.predict_rows(bundle, rows)
    graded = p.price.iloc[1:].to_numpy()
    assert (np.diff(graded) >= -1e-6).all() and graded[-1] > graded[0]
    assert (p.low <= p.price).all() and (p.price <= p.high).all()


@needs_refs
def test_identify_from_photo(charizard, pineco):
    from pokeprice.identify import identify
    from pokeprice.vision.rectify import rectify

    for scan, want in ((charizard, "sv3pt5-6"), (pineco, "sv1-1")):
        r = identify(rectify(make_photo(scan, 7), scale=2).card)
        assert r["card_id"] == want and r["confidence"] == "high"
    # Image-only path (no OCR), upside-down photo.
    r = identify(rectify(make_photo(charizard, 185), scale=2).card, use_ocr=False)
    assert r["card_id"] == "sv3pt5-6"


@needs_refs
def test_predict_end_to_end(charizard, tmp_path, monkeypatch):
    from pokeprice import config, model
    from pokeprice.dataset import clean_listings
    from pokeprice.predict import format_report, predict_image

    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model.joblib")
    no_model = predict_image(make_photo(charizard, 5))
    assert no_model["card"]["card_id"] == "sv3pt5-6" and no_model["price"] is None
    assert no_model["grade"]["estimated_psa"]["most_likely"] >= 8

    bundle = model.train(clean_listings(synthetic_listings()), do_eval=False, save=False)
    raw = predict_image(make_photo(charizard, 5), bundle=bundle)
    assert raw["price"]["basis"] == "ungraded (raw)" and raw["price"]["price"] > 0
    assert abs(sum(v["probability"] for v in raw["if_graded"]["by_grade"].values()) - 1) < 0.35
    assert "Price:" in format_report(raw)

    slab = predict_image(make_photo(make_slab(charizard), 3, bg=(30, 30, 30)), bundle=bundle)
    assert slab["grade"] == {"grader": "PSA", "grade": 10.0, "source": "slab_label"}
    assert slab["card"]["card_id"] == "sv3pt5-6"

    forced = predict_image(make_photo(charizard, 5), grade=9, bundle=bundle)
    assert forced["grade"]["source"] == "user" and forced["price"]["basis"] == "PSA 9"
