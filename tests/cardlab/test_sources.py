import pytest
from cardlab.config import Settings
from cardlab.sources import CANDIDATE_COLUMNS, item_group, read_b, read_cards, scope_cards


def test_read_b_maps_listings_and_sales(silver_dir):
    df = read_b(silver_dir)
    assert list(df.columns) == CANDIDATE_COLUMNS and len(df) == 4          # the sale with no image is kept
    sale = df[df.item_id == "168778537656"].iloc[0]
    assert (sale.source, sale.price, sale.ended_at, sale.seller) == ("soldcomps_sale", 34.99, "2026-10-23", "ronkrips")
    graded = df[df.item_id == "366749903595"].iloc[0]
    assert (graded.grader, graded.grade_raw, graded.grade_source, graded.card_local_id) == ("PSA", 10.0, "title", "253")
    assert df[df.item_id == "366749903594"].iloc[0].grade_source == "none"
    assert df.url.isna().sum() == 1


def test_item_group_normalises_ids():
    assert item_group("v1|366749903594|0") == item_group("366749903594") == "366749903594"


def test_scope_is_rare_and_above(silver_dir):
    assert list(scope_cards(read_cards(silver_dir)).card_id) == ["sv01-253", "sv01-254"]


def test_real_inventory_matches_the_spec():
    s = Settings()
    if not (s.silver_dir / "listings.jsonl").exists():
        pytest.skip("B's data is not on this machine")
    df = read_b(s.silver_dir)
    assert (df.source == "soldcomps_listing").sum() == 1575 and (df.source == "soldcomps_sale").sum() == 1192
    assert df.url.nunique() == 2739
    cards = read_cards(s.silver_dir)
    assert len(cards) == 258 and len(scope_cards(cards)) == 93
