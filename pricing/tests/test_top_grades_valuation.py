"""The "PSA 8 or lower" bucket is valued at min(PSA 8 price, raw price).

Cardlab sends only P(8), P(9), P(10), and its P(8) means "PSA 8 or lower". Valuing that whole
bucket at the PSA 8 price overstates every sub-8 outcome, so the expected value, the
grade-or-sell-raw decision and the PSA grading cost use ``min(PSA 8 price, raw price)``. The
per-grade PSA 8 price the report shows stays the model's own prediction.

Nothing here edits the existing pricing tests: the pure-maths cases below need no data, and
the ``value_card`` cases reuse the same synthetic bundle ``test_value.py`` trains (they skip
when the catalog is absent, like that file does).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from .conftest import has_data
from .test_pipeline import synthetic_listings

EXAMPLE = json.loads((Path(__file__).parent.parent / "docs" / "cardlab_example.json").read_text())
TOP = {8: 0.18, 9: 0.52, 10: 0.30}


# ---------------------------------------------------------------- the rule itself


def test_the_eight_bucket_is_capped_at_the_raw_price():
    from pokeprice.economics import capped_value_by_grade

    values = capped_value_by_grade({8: 100.0, 9: 200.0, 10: 300.0}, raw_total=40.0, only_top_grades=True)

    assert values[8] == 40.0
    assert values[9] == 200.0 and values[10] == 300.0


def test_no_cap_when_the_raw_price_is_above_the_psa8_price():
    from pokeprice.economics import capped_value_by_grade

    values = capped_value_by_grade({8: 100.0, 9: 200.0, 10: 300.0}, raw_total=150.0, only_top_grades=True)

    assert values[8] == 100.0


def test_a_full_distribution_is_untouched():
    """Every grade 1-10 has its own price, so P(8) is not a catch-all and nothing is capped."""
    from pokeprice.economics import capped_value_by_grade

    full = {g: 10.0 * g for g in range(1, 11)}

    values = capped_value_by_grade(full, raw_total=1.0, only_top_grades=False)

    assert values == full


def test_a_distribution_without_an_eight_is_untouched():
    from pokeprice.economics import capped_value_by_grade

    values = capped_value_by_grade({9: 200.0, 10: 300.0}, raw_total=1.0, only_top_grades=True)

    assert values == {9: 200.0, 10: 300.0}


def test_the_cap_cannot_raise_a_value():
    """A raw price above the PSA 8 price must not make the 8 bucket worth more than PSA 8."""
    from pokeprice.economics import capped_value_by_grade

    assert capped_value_by_grade({8: 5.0}, raw_total=500.0, only_top_grades=True)[8] == 5.0


# ---------------------------------------------------------------- the maths that consume it


def _settings():
    from pokeprice.settings import load_settings

    return load_settings(Path("/nonexistent/settings.json"))


def test_grade_decision_prices_the_eight_bucket_at_the_cap():
    from pokeprice.economics import grade_decision

    s = _settings()
    capped = {8: 40.0, 9: 200.0, 10: 300.0}
    uncapped = {8: 100.0, 9: 200.0, 10: 300.0}

    with_cap = grade_decision(40.0, capped, TOP, s)
    without = grade_decision(40.0, uncapped, TOP, s)

    assert with_cap["grade_then_sell"]["expected_sale_total"] < without["grade_then_sell"]["expected_sale_total"]
    assert with_cap["grade_then_sell"]["expected_sale_total"] == pytest.approx(
        sum(TOP[g] * capped[g] for g in TOP), abs=0.02
    )
    assert with_cap["grade_then_sell"]["by_grade"][8]["sale_total"] == pytest.approx(40.0)


def test_grading_cost_declares_the_capped_expected_value():
    from pokeprice.economics import grading_cost

    s = _settings()
    capped = {8: 40.0, 9: 200.0, 10: 300.0}

    gc = grading_cost(capped, TOP, s)

    assert gc is not None
    assert gc.declared_value == pytest.approx(sum(TOP[g] * capped[g] for g in TOP), abs=0.02)


# ---------------------------------------------------------------- value_card, end to end


@pytest.fixture(scope="module")
def trained():
    from pokeprice import model
    from pokeprice.dataset import clean_listings

    df = clean_listings(synthetic_listings())
    return df, model.train(df, do_eval=False, save=False)


@pytest.fixture
def s(tmp_path):
    from pokeprice.settings import load_settings

    return load_settings(tmp_path / "none.json")


def _card(card_id, **kw):
    obj = copy.deepcopy(EXAMPLE)
    obj.pop("card_name", None)
    obj["card_id"] = card_id
    obj.update(kw)
    return obj


@pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")
def test_expected_value_uses_the_capped_bucket_and_shows_the_full_psa8_price(trained, s):
    from pokeprice.value import value_card

    df, bundle = trained
    card_id = df.card_id.iloc[0]
    unpriced = value_card(_card(card_id), bundle=bundle, settings=s, history=pd.DataFrame())
    by = unpriced["prices"]["by_grade"]
    raw = unpriced["prices"]["raw"]["used_for_decision"]
    psa8 = by[8]["price"]
    if psa8 <= raw:
        pytest.skip("this synthetic card's PSA 8 price is already below its raw price")

    priced = value_card(_card(card_id), raw_price=raw, bundle=bundle, settings=s, history=pd.DataFrame())
    priced_by = priced["prices"]["by_grade"]

    # The displayed PSA 8 price is the model's own, unchanged by the cap.
    assert priced_by[8]["price"] == pytest.approx(psa8, abs=0.01)
    # The expected value uses min(PSA 8 price, raw price) for the 8 bucket.
    expected = sum(
        priced_by[g]["probability"] * (raw if g == 8 else priced_by[g]["price"]) for g in priced_by
    )
    assert priced["expected_value"]["if_graded"] == pytest.approx(expected, abs=0.02)
    assert priced["expected_value"]["if_graded"] < sum(
        priced_by[g]["probability"] * priced_by[g]["price"] for g in priced_by
    )
    assert any("8 or lower" in w and "min(PSA 8 price" in w for w in priced["warnings"])


@pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")
def test_expected_value_is_unchanged_when_the_raw_price_is_above_the_psa8_price(trained, s):
    from pokeprice.value import value_card

    df, bundle = trained
    card_id = df.card_id.iloc[0]
    unpriced = value_card(_card(card_id), bundle=bundle, settings=s, history=pd.DataFrame())
    by = unpriced["prices"]["by_grade"]
    raw_high = max(v["price"] for v in by.values()) * 10.0

    priced = value_card(_card(card_id), raw_price=raw_high, bundle=bundle, settings=s, history=pd.DataFrame())

    expected = sum(v["probability"] * v["price"] for v in priced["prices"]["by_grade"].values())
    assert priced["expected_value"]["if_graded"] == pytest.approx(expected, abs=0.02)


@pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")
def test_a_full_one_to_ten_distribution_is_not_capped(trained, s):
    from pokeprice.value import value_card

    df, bundle = trained
    card_id = df.card_id.iloc[0]
    probs = {str(g): 0.1 for g in range(1, 11)}
    document = _card(card_id, grade_probabilities=probs, predicted_grade=5)

    priced = value_card(document, raw_price=1.0, bundle=bundle, settings=s, history=pd.DataFrame())

    by = priced["prices"]["by_grade"]
    expected = sum(v["probability"] * v["price"] for v in by.values())
    assert priced["expected_value"]["if_graded"] == pytest.approx(expected, abs=0.02)
    assert by[8]["price"] > 1.0  # a real grade-8 price, not capped to the raw price
