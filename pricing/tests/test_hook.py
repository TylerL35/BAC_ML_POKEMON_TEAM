"""The service-facing hook: contract keys, grade mapping, no NaN, loud failures.

No network, no data directory and no trained model: ``value_card`` is monkeypatched
with a canned result.  The canned prices are synthetic and say nothing about what
a real card is worth.
"""
from __future__ import annotations

import math

import pytest

from pokeprice import hook
from pokeprice import value as value_module

CONTRACT_KEYS = {
    "price_psa8",
    "price_psa9",
    "price_psa10",
    "expected_value",
    "currency",
    "as_of",
    "price_raw",
    "warnings",
}


def _entry(price):
    return {"probability": 1 / 3, "price": price, "low": price, "high": price}


def _canned(key_type=str, psa9=95.0):
    """A value_card answer shaped like the real one, with synthetic prices."""
    by_grade = {
        key_type(8): _entry(80.0),
        key_type(9): _entry(psa9),
        key_type(10): _entry(120.0),
    }
    return {
        "prices": {"raw": {"price": 40.5, "low": 30.0, "high": 50.0}, "by_grade": by_grade},
        "expected_value": {"if_graded": 91.75, "raw": 40.5},
        "model": {"trained": "2026-11-30"},
        "warnings": ["No listings of this exact card were in the training data."],
    }


@pytest.mark.parametrize("key_type", [int, str], ids=["int-grade-keys", "str-grade-keys"])
def test_price_returns_the_contract_keys_and_maps_grades(monkeypatch, key_type):
    monkeypatch.setattr(value_module, "value_card", lambda record: _canned(key_type))

    out = hook.price("sv01-001", 0.2, 0.5, 0.3)

    assert set(out) == CONTRACT_KEYS
    assert out["price_psa8"] == 80.0
    assert out["price_psa9"] == 95.0
    assert out["price_psa10"] == 120.0
    assert out["expected_value"] == 91.75
    assert out["price_raw"] == 40.5
    assert out["currency"] == "USD"
    assert out["as_of"] == "2026-11-30"
    assert out["warnings"] == ["No listings of this exact card were in the training data."]
    for name in ("price_psa8", "price_psa9", "price_psa10", "expected_value", "price_raw"):
        assert isinstance(out[name], float)
    assert isinstance(out["currency"], str)
    assert isinstance(out["as_of"], str)
    assert isinstance(out["warnings"], list)


def test_price_builds_the_cardlab_record_the_pipeline_expects(monkeypatch):
    seen = {}

    def fake_value_card(record):
        seen["record"] = record
        return _canned()

    monkeypatch.setattr(value_module, "value_card", fake_value_card)

    hook.price("sv01-001", 0.2, 0.5, 0.3)

    assert seen["record"] == {
        "schema_version": 1,
        "card_id": "sv01-001",
        "grade_probabilities": {"8": 0.2, "9": 0.5, "10": 0.3},
    }


def test_a_nan_price_is_none_never_nan(monkeypatch):
    monkeypatch.setattr(value_module, "value_card", lambda record: _canned(psa9=float("nan")))

    out = hook.price("sv01-001", 0.2, 0.5, 0.3)

    assert out["price_psa9"] is None
    assert out["price_psa8"] == 80.0
    assert out["price_psa10"] == 120.0
    numbers = [v for v in out.values() if isinstance(v, float)]
    assert numbers and all(math.isfinite(v) for v in numbers)


def test_a_missing_model_or_catalog_propagates(monkeypatch):
    def no_model(record):
        raise FileNotFoundError("No trained price model. Run `collect`, `images` and `train` first.")

    monkeypatch.setattr(value_module, "value_card", no_model)

    with pytest.raises(FileNotFoundError):
        hook.price("sv01-001", 0.2, 0.5, 0.3)
