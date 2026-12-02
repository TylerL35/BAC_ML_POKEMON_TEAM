"""Fees, PSA tiers and the grade decision, checked against numbers worked out by hand
with the default settings (13.25% to $7,500 then 2.35%, $0.40 per order or $0.30 at <= $10)."""
import copy
import json

import pytest

from pokeprice.economics import (ebay_fee, grade_decision, grading_cost, net_proceeds, tier_for_value,
                                 total_for_net)
from pokeprice.settings import SettingsError, load_settings


@pytest.fixture
def s(tmp_path):
    return load_settings(tmp_path / "none.json")   # defaults only


@pytest.mark.parametrize("total,fee", [
    (100.0, 13.25 + 0.40),
    (8.0, 1.06 + 0.30),
    (10.0, 1.325 + 0.30),
    (10.01, 0.1325 * 10.01 + 0.40),
    (10000.0, 0.1325 * 7500 + 0.0235 * 2500 + 0.40),
])
def test_ebay_fee(s, total, fee):
    assert ebay_fee(total, s) == pytest.approx(fee)
    assert net_proceeds(total, s, graded=False) == pytest.approx(total - fee)


def test_sales_tax_and_shipping_settings(s):
    s["ebay"]["buyer_sales_tax_rate"] = 0.10
    s["ebay"]["seller_shipping_cost_graded"] = 5.0
    assert ebay_fee(100.0, s) == pytest.approx(0.1325 * 110 + 0.40)
    assert net_proceeds(100.0, s, graded=True) == pytest.approx(100 - 14.975 - 5.0)
    assert net_proceeds(100.0, s, graded=False) == pytest.approx(100 - 14.975)


def test_total_for_net(s):
    assert total_for_net(86.35, s, graded=False) == pytest.approx(100.0, abs=1e-4)
    # Just above $10 the per-order fee steps up, so $8.70 net needs (8.70 + 0.40) / 0.8675.
    assert total_for_net(8.70, s, graded=False) == pytest.approx(9.10 / 0.8675, abs=1e-4)
    assert total_for_net(5.0, s, graded=False) == pytest.approx(5.30 / 0.8675, abs=1e-4)
    for target in (0.5, 3.0, 8.37, 8.9, 50.0, 7000.0, 20000.0):
        t = total_for_net(target, s, graded=False)
        assert net_proceeds(t, s, graded=False) >= target - 1e-6
        assert net_proceeds(t - 0.01, s, graded=False) < target or t < 0.02


def test_tiers(s):
    assert tier_for_value(400, s)["name"] == "Standard"         # Value is disabled by default
    assert tier_for_value(1000, s)["name"] == "Standard"
    assert tier_for_value(1000.01, s)["name"] == "Priority"
    assert tier_for_value(25000, s)["name"] == "Premium 1"
    assert tier_for_value(25000.01, s) is None
    s["psa"]["tiers"][0]["enabled"] = True
    assert tier_for_value(400, s)["name"] == "Value"


PROBS = {8: 0.2, 9: 0.5, 10: 0.3}
PRICES = {8: 100.0, 9: 300.0, 10: 1200.0}


def test_grading_cost_with_upcharge(s):
    gc = grading_cost(PRICES, PROBS, s)
    assert gc.declared_value == pytest.approx(530.0)
    assert gc.declared_tier["name"] == "Standard"
    assert gc.tier_by_grade == {8: "Standard", 9: "Standard", 10: "Priority"}   # $1,200 PSA 10 is upcharged
    assert gc.cost_by_grade == {8: 59.99, 9: 59.99, 10: 79.99}
    assert gc.expected_cost == pytest.approx(0.7 * 59.99 + 0.3 * 79.99)


def test_grading_cost_insurance_and_shipping(s):
    s["psa"]["insurance_rate"] = 0.02
    s["psa"]["shipping_and_handling_per_card"] = 10.0
    gc = grading_cost(PRICES, PROBS, s)
    # insured value = max(declared 530, outcome value); all above $499
    assert gc.cost_by_grade[8] == pytest.approx(59.99 + 0.02 * 530 + 10)
    assert gc.cost_by_grade[10] == pytest.approx(79.99 + 0.02 * 1200 + 10)


def test_grading_cost_above_all_tiers(s):
    assert grading_cost({10: 30000.0}, {10: 1.0}, s) is None
    d = grade_decision(100.0, {10: 30000.0}, {10: 1.0}, s)
    assert d["recommendation"] is None and d["grade_then_sell"] is None


def test_decision_numbers(s):
    d = grade_decision(150.0, PRICES, PROBS, s, paid=100.0)
    raw_net = 150 - (0.1325 * 150 + 0.40)
    nets = {8: 100 - 13.65 - 59.99, 9: 300 - (39.75 + 0.40) - 59.99, 10: 1200 - (159.0 + 0.40) - 79.99}
    exp_net = sum(PROBS[g] * nets[g] for g in PROBS)
    assert d["sell_raw_now"]["net"] == pytest.approx(raw_net, abs=0.005)
    assert d["sell_raw_now"]["profit"] == pytest.approx(raw_net - 100, abs=0.005)
    g = d["grade_then_sell"]
    assert g["expected_net"] == pytest.approx(exp_net, abs=0.005)
    assert g["expected_profit"] == pytest.approx(exp_net - 100, abs=0.005)
    assert g["expected_sale_total"] == pytest.approx(530.0)
    assert g["worst_case_net"] == pytest.approx(nets[8], abs=0.005)
    assert g["chance_grading_beats_raw"] == pytest.approx(0.8)          # PSA 8 outcome loses to selling raw
    assert g["by_grade"][8]["beats_selling_raw"] is False
    assert d["expected_gain_from_grading"] == pytest.approx(exp_net - raw_net, abs=0.01)
    assert d["recommendation"] == "grade"


def test_decision_sell_raw_and_threshold(s):
    d = grade_decision(150.0, {8: 120.0, 9: 160.0, 10: 220.0}, PROBS, s)
    assert d["recommendation"] == "sell_raw" and "less than selling raw" in d["reason"]
    assert d["sell_raw_now"]["profit"] is None and d["grade_then_sell"]["expected_profit"] is None
    d = grade_decision(150.0, PRICES, PROBS, s)
    s["decision"]["min_expected_gain"] = d["expected_gain_from_grading"] + 1
    d2 = grade_decision(150.0, PRICES, PROBS, s)
    assert d2["recommendation"] == "sell_raw" and "threshold" in d2["reason"]


def test_user_settings_override(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text(json.dumps({"ebay": {"final_value_fee_rate": 0.12}, "psa": {"tiers": [
        {"name": "Only", "fee": 25.0, "max_declared_value": 100000, "enabled": True}]}}))
    s = load_settings(f)
    assert s["ebay"]["final_value_fee_rate"] == 0.12 and s["ebay"]["per_order_fee"] == 0.40
    assert [t["name"] for t in s["psa"]["tiers"]] == ["Only"]
    assert s["psa"]["tiers"][0]["turnaround_business_days"] is None


@pytest.mark.parametrize("override,msg", [
    ({"ebay": {"final_value_fee_rate": 13.25}}, "fraction"),
    ({"ebay": {"fee_typo": 1}}, "unknown setting"),
    ({"psa": {"tiers": []}}, "non-empty"),
    ({"psa": {"tiers": [{"name": "X", "fee": 10, "max_declared_value": 100, "enabled": False}]}}, "enabled"),
    ({"psa": {"tiers": [{"name": "X", "fee": "ten", "max_declared_value": 100, "enabled": True}]}}, "fee"),
    ({"hold": {"min_snapshots": 1}}, "min_snapshots"),
])
def test_bad_settings_rejected(tmp_path, override, msg):
    f = tmp_path / "settings.json"
    f.write_text(json.dumps(override))
    with pytest.raises(SettingsError, match=msg):
        load_settings(f)


def test_broken_settings_json(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text("{oops")
    with pytest.raises(SettingsError, match="not valid JSON"):
        load_settings(f)


def test_example_settings_file_matches_defaults():
    from pokeprice import config

    ex = json.loads((config.ROOT / "settings.example.json").read_text())
    defaults = json.loads((config.ROOT / "pokeprice" / "default_settings.json").read_text())
    ex.pop("_readme"), defaults.pop("_readme")
    assert ex == defaults
    assert load_settings(config.ROOT / "settings.example.json") == load_settings(config.ROOT / "missing.json")
    assert copy.deepcopy(defaults)
