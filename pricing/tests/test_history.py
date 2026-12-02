"""Collection rounds, price history, trend estimates and hold time.  All prices are SYNTHETIC."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from pokeprice.economics import net_proceeds
from pokeprice.history import (DAYS_PER_MONTH, age_curve_trend, build_price_history, fit_age_curve,
                               growth_estimate, hold_time, months_to_profit_graded, months_to_profit_raw,
                               snapshot_trend)
from pokeprice.settings import load_settings

from .conftest import has_data

needs_catalog = pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")


@pytest.fixture
def s(tmp_path):
    return load_settings(tmp_path / "none.json")


# ---------------------------------------------------------------- hold-time math

def test_months_to_profit_raw(s):
    need = (120 + 0.40) / 0.8675                       # sale total that nets $120
    assert months_to_profit_raw(100.0, 120.0, 0.01, s) == pytest.approx(math.log(need / 100) / 0.01, rel=1e-6)
    assert months_to_profit_raw(100.0, 50.0, 0.01, s) == 0.0           # already profitable
    assert months_to_profit_raw(100.0, 50.0, -0.05, s) == 0.0
    assert months_to_profit_raw(100.0, 120.0, 0.0, s) is None          # flat prices never get there
    assert months_to_profit_raw(100.0, 120.0, -0.01, s) is None


def test_months_to_profit_graded_matches_brute_force(s):
    prices, probs, cost = {9: 200.0, 10: 500.0}, {9: 0.6, 10: 0.4}, {9: 59.99, 10: 59.99}

    def exp_net(t, g):
        return sum(p * (net_proceeds(prices[k] * math.exp(g * t), s, True) - cost[k]) for k, p in probs.items())

    g, paid = 0.02, 300.0
    t = months_to_profit_graded(prices, probs, cost, paid, g, s, earliest=0.0, horizon=60)
    grid = np.arange(0, 60, 0.001)
    first = grid[np.argmax([exp_net(x, g) >= paid for x in grid])]
    assert t == pytest.approx(first, abs=2e-3)
    # Cannot sell before PSA returns the card.
    assert months_to_profit_graded(prices, probs, cost, 10.0, g, s, earliest=2.0, horizon=60) == 2.0
    assert months_to_profit_graded(prices, probs, cost, 5000.0, g, s, earliest=0.0, horizon=60) is None
    assert months_to_profit_graded(prices, probs, cost, paid, 0.0, s, earliest=0.0, horizon=60) is None


def _decision(paid, raw=100.0, tad=None):
    return {"paid": paid, "sell_raw_now": {"sale_total": raw},
            "grade_then_sell": {"turnaround_business_days": tad}}


def test_hold_time_statuses(s):
    trend = {"method": "x", "label": "x", "monthly_log_growth": 0.01, "low": -0.01, "high": 0.03}
    prices, probs, cost = {10: 400.0}, {10: 1.0}, {10: 59.99}
    h = hold_time(_decision(120.0), prices, probs, cost, trend, trend, s)
    raw = h["sell_raw"]
    assert raw["central"]["status"] == "hold" and raw["central"]["months"] == pytest.approx(
        math.log((120.4 / 0.8675) / 100) / 0.01, abs=0.05)
    assert raw["optimistic"]["months"] < raw["central"]["months"]
    assert raw["pessimistic"] == {"months": None, "status": "not_within_horizon"}
    assert h["grade_then_sell"]["central"]["status"] == "profitable_now"
    assert "turnaround is not set" in h["grade_note"]
    # 21 business days = 29.4 calendar days
    h = hold_time(_decision(120.0, tad=21), prices, probs, cost, trend, trend, s)
    assert h["grading_turnaround_months"] == pytest.approx(29.4 / DAYS_PER_MONTH, abs=0.05)
    assert h["grade_then_sell"]["central"]["status"] == "hold"
    assert h["grade_then_sell"]["central"]["months"] == pytest.approx(29.4 / DAYS_PER_MONTH, abs=0.05)
    # No purchase price -> not available; no trend -> only "already profitable" can be answered.
    assert hold_time(_decision(None), prices, probs, cost, trend, trend, s)["available"] is False
    h = hold_time(_decision(120.0), prices, probs, cost, None, None, s)
    assert h["sell_raw"]["central"]["status"] == "no_trend_estimate"
    assert h["grade_then_sell"]["central"]["status"] == "profitable_now"


# ---------------------------------------------------------------- price history

def _listing(card_id, title, price, day, rnd, i):
    return {"item_id": f"v1|{card_id}|{i}", "card_id": card_id, "title": title, "price": price, "currency": "USD",
            "shipping": 0.0, "collected": (pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)).isoformat() + "Z",
            "round": rnd}


@needs_catalog
def test_price_history_and_snapshot_trend(s):
    g = 0.03                                            # planted: +3% (log) per month
    rows = []
    for rnd, day in enumerate([0, 45, 90, 135, 180]):
        level = 100 * math.exp(g * day / DAYS_PER_MONTH)
        for i, mult in enumerate([0.9, 1.0, 1.1]):
            # The same three listings are seen every round (item ids repeat across rounds).
            rows.append(_listing("sv3pt5-199", "Charizard ex 199/165 151 NM", level * mult, day, rnd, i))
        rows.append(_listing("sv3pt5-199", "Charizard ex 199/165 151 PSA 10", level * 5, day, rnd, 9))
    hist = build_price_history(pd.DataFrame(rows), save=False)
    raw = hist[hist.bucket == "raw"].sort_values("round")
    assert list(raw.n) == [3] * 5 and list(raw["round"]) == [0, 1, 2, 3, 4]
    assert set(hist.bucket) == {"raw", "PSA 10"}
    t = snapshot_trend(hist, "sv3pt5-199", "raw", s)
    assert t["method"] == "price_history" and t["monthly_log_growth"] == pytest.approx(g, abs=1e-3)
    assert t["low"] <= g <= t["high"] and t["n_snapshots"] == 5
    assert snapshot_trend(hist, "sv3pt5-199", "PSA 10", s) is None        # 1 listing per snapshot < 2
    s["hold"]["min_listings_per_snapshot"] = 1
    assert snapshot_trend(hist, "sv3pt5-199", "PSA 10", s)["monthly_log_growth"] == pytest.approx(g, abs=1e-3)
    s["hold"]["min_snapshots"] = 6
    assert snapshot_trend(hist, "sv3pt5-199", "raw", s) is None
    s["hold"]["min_snapshots"], s["hold"]["min_span_days"] = 3, 200
    assert snapshot_trend(hist, "sv3pt5-199", "raw", s) is None
    # Legacy listings with no "round" field are round 0.
    legacy = pd.DataFrame(rows[:4]).drop(columns="round")
    assert set(build_price_history(legacy, save=False)["round"]) == {0}


@needs_catalog
def test_age_curve_recovers_planted_slope(s):
    from pokeprice.catalog import load_catalog

    cat = load_catalog()
    rng = np.random.default_rng(0)
    beta = 0.25                                        # planted: +25% (log) per year of set age
    rows = []
    collected = pd.Timestamp("2026-11-01")
    for rarity, base in (("Illustration Rare", 3.0), ("Common", 0.0)):
        cards = cat[cat.rarity == rarity].groupby("set_id").head(4)
        for c in cards.itertuples():
            age = (collected - pd.Timestamp(c.release_date)).days / 365.25
            y = base + beta * age + rng.normal(0, 0.05)
            rows.append({"card_id": c.card_id, "is_graded": False, "total_price": float(np.exp(y)),
                         "collected": collected.isoformat() + "Z"})
    ac = fit_age_curve(pd.DataFrame(rows), cat, s)
    for rarity in ("Illustration Rare", "Common"):
        r = ac["by_rarity"][rarity]
        assert r["yearly_log_growth"] == pytest.approx(beta, abs=0.05)
        assert r["low"] <= beta <= r["high"] and r["n_sets"] >= 4
    assert ac["pooled"]["yearly_log_growth"] == pytest.approx(beta, abs=0.05)
    t = age_curve_trend(ac, "Common")
    assert t["monthly_log_growth"] == pytest.approx(ac["by_rarity"]["Common"]["yearly_log_growth"] / 12)
    assert "pooled" in age_curve_trend(ac, "Hyper Rare")["label"]          # not fitted -> pooled
    assert age_curve_trend({"by_rarity": {}, "pooled": None}, "Common") is None


@needs_catalog
def test_growth_estimate_prefers_own_history(s):
    hist = pd.DataFrame({
        "card_id": "sv1-1", "bucket": "raw", "round": [0, 1, 2], "n": 5,
        "median_total": [10.0, 11.0, 12.1], "date": pd.to_datetime(["2026-01-01", "2026-03-01", "2026-05-01"])})
    ac = {"by_rarity": {"Common": {"yearly_log_growth": 0.12, "low": 0.0, "high": 0.2, "n_sets": 5, "n_cards": 50,
                                   "age_range_years": [1, 3]}}, "pooled": None}
    assert growth_estimate("sv1-1", "Common", "raw", hist, ac, s)["method"] == "price_history"
    g = growth_estimate("sv1-1", "Common", "PSA 10", hist, ac, s)
    assert g["method"] == "price_history" and "raw trend applied" in g["label"]
    g = growth_estimate("sv1-2", "Common", "PSA 10", hist, ac, s)
    assert g["method"] == "age_curve" and "applied to graded" in g["label"]
    assert growth_estimate("sv1-2", "Hyper Rare", "raw", hist, ac, s) is None


# ---------------------------------------------------------------- collection rounds

class FakeClient:
    """Stands in for eBay: one listing per query, priced by round."""

    def __init__(self, price):
        self.calls, self.price = 0, price

    def search(self, q, limit=200, filters=None):
        self.calls += 1
        return {"itemSummaries": [{"itemId": f"v1|{abs(hash(q)) % 10**9}|0", "title": q,
                                   "price": {"value": str(self.price), "currency": "USD"}}]}


@needs_catalog
def test_collect_rounds(tmp_path, monkeypatch):
    from pokeprice import config, ebay

    for name in ("DATA_DIR", "REF_IMAGE_DIR", "LISTING_IMAGE_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(config, "LISTINGS_PATH", tmp_path / "listings.jsonl")
    monkeypatch.setattr(config, "COLLECT_STATE_PATH", tmp_path / "state.json")
    # A state file written by version 0.1.0, part-way through.
    config.COLLECT_STATE_PATH.write_text(json.dumps({"done": []}))

    r = ebay.collect(max_calls=10, client=FakeClient(10))
    assert r == {"round": 0, "new_listings": 10, "calls": 10, "finished": False}
    with pytest.raises(ebay.EbayError, match="not finished"):
        ebay.collect(new_round=True, client=FakeClient(10))
    r = ebay.collect(max_calls=10**6, client=FakeClient(10))
    assert r["finished"] and r["round"] == 0
    n0 = sum(1 for _ in open(config.LISTINGS_PATH))
    assert ebay.collect(client=FakeClient(10)) == {"round": 0, "new_listings": 0, "calls": 0, "finished": True}

    r = ebay.collect(new_round=True, max_calls=10**6, client=FakeClient(20))
    assert r["round"] == 1 and r["finished"] and r["new_listings"] == n0      # same items, recorded again
    rows = [json.loads(line) for line in open(config.LISTINGS_PATH)]
    assert {x["round"] for x in rows} == {0, 1}
    assert {x["price"] for x in rows if x["round"] == 1} == {20.0}
    st = json.loads(config.COLLECT_STATE_PATH.read_text())
    assert st["version"] == 2 and st["round"] == 1 and st["finished"] is True


@needs_catalog
def test_training_keeps_latest_price_per_listing():
    from pokeprice.dataset import clean_listings

    a = _listing("sv3pt5-199", "Charizard ex 199/165 151 NM", 100.0, 0, 0, 1)
    b = _listing("sv3pt5-199", "Charizard ex 199/165 151 NM", 150.0, 60, 1, 1)
    out = clean_listings(pd.DataFrame([b, a]))
    assert len(out) == 1 and out.price.iloc[0] == 150.0
    c = dict(a, price=999.0, collected=None)              # undated copy must not count as newest
    out = clean_listings(pd.DataFrame([b, c]))
    assert out.price.iloc[0] == 150.0


def test_age_curve_without_dates(s):
    assert fit_age_curve(pd.DataFrame({"card_id": [], "is_graded": []}), None, s) == {"by_rarity": {}, "pooled": None}
