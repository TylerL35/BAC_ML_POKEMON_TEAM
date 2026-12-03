"""Cardlab result in -> expected value, grade-or-sell-raw decision, and hold time out.

This path does not identify or grade the card itself: the card and its grade probabilities
come from Cardlab (see cardlab.py for the input format).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import cardlab
from . import model as M
from .catalog import load_catalog
from .economics import capped_value_by_grade, grade_decision, grading_cost
from .history import growth_estimate, hold_time, load_price_history
from .settings import load_settings


def _num(x: float) -> float:
    return round(float(x), 2)


def _check_price(name: str, v: float | None) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be a number of dollars >= 0, got {v!r}")
    return float(v)


def value_card(source, paid: float | None = None, raw_price: float | None = None, bundle: dict | None = None,
               settings: dict | None = None, history: pd.DataFrame | None = None) -> dict:
    """Value one card from a Cardlab result.

    source:     path to Cardlab JSON, or the parsed dict
    paid:       what you paid for the card (enables profit and hold-time figures)
    raw_price:  what the card sells for raw today (replaces the model's raw estimate as the
                "sell raw now" option)
    The grade-or-sell-raw decision is made when paid or raw_price is given.
    """
    paid = _check_price("paid", paid)
    raw_price = _check_price("raw_price", raw_price)
    s = settings if settings is not None else load_settings()
    catalog = load_catalog()
    rec = cardlab.load_one(source, catalog)
    bundle = bundle if bundle is not None else M.load_bundle()
    if bundle is None:
        raise FileNotFoundError("No trained price model. Run `collect`, `images` and `train` first.")
    c = catalog.set_index("card_id").loc[rec.card_id]
    probs = rec.grade_probs
    warnings: list[str] = []

    # --- price the card raw and at every grade Cardlab gave a probability for
    feats = cardlab.to_features(rec)
    front = rec.centering.get("front", {})
    common = {
        "card_id": rec.card_id, **feats,
        # Cardlab's front centering uses the same convention as pokeprice's own measurement.
        "centering_lr": front.get("lr", np.nan) if front.get("lr") is not None else np.nan,
        "centering_tb": front.get("tb", np.nan) if front.get("tb") is not None else np.nan,
    }
    rows = [{**common, "is_graded": 0.0, "grade": np.nan, "grader": None}]
    grades = sorted(probs, reverse=True)
    rows += [{**common, "is_graded": 1.0, "grade": float(g), "grader": "PSA"} for g in grades]
    p = M.predict_rows(bundle, pd.DataFrame(rows))
    model_raw = p.iloc[0]
    by_grade = {g: p.iloc[i + 1] for i, g in enumerate(grades)}
    price_by_grade = {g: float(by_grade[g].price) for g in grades}

    raw_total = raw_price if raw_price is not None else float(model_raw.price)
    # Everything that prices "what if it comes back an 8" uses the capped bucket; the
    # per-grade prices reported below stay as the model predicted them.
    value_by_grade = capped_value_by_grade(price_by_grade, raw_total, rec.only_top_grades)
    exp_graded = float(sum(probs[g] * value_by_grade[g] for g in grades))

    if rec.only_top_grades and 8 in price_by_grade:
        warnings.append(
            f"Cardlab gives only P(8), P(9), P(10); P(8) = {probs.get(8, 0):.0%} means \"PSA 8 or lower\", so the "
            f"expected value, the grade-or-sell-raw decision and the PSA grading cost value that bucket at "
            f"min(PSA 8 price {_money(price_by_grade[8])}, raw price {_money(raw_total)}) = "
            f"{_money(value_by_grade[8])}. The PSA 8 price in the table is the model's own."
        )
    if bundle["market"]["all_med"].get(rec.card_id) is None:
        warnings.append("No listings of this exact card were in the training data; prices are extrapolated "
                        "from similar cards.")
    if bundle.get("cardlab_listings", 0) == 0:
        warnings.append(
            "The price model was trained without any Cardlab results, so the nine-region results do not change "
            "the prices yet; the grade probabilities do (through the expected value) and front centering does "
            "(through pokeprice's own centering feature). Import Cardlab results for training listings with "
            "`cardlab-import` and retrain to use them."
        )
    if raw_price is not None and model_raw.price > 0:
        ratio = raw_price / float(model_raw.price)
        if ratio > 2 or ratio < 0.5:
            warnings.append(f"Your raw price ${raw_price:,.2f} is far from the model's raw estimate "
                            f"${model_raw.price:,.2f}; graded prices still come from the model.")

    result = {
        "card": {"card_id": rec.card_id, "cardlab_card_id": rec.source_card_id, "name": c["name"],
                 "set": c["set_name"], "number": f"{c['number']}/{c['printed_total']}", "rarity": c["rarity"]},
        "cardlab": {
            "grade_probabilities": {g: round(v, 4) for g, v in probs.items()},
            "expected_grade": round(rec.expected_grade, 2),
            "predicted_grade": rec.predicted_grade,
            "centering": rec.centering,
            "regions": rec.regions,
        },
        "prices": {
            "raw": {"price": _num(model_raw.price), "low": _num(model_raw.low), "high": _num(model_raw.high),
                    "used_for_decision": _num(raw_total), "source": "you" if raw_price is not None else "model"},
            "by_grade": {g: {"probability": round(probs[g], 4), "price": _num(by_grade[g].price),
                             "low": _num(by_grade[g].low), "high": _num(by_grade[g].high)} for g in grades},
        },
        "expected_value": {
            "if_graded": _num(exp_graded),
            "raw": _num(raw_total),
            "note": "Sale totals (item + shipping) before eBay fees and grading cost. "
                    "If graded = sum over grades of P(grade) x price at that PSA grade.",
        },
        "decision": None,
        "hold_time": None,
        "model": {"trained": bundle["trained"], "listings": bundle["n_listings"],
                  "price_basis": bundle["price_basis"], "cardlab_training_listings": bundle.get("cardlab_listings", 0)},
        "warnings": warnings,
    }

    # --- grade or sell raw (needs a price from the user)
    if paid is None and raw_price is None:
        result["decision_note"] = "Give --paid and/or --raw-price to get the grade-or-sell-raw decision."
        return result
    decision = grade_decision(raw_total, value_by_grade, probs, s, paid=paid)
    result["decision"] = decision
    gc = grading_cost(value_by_grade, probs, s)
    if decision["grade_then_sell"] is not None:
        result["expected_value"]["best_option_net"] = max(decision["sell_raw_now"]["net"],
                                                          decision["grade_then_sell"]["expected_net"])
        if s["psa"]["shipping_and_handling_per_card"] == 0:
            warnings.append("PSA shipping/handling per card is 0 in settings; grading cost excludes shipping to "
                            "and from PSA.")
    if paid is not None and raw_price is None:
        warnings.append("No --raw-price given: 'sell raw now' uses the model's raw price estimate.")

    # --- how long to hold
    history = history if history is not None else load_price_history()
    age_curve = bundle.get("age_curve")
    likely = max(probs, key=probs.get)
    g_raw = growth_estimate(rec.card_id, c["rarity"], "raw", history, age_curve, s)
    g_graded = growth_estimate(rec.card_id, c["rarity"], f"PSA {likely}", history, age_curve, s)
    result["hold_time"] = hold_time(decision, price_by_grade, probs, gc.cost_by_grade if gc else None,
                                    g_raw, g_graded, s)
    return result


# ---------------------------------------------------------------- text report

def _money(v) -> str:
    if v is None:
        return "n/a"
    return f"-${-v:,.2f}" if v < 0 else f"${v:,.2f}"


def _hold_line(label: str, sc: dict | None, horizon: float) -> list[str]:
    if sc is None:
        return [f"  {label}: not available"]
    c = sc["central"]

    def fmt(x):
        if x["status"] == "profitable_now":
            return "profitable now"
        if x["status"] == "hold":
            return f"{x['months']:.1f} months"
        if x["status"] == "no_trend_estimate":
            return "no price-trend estimate yet"
        return f"not within {horizon:.0f} months"

    out = [f"  {label}: {fmt(c)}"]
    if sc.get("trend") and c["status"] != "profitable_now":
        t = sc["trend"]
        yearly = math.expm1(12 * t["monthly_log_growth"])
        out.append(f"      range {fmt(sc['optimistic'])} (optimistic) to {fmt(sc['pessimistic'])} (pessimistic); "
                   f"trend {yearly:+.0%}/year from {t['label']}")
    return out


def format_value_report(r: dict) -> str:
    c = r["card"]
    cl = r["cardlab"]
    out = [f"Card:            {c['name']}  -  {c['set']} {c['number']}  ({c['rarity']})  [{c['card_id']}]"]
    gp = ", ".join(f"PSA {g}: {p:.0%}" for g, p in sorted(cl["grade_probabilities"].items(), reverse=True))
    out.append(f"Cardlab grade:   {gp}  (expected {cl['expected_grade']:.2f})")
    pr = r["prices"]
    raw = pr["raw"]
    out.append(f"Raw price:       {_money(raw['price'])}  (range {_money(raw['low'])} - {_money(raw['high'])})")
    for g, v in pr["by_grade"].items():
        out.append(f"PSA {g:<2} price:    {_money(v['price'])}  (range {_money(v['low'])} - {_money(v['high'])}), "
                   f"chance {v['probability']:.0%}")
    ev = r["expected_value"]
    out.append(f"Expected value:  {_money(ev['if_graded'])} if graded, {_money(ev['raw'])} raw  (before fees)")
    d = r.get("decision")
    if d:
        sr = d["sell_raw_now"]
        out.append("")
        out.append(f"Sell raw now:    net {_money(sr['net'])} after {_money(sr['ebay_fees'])} eBay fees"
                   + (f"; profit {_money(sr['profit'])}" if sr["profit"] is not None else ""))
        g = d["grade_then_sell"]
        if g:
            out.append(f"Grade, then sell: expected net {_money(g['expected_net'])} after "
                       f"{_money(g['expected_ebay_fees'])} eBay fees and {_money(g['expected_grading_cost'])} PSA "
                       f"({g['submission_tier']} tier, declared {_money(g['declared_value'])})"
                       + (f"; expected profit {_money(g['expected_profit'])}" if g["expected_profit"] is not None else ""))
            out.append(f"                 worst case net {_money(g['worst_case_net'])}; chance grading beats "
                       f"selling raw: {g['chance_grading_beats_raw']:.0%}")
        verdict = {"grade": "GRADE IT before selling", "sell_raw": "SELL RAW (don't grade)", None: "no recommendation"}
        out.append(f"Recommendation:  {verdict[d['recommendation']]}. {d['reason']}")
        h = r.get("hold_time")
        if h:
            out.append("")
            if not h["available"]:
                out.append(f"Hold time:       {h['reason']}")
            else:
                out.append(f"Hold time to profit (paid {_money(h['paid'])}):")
                out += _hold_line("Sell raw", h["sell_raw"], h["horizon_months"])
                out += _hold_line("Grade first", h.get("grade_then_sell"), h["horizon_months"])
                if h.get("grade_note"):
                    out.append(f"      {h['grade_note']}")
    elif r.get("decision_note"):
        out.append(r["decision_note"])
    out += [f"Warning:         {w}" for w in r["warnings"]]
    return "\n".join(out)
