"""Money math: eBay selling fees, PSA grading cost, and the grade-or-sell-raw decision.

All prices are what the buyer pays for the item plus shipping (the same basis the price
model is trained on).  All rates and fees come from settings (see settings.py).
"""
from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------- eBay

def ebay_fee(total: float, s: dict) -> float:
    """eBay final value fee + per-order fee for a sale whose item+shipping total is `total`.

    eBay charges the percentage on the whole order amount including the buyer's sales tax.
    """
    e = s["ebay"]
    base = total * (1.0 + e["buyer_sales_tax_rate"])
    thr = e["final_value_fee_threshold"]
    fvf = e["final_value_fee_rate"] * min(base, thr) + e["final_value_fee_rate_above_threshold"] * max(base - thr, 0.0)
    order = e["per_order_fee_small_order"] if base <= e["small_order_max_total"] else e["per_order_fee"]
    return fvf + order


def net_proceeds(total: float, s: dict, graded: bool) -> float:
    """What the seller keeps: sale total minus eBay fees minus the seller's own shipping cost."""
    ship = s["ebay"]["seller_shipping_cost_graded" if graded else "seller_shipping_cost_raw"]
    return total - ebay_fee(total, s) - ship


def total_for_net(target: float, s: dict, graded: bool, hi: float = 1e7) -> float | None:
    """Smallest sale total whose net proceeds reach `target` (None if above `hi`).

    Net proceeds rise with price except for one small drop where the per-order fee steps up,
    so each side of that step is searched separately (each side is monotone).
    """
    e = s["ebay"]
    step = e["small_order_max_total"] / (1.0 + e["buyer_sales_tax_rate"])

    def search(lo: float, top: float) -> float | None:
        if net_proceeds(top, s, graded) < target:
            return None
        if net_proceeds(lo, s, graded) >= target:
            return lo
        for _ in range(200):
            mid = (lo + top) / 2
            if net_proceeds(mid, s, graded) >= target:
                top = mid
            else:
                lo = mid
            if top - lo < 1e-6:
                break
        return top

    first = search(0.0, step)
    return first if first is not None else search(step + 1e-9, hi)


# ---------------------------------------------------------------- PSA

def enabled_tiers(s: dict) -> list[dict]:
    return sorted((t for t in s["psa"]["tiers"] if t["enabled"]), key=lambda t: t["max_declared_value"])


def tier_for_value(value: float, s: dict) -> dict | None:
    """Cheapest enabled PSA tier whose declared-value cap covers `value` (None if none does)."""
    for t in enabled_tiers(s):
        if value <= t["max_declared_value"]:
            return t
    return None


@dataclass
class GradingCost:
    declared_value: float
    declared_tier: dict
    cost_by_grade: dict[int, float]      # total grading cost if the card comes back at that grade
    tier_by_grade: dict[int, str]
    expected_cost: float


def grading_cost(price_by_grade: dict[int, float], probs: dict[int, float], s: dict) -> GradingCost | None:
    """Expected PSA cost for one card.

    The card is declared at its expected graded value and submitted at the tier covering that.
    If it comes back worth more than that tier's cap, PSA upcharges to the tier that covers the
    graded value, so each grade outcome is costed at max(declared tier, tier for its value).
    Returns None when even the highest enabled tier cannot cover a possible outcome.
    """
    p = s["psa"]
    declared = float(sum(probs[g] * price_by_grade[g] for g in probs))
    t_decl = tier_for_value(declared, s)
    if t_decl is None:
        return None
    cost, names = {}, {}
    for g in probs:
        v = price_by_grade[g]
        t_out = tier_for_value(v, s)
        if t_out is None:
            return None
        t = t_out if t_out["max_declared_value"] > t_decl["max_declared_value"] else t_decl
        insured = max(declared, v)
        insurance = p["insurance_rate"] * insured if insured > p["insurance_applies_above_declared_value"] else 0.0
        cost[g] = t["fee"] + insurance + p["shipping_and_handling_per_card"]
        names[g] = t["name"]
    return GradingCost(declared, t_decl, cost, names, float(sum(probs[g] * cost[g] for g in probs)))


def capped_value_by_grade(price_by_grade: dict[int, float], raw_total: float,
                          only_top_grades: bool) -> dict[int, float]:
    """The per-grade values the expected-value maths uses.

    Cardlab can send only P(8), P(9), P(10), and then its P(8) means "PSA 8 or lower": that
    bucket holds every sub-8 outcome, so it cannot be worth more than selling the card raw.
    It is therefore valued at ``min(PSA 8 price, raw_total)``. The *displayed* PSA 8 price is
    not touched — only the expected value, the grade-or-sell-raw decision and the PSA
    grading cost, which all price "what if this comes back an 8".  A full distribution
    (every grade 1-10) is returned unchanged, and so is one without an 8.
    """
    values = dict(price_by_grade)
    if only_top_grades and 8 in values:
        values[8] = min(values[8], float(raw_total))
    return values


# ---------------------------------------------------------------- the decision

def grade_decision(raw_total: float, price_by_grade: dict[int, float], probs: dict[int, float], s: dict,
                   paid: float | None = None) -> dict:
    """Compare selling raw now with grading at PSA and then selling.

    raw_total:      sale total if sold raw (user's raw price, or the model's raw estimate)
    price_by_grade: predicted sale total at each PSA grade that has a probability
    probs:          grade probabilities (sum to 1)
    paid:           what the card cost you; adds profit figures when given
    """
    raw_net = net_proceeds(raw_total, s, graded=False)
    raw = {
        "sale_total": round(raw_total, 2),
        "ebay_fees": round(ebay_fee(raw_total, s), 2),
        "seller_shipping": s["ebay"]["seller_shipping_cost_raw"],
        "net": round(raw_net, 2),
        "profit": None if paid is None else round(raw_net - paid, 2),
    }
    gc = grading_cost(price_by_grade, probs, s)
    out = {"sell_raw_now": raw, "paid": paid}
    if gc is None:
        out["grade_then_sell"] = None
        out["recommendation"] = None
        out["reason"] = ("A possible graded value is above the highest enabled PSA tier in settings; "
                         "grading cost cannot be computed. Add a higher tier to settings.json.")
        return out
    outcomes = {}
    exp_gross = exp_fees = exp_net = p_better = 0.0
    for g in sorted(probs, reverse=True):
        gross = price_by_grade[g]
        fee = ebay_fee(gross, s)
        net = net_proceeds(gross, s, graded=True) - gc.cost_by_grade[g]
        outcomes[g] = {
            "probability": round(probs[g], 4), "sale_total": round(gross, 2), "ebay_fees": round(fee, 2),
            "grading_cost": round(gc.cost_by_grade[g], 2), "psa_tier": gc.tier_by_grade[g], "net": round(net, 2),
            "beats_selling_raw": net > raw_net,
        }
        exp_gross += probs[g] * gross
        exp_fees += probs[g] * fee
        exp_net += probs[g] * net
        p_better += probs[g] * (net > raw_net)
    gain = exp_net - raw_net
    worst = min(outcomes.values(), key=lambda o: o["net"])
    graded = {
        "expected_sale_total": round(exp_gross, 2),
        "expected_ebay_fees": round(exp_fees, 2),
        "seller_shipping": s["ebay"]["seller_shipping_cost_graded"],
        "expected_grading_cost": round(gc.expected_cost, 2),
        "declared_value": round(gc.declared_value, 2),
        "submission_tier": gc.declared_tier["name"],
        "turnaround_business_days": gc.declared_tier.get("turnaround_business_days"),
        "expected_net": round(exp_net, 2),
        "expected_profit": None if paid is None else round(exp_net - paid, 2),
        "worst_case_net": worst["net"],
        "chance_grading_beats_raw": round(p_better, 4),
        "by_grade": outcomes,
    }
    threshold = s["decision"]["min_expected_gain"]
    rec = "grade" if gain > threshold else "sell_raw"
    out.update(
        grade_then_sell=graded,
        expected_gain_from_grading=round(gain, 2),
        recommendation=rec,
        reason=(
            f"Grading is expected to net ${gain:,.2f} more than selling raw"
            if rec == "grade" else
            f"Grading is expected to net ${-gain:,.2f} less than selling raw" if gain < 0 else
            f"Expected gain from grading (${gain:,.2f}) is not above the ${threshold:,.2f} threshold in settings"
        ) + f" (after eBay fees and an expected ${gc.expected_cost:,.2f} PSA cost).",
    )
    return out
