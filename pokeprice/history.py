"""Price trends and "how long to hold before selling at a profit".

Two ways to estimate how fast a card's price moves:

1. Price history (preferred).  Every `pokeprice collect` round is a dated snapshot of asking
   prices.  Once a card has enough snapshots spread over enough time (settings: hold.*), the
   trend is the Theil-Sen slope of log median price over time, with a 90% interval.
2. Card-age curve (rough, available now).  Older Scarlet & Violet sets are compared with newer
   ones at the same rarity: the slope of log price against set age.  This mixes "prices change
   as a set ages" with "some sets are simply more popular", so it is labelled rough.  Its
   interval comes from resampling whole sets.

Growth is expressed as a monthly log rate g: price after t months = price now x e^(g t).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config
from .economics import net_proceeds, total_for_net

DAYS_PER_MONTH = 365.25 / 12


# ---------------------------------------------------------------- snapshots

def listing_rounds(listings: pd.DataFrame) -> pd.Series:
    """Collection round of each listing; listings collected before rounds existed are round 0."""
    if "round" not in listings:
        return pd.Series(0, index=listings.index, dtype=int)
    return pd.to_numeric(listings["round"], errors="coerce").fillna(0).astype(int)


def bucket_of(df: pd.DataFrame) -> pd.Series:
    """'raw', 'PSA 1'..'PSA 10', or None (other graders, half grades)."""
    out = pd.Series(None, index=df.index, dtype=object)
    raw = ~df.is_graded.astype(bool)
    out[raw] = "raw"
    psa = df.is_graded.astype(bool) & (df.grader == "PSA") & df.grade.notna()
    whole = psa & (df.grade == df.grade.round())
    out[whole] = "PSA " + df.grade[whole].astype(int).astype(str)
    return out


def build_price_history(listings: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """One row per (card, bucket, round): median sale total, listing count and date."""
    from .dataset import clean_listings

    listings = listings.assign(round=listing_rounds(listings))
    parts = []
    for rnd, part in listings.groupby("round"):
        clean = clean_listings(part)
        if clean.empty:
            continue
        clean = clean.assign(bucket=bucket_of(clean), round=rnd,
                             when=pd.to_datetime(clean["collected"], errors="coerce", utc=True))
        clean = clean[clean.bucket.notna() & clean.when.notna()]
        g = clean.groupby(["card_id", "bucket", "round"])
        parts.append(pd.DataFrame({
            "median_total": g.total_price.median(),
            "n": g.size(),
            "date": g.when.median().dt.tz_localize(None),
        }).reset_index())
    hist = (pd.concat(parts, ignore_index=True) if parts else
            pd.DataFrame(columns=["card_id", "bucket", "round", "median_total", "n", "date"]))
    if save:
        config.ensure_dirs()
        hist.to_parquet(config.HISTORY_PATH, index=False)
    return hist


def load_price_history() -> pd.DataFrame | None:
    return pd.read_parquet(config.HISTORY_PATH) if config.HISTORY_PATH.exists() else None


def snapshot_trend(history: pd.DataFrame | None, card_id: str, bucket: str, s: dict) -> dict | None:
    """Trend from this card's own price snapshots, or None if there are not enough."""
    if history is None or history.empty:
        return None
    h = s["hold"]
    d = history[(history.card_id == card_id) & (history.bucket == bucket) & (history.n >= h["min_listings_per_snapshot"])]
    d = d.sort_values("date")
    if len(d) < h["min_snapshots"]:
        return None
    days = (d.date - d.date.iloc[0]).dt.total_seconds().to_numpy() / 86400.0
    if days[-1] < h["min_span_days"]:
        return None
    from scipy.stats import theilslopes

    y = np.log(d.median_total.to_numpy(float))
    slope, _icpt, lo, hi = theilslopes(y, days / DAYS_PER_MONTH, alpha=0.90)
    return {
        "method": "price_history", "label": f"this card's own {bucket} price history",
        "monthly_log_growth": float(slope), "low": float(lo), "high": float(hi),
        "n_snapshots": int(len(d)), "span_days": round(float(days[-1]), 1),
    }


# ---------------------------------------------------------------- card-age curve

def _theil(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import theilslopes

    return float(theilslopes(y, x)[0])


def fit_age_curve(train: pd.DataFrame, catalog: pd.DataFrame, s: dict, seed: int = 0) -> dict:
    """Cross-sectional slope of log raw price against set age, per rarity and pooled."""
    if "collected" not in train or train.empty:
        return {"by_rarity": {}, "pooled": None}
    h = s["hold"]
    cat = catalog.set_index("card_id")
    raw = train[~train.is_graded.astype(bool)].copy()
    if raw.empty:
        return {"by_rarity": {}, "pooled": None}
    when = pd.to_datetime(raw["collected"], errors="coerce", utc=True).dt.tz_localize(None)
    rel = pd.to_datetime(cat.loc[raw.card_id, "release_date"]).to_numpy()
    raw["age_years"] = (when.to_numpy() - rel) / np.timedelta64(1, "D") / 365.25
    raw["y"] = np.log(raw.total_price)
    raw = raw[np.isfinite(raw.age_years)]
    cards = raw.groupby("card_id").agg(y=("y", "median"), age=("age_years", "median")).join(cat[["set_id", "rarity"]])
    rng = np.random.default_rng(seed)

    def fit(cells: pd.DataFrame, n_cards: int) -> dict | None:
        # cells: one row per (set[, rarity]) with columns set_id, age, y
        sets = cells.set_id.unique()
        if len(sets) < h["age_curve_min_sets"] or n_cards < h["age_curve_min_cards"] or cells.age.nunique() < 3:
            return None
        slope = _theil(cells.age.to_numpy(), cells.y.to_numpy())
        boots = []
        by_set = {k: g for k, g in cells.groupby("set_id")}
        for _ in range(h["bootstrap_samples"]):
            pick = pd.concat([by_set[k] for k in rng.choice(sets, len(sets), replace=True)])
            if pick.age.nunique() >= 2:
                boots.append(_theil(pick.age.to_numpy(), pick.y.to_numpy()))
        lo, hi = np.percentile(boots, [5, 95]) if boots else (np.nan, np.nan)
        return {
            "yearly_log_growth": slope, "low": float(lo), "high": float(hi),
            "n_sets": int(len(sets)), "n_cards": int(n_cards),
            "age_range_years": [round(float(cells.age.min()), 2), round(float(cells.age.max()), 2)],
        }

    by_rarity = {}
    for rarity, g in cards.groupby("rarity"):
        cells = g.groupby("set_id").agg(y=("y", "median"), age=("age", "median")).reset_index()
        r = fit(cells, len(g))
        if r:
            by_rarity[rarity] = r
    # Pooled: remove each rarity's typical level, then fit across (set, rarity) cells.
    centred = cards.assign(y=cards.y - cards.groupby("rarity").y.transform("median"))
    cells = centred.groupby(["set_id", "rarity"]).agg(y=("y", "median"), age=("age", "median")).reset_index()
    return {"by_rarity": by_rarity, "pooled": fit(cells, len(cards))}


def age_curve_trend(age_curve: dict | None, rarity: str) -> dict | None:
    if not age_curve:
        return None
    r = age_curve["by_rarity"].get(rarity)
    label = f"rough card-age curve for {rarity} cards"
    if r is None:
        r = age_curve.get("pooled")
        label = "rough card-age curve pooled across rarities"
    if r is None:
        return None
    return {
        "method": "age_curve", "label": label,
        "monthly_log_growth": r["yearly_log_growth"] / 12, "low": r["low"] / 12, "high": r["high"] / 12,
        "n_sets": r["n_sets"], "n_cards": r["n_cards"], "age_range_years": r["age_range_years"],
    }


def growth_estimate(card_id: str, rarity: str, bucket: str, history, age_curve, s: dict) -> dict | None:
    """Best available trend: own price history for `bucket`, then own raw history, then the age curve."""
    t = snapshot_trend(history, card_id, bucket, s)
    if t is None and bucket != "raw":
        t = snapshot_trend(history, card_id, "raw", s)
        if t is not None:
            t = {**t, "label": t["label"] + " (raw trend applied to graded prices)"}
    if t is None:
        t = age_curve_trend(age_curve, rarity)
        if t is not None and bucket != "raw":
            t = {**t, "label": t["label"] + " (fitted on raw prices, applied to graded prices)"}
    return t


# ---------------------------------------------------------------- hold time

def _months_status(t: float | None, horizon: float) -> dict:
    if t is None or t > horizon:
        return {"months": None, "status": "not_within_horizon"}
    return {"months": round(t, 1), "status": "profitable_now" if t == 0 else "hold"}


def months_to_profit_raw(raw_total: float, paid: float, g: float, s: dict) -> float | None:
    """Months until selling raw nets at least `paid`; 0 if it already does; None if never."""
    if net_proceeds(raw_total, s, graded=False) >= paid:
        return 0.0
    need = total_for_net(paid, s, graded=False)
    if need is None or g <= 0 or raw_total <= 0:
        return None
    return math.log(need / raw_total) / g


def months_to_profit_graded(price_by_grade: dict, probs: dict, cost_by_grade: dict, paid: float, g: float,
                            s: dict, earliest: float, horizon: float) -> float | None:
    """Months until the expected net of grading-then-selling reaches `paid` (never before `earliest`)."""
    def exp_net(t: float) -> float:
        k = math.exp(g * t)
        return sum(p * (net_proceeds(price_by_grade[gr] * k, s, graded=True) - cost_by_grade[gr])
                   for gr, p in probs.items())

    if exp_net(earliest) >= paid:
        return earliest
    if g <= 0 or exp_net(horizon) < paid:
        return None
    lo, hi = earliest, horizon
    for _ in range(100):
        mid = (lo + hi) / 2
        if exp_net(mid) >= paid:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-4:
            break
    return hi


def hold_time(decision: dict, price_by_grade: dict, probs: dict, cost_by_grade: dict | None,
              growth_raw: dict | None, growth_graded: dict | None, s: dict) -> dict:
    """Months to hold before selling at a profit, for selling raw and for grading first."""
    paid = decision.get("paid")
    if paid is None:
        return {"available": False, "reason": "Give the purchase price (--paid) to estimate how long to hold."}
    horizon = float(s["hold"]["max_months"])
    out = {"available": True, "paid": paid, "horizon_months": horizon,
           "note": "Break-even at the estimated price trend, after eBay fees (and PSA cost when grading). "
                   "Ignores storage, the cost of money tied up, and fee changes over time."}
    raw_total = decision["sell_raw_now"]["sale_total"]

    def scenarios(fn, growth):
        if growth is None:
            # No trend: only "profitable without any price change" can be answered.
            t0 = fn(0.0)
            if t0 is not None and t0 <= horizon:
                return {"trend": None, "central": _months_status(t0, horizon)}
            return {"trend": None, "central": {"months": None, "status": "no_trend_estimate"}}
        res = {"trend": growth}
        for key, g in (("central", growth["monthly_log_growth"]), ("optimistic", growth["high"]),
                       ("pessimistic", growth["low"])):
            res[key] = _months_status(fn(g) if np.isfinite(g) else None, horizon)
        return res

    out["sell_raw"] = scenarios(lambda g: months_to_profit_raw(raw_total, paid, g, s), growth_raw)

    gts = decision.get("grade_then_sell")
    if gts is None or cost_by_grade is None:
        out["grade_then_sell"] = None
        return out
    tad = gts.get("turnaround_business_days")
    earliest = 0.0 if tad is None else tad * 7 / 5 / DAYS_PER_MONTH
    out["grading_turnaround_months"] = None if tad is None else round(earliest, 1)
    if tad is None:
        out["grade_note"] = ("PSA turnaround is not set in settings, so grading time is not added; "
                             "the card cannot actually be sold until PSA returns it.")
    out["grade_then_sell"] = scenarios(
        lambda g: months_to_profit_graded(price_by_grade, probs, cost_by_grade, paid, g, s, earliest, horizon),
        growth_graded,
    )
    return out
