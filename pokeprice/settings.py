"""User-editable settings: eBay fees, PSA fee table, decision and hold-time options.

Defaults live in pokeprice/default_settings.json.  A settings.json in the project folder
overrides any of them; only the keys you write are changed (the PSA "tiers" list, if given,
replaces the whole default list).
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from . import config

DEFAULTS_PATH = Path(__file__).with_name("default_settings.json")
USER_SETTINGS_PATH = config.ROOT / "settings.json"


class SettingsError(ValueError):
    pass


def _merge(base: dict, override: dict, where: str) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k.startswith("_"):
            continue
        if k not in base:
            raise SettingsError(f"settings.json: unknown setting {where}{k!r}")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise SettingsError(f"settings.json: {where}{k} must be an object")
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = v
    return out


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate(s: dict) -> dict:
    e = s["ebay"]
    for k in ("final_value_fee_rate", "final_value_fee_rate_above_threshold", "buyer_sales_tax_rate"):
        if not (_is_num(e[k]) and 0 <= e[k] < 1):
            raise SettingsError(f"settings: ebay.{k} must be a fraction between 0 and 1 (e.g. 0.1325)")
    for k in ("final_value_fee_threshold", "per_order_fee", "per_order_fee_small_order", "small_order_max_total",
              "seller_shipping_cost_raw", "seller_shipping_cost_graded"):
        if not (_is_num(e[k]) and e[k] >= 0):
            raise SettingsError(f"settings: ebay.{k} must be a number >= 0")
    p = s["psa"]
    tiers = p["tiers"]
    if not isinstance(tiers, list) or not tiers:
        raise SettingsError("settings: psa.tiers must be a non-empty list")
    for i, t in enumerate(tiers):
        need = {"name", "fee", "max_declared_value", "enabled"}
        if not isinstance(t, dict) or need - set(t):
            raise SettingsError(f"settings: psa.tiers[{i}] needs {sorted(need)}")
        if not (_is_num(t["fee"]) and t["fee"] >= 0 and _is_num(t["max_declared_value"]) and t["max_declared_value"] > 0):
            raise SettingsError(f"settings: psa.tiers[{i}] fee must be a number >= 0 and max_declared_value > 0")
        if not isinstance(t["enabled"], bool):
            raise SettingsError(f"settings: psa.tiers[{i}].enabled must be true or false")
        tad = t.get("turnaround_business_days")
        if tad is not None and not (_is_num(tad) and tad >= 0):
            raise SettingsError(f"settings: psa.tiers[{i}].turnaround_business_days must be null or >= 0")
        t.setdefault("turnaround_business_days", None)
    if not any(t["enabled"] for t in tiers):
        raise SettingsError("settings: at least one PSA tier must be enabled")
    if not (_is_num(p["insurance_rate"]) and 0 <= p["insurance_rate"] < 1):
        raise SettingsError("settings: psa.insurance_rate must be a fraction between 0 and 1")
    for k in ("insurance_applies_above_declared_value", "shipping_and_handling_per_card"):
        if not (_is_num(p[k]) and p[k] >= 0):
            raise SettingsError(f"settings: psa.{k} must be a number >= 0")
    if not _is_num(s["decision"]["min_expected_gain"]):
        raise SettingsError("settings: decision.min_expected_gain must be a number")
    h = s["hold"]
    if not all(_is_num(v) for v in h.values()):
        raise SettingsError("settings: every hold.* setting must be a number")
    if h["max_months"] <= 0 or h["min_snapshots"] < 2 or h["bootstrap_samples"] < 20 or h["min_span_days"] < 0 \
            or h["min_listings_per_snapshot"] < 1 or h["age_curve_min_sets"] < 3 or h["age_curve_min_cards"] < 1:
        raise SettingsError("settings: need hold.max_months > 0, min_snapshots >= 2, bootstrap_samples >= 20, "
                            "min_span_days >= 0, min_listings_per_snapshot >= 1, age_curve_min_sets >= 3, "
                            "age_curve_min_cards >= 1")
    for k in ("min_snapshots", "bootstrap_samples", "min_listings_per_snapshot", "age_curve_min_sets",
              "age_curve_min_cards"):
        h[k] = int(h[k])
    return s


def load_settings(path: Path | None = None) -> dict:
    base = json.loads(DEFAULTS_PATH.read_text())
    base.pop("_readme", None)
    user = path if path is not None else USER_SETTINGS_PATH
    if user.exists():
        try:
            override = json.loads(user.read_text())
        except json.JSONDecodeError as e:
            raise SettingsError(f"{user.name}: not valid JSON ({e.msg} at line {e.lineno})") from e
        base = _merge(base, override, "")
    return _validate(base)
