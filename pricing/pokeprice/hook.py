"""The service-facing hook: Cardlab grade probabilities in, a contract price answer out.

The grading service (``cardlab.service.pricing_hook``) imports the module named by
``CARDLAB_PRICING_MODULE`` and calls::

    price(card_id: str, p8: float, p9: float, p10: float) -> dict

This module is that module (``CARDLAB_PRICING_MODULE=pokeprice.hook``).  It builds
the Cardlab record the pricing pipeline already understands and hands it to
:func:`pokeprice.value.value_card`, which needs the trained model and the card
catalog.

The answer carries exactly the keys the service contract names:
``price_psa8``, ``price_psa9``, ``price_psa10``, ``expected_value``, ``currency``,
``as_of``, plus ``price_raw`` and ``warnings``.  A number the model does not know is
``None``, never NaN (the service stores the answer as JSON and rejects NaN).  A
missing model or catalog is *not* swallowed: it propagates, and the service records
its exception type, e.g. ``{"error": "FileNotFoundError"}``.
"""
from __future__ import annotations

import math
from typing import Any

from pokeprice import value as value_module

__all__ = ["price"]


def _number(value: Any) -> float | None:
    """A finite float, or None.  NaN and infinity are unknown values, not prices."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _grade_price(result: dict, grade: int) -> float | None:
    """The price at one PSA grade; value_card keys grades as ints or strings."""
    by_grade = (result.get("prices") or {}).get("by_grade") or {}
    entry = by_grade.get(grade)
    if entry is None:
        entry = by_grade.get(str(grade))
    if not isinstance(entry, dict):
        return None
    return _number(entry.get("price"))


def _as_of(result: dict) -> str | None:
    """The price model's training date as YYYY-MM-DD."""
    trained = (result.get("model") or {}).get("trained")
    if trained is None:
        return None
    if hasattr(trained, "strftime"):
        return trained.strftime("%Y-%m-%d")
    return str(trained)[:10]


def price(card_id: str, p8: float, p9: float, p10: float) -> dict:
    """Price one card from its Cardlab grade probabilities.

    Raises whatever :func:`value_card` raises when the model, catalog or settings
    are missing; the service turns that into an ``error`` entry and still finishes
    the grading job.
    """
    record = {
        "schema_version": 1,
        "card_id": card_id,
        "grade_probabilities": {"8": p8, "9": p9, "10": p10},
    }
    result = value_module.value_card(record)
    warnings = result.get("warnings")
    raw = (result.get("prices") or {}).get("raw") or {}
    return {
        "price_psa8": _grade_price(result, 8),
        "price_psa9": _grade_price(result, 9),
        "price_psa10": _grade_price(result, 10),
        "expected_value": _number((result.get("expected_value") or {}).get("if_graded")),
        "currency": "USD",
        "as_of": _as_of(result),
        "price_raw": _number(raw.get("price")),
        "warnings": list(warnings) if isinstance(warnings, list) else [],
    }
