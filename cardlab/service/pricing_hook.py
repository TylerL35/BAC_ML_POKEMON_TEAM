"""The pricing hook: a teammate's ``pricing.price`` behind a contract that never fails a job.

The service is the hub (spec §3.4): the frontend calls the ``/v1`` API, the
service calls the pricing package in-process.  The package is named by the
``CARDLAB_PRICING_MODULE`` environment variable (``pricing`` by default), and it
exports one function::

    price(card_id: str, p8: float, p9: float, p10: float) -> dict

``price_block`` is the only door to it.  It returns ``None`` when there is
nothing to price (no card, no grade, a grade that cannot tell, an unknown
module), the pricing function's own dict when it answers, and
``{"error": "<ExceptionType>"}`` when anything goes wrong — the exception's type
only, never its message, which could hold a URL with credentials.  It never
raises, so a pricing bug can never turn a finished grading job into a failed one.
"""
from __future__ import annotations

import importlib
import json
import os

__all__ = ["DEFAULT_MODULE", "MODULE_ENV", "price_block"]

#: the environment variable that names the pricing package.
MODULE_ENV = "CARDLAB_PRICING_MODULE"

#: the pricing package's default import name.
DEFAULT_MODULE = "pricing"


def _module_name(module_name: str | None) -> str:
    """The module to import: the argument, else the env var, else the default."""
    if module_name:
        return str(module_name)
    return os.environ.get(MODULE_ENV) or DEFAULT_MODULE


def _error(exc: BaseException) -> dict:
    """The recorded failure: the exception's type, never its message."""
    return {"error": type(exc).__name__}


def _is_the_module_itself(exc: ModuleNotFoundError, name: str) -> bool:
    """Was it the configured module (or a parent package) that could not be found?

    ``import_module("pricing")`` sets ``exc.name`` to ``"pricing"``; when
    ``pricing`` exists but its own dependency is missing, ``exc.name`` is that
    dependency instead.  Only the former means "no pricing package is installed".
    """
    missing = exc.name
    if not missing:
        return False
    return name == missing or name.startswith(f"{missing}.")


def price_block(
    card_id: str | None,
    grade: dict | None,
    module_name: str | None = None,
) -> dict | None:
    """Price one graded card, or report why it could not be priced.

    ``None`` when there is nothing to price: no pricing module is installed, no
    card id resolved, the grade is missing, cannot tell, or carries no
    probabilities.  Otherwise the pricing function's dict, or
    ``{"error": "<ExceptionType>"}`` when importing, calling or serialising it
    fails.  A module that *is* installed but raises on import (a missing
    dependency of its own, a bad config) is a failure, not a ``None``.
    """
    if card_id is None or not isinstance(grade, dict):
        return None
    if not grade.get("can_tell"):
        return None
    p8 = grade.get("p8")
    p9 = grade.get("p9")
    p10 = grade.get("p10")
    if p8 is None or p9 is None or p10 is None:
        return None

    name = _module_name(module_name)
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        # Only the configured package itself missing means "not installed".
        if _is_the_module_itself(exc, name):
            return None
        return _error(exc)
    except Exception as exc:  # noqa: BLE001 - a broken import must not fail the job
        return _error(exc)

    try:
        answer = module.price(str(card_id), float(p8), float(p9), float(p10))
    except Exception as exc:  # noqa: BLE001 - a broken pricer must not fail the job
        return _error(exc)

    if not isinstance(answer, dict):
        return {"error": "TypeError"}
    try:
        # ``allow_nan=False``: NaN/Infinity are not JSON.  A job store would write
        # them as ``NaN``, which a browser's ``JSON.parse`` rejects, so such an
        # answer is an error entry (``ValueError``) instead of a stored document.
        json.dumps(answer, allow_nan=False)
    except (TypeError, ValueError) as exc:
        # A block the job store cannot write would fail the whole job; the
        # contract says a bad answer is an error entry instead.
        return _error(exc)
    return answer
