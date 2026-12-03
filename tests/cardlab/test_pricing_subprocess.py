"""Pricing is called in a fresh interpreter, so LightGBM never meets torch's OpenMP.

The pricing package's model is LightGBM, which links its own OpenMP runtime; the grader's
torch links another. On macOS a process that imports LightGBM *after* torch segfaults inside
``libomp`` (three runtimes mapped: torch's, scikit-learn's and Homebrew's; the crash report
faults in ``__kmp_suspend_initialize_thread`` on an OpenMP worker thread). Import order is
what decides it, so ``price_block`` calls a module that is not already loaded in a fresh
interpreter, and keeps calling an already-loaded one in-process.

These tests use small fake modules under ``tmp_path`` on the *parent's* ``sys.path``: the
child inherits that path, so the fake is importable in both places, and each fake reports
the pid it ran in. No LightGBM, no real price model, no network.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

import cardlab.service.pricing_hook as pricing_hook

CARD_ID = "sv01-086"
GRADE = {
    "score": 9.3,
    "interval": [9.0, 10.0],
    "p8": 0.2,
    "p9": 0.45,
    "p10": 0.35,
    "can_tell": True,
    "reason": None,
    "experimental": True,
    "model": "2026-12-01",
    "model_accuracy": {"balanced": None, "exact": None},
    "grade": 9,
    "model_kind": "gradernet",
    "attention": [],
    "attention_image": None,
}


def _write_module(site, name: str, source: str) -> str:
    """Write ``<site>/<name>.py`` and return the module name."""
    site.mkdir(parents=True, exist_ok=True)
    (site / f"{name}.py").write_text(source, encoding="utf-8")
    return name


def _fresh(monkeypatch, site, name: str) -> str:
    """Make ``name`` importable, *not* imported, and ask for the fresh interpreter."""
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", name)
    monkeypatch.setenv(pricing_hook.SUBPROCESS_ENV, "1")
    return name


def test_the_switch_calls_the_module_in_a_fresh_process(tmp_path, monkeypatch):
    name = _fresh(
        monkeypatch,
        tmp_path / "site",
        "cardlab_subproc_pricing",
        )
    _write_module(
        tmp_path / "site",
        name,
        "import os\n"
        "def price(card_id, p8, p9, p10):\n"
        "    return {'pid': os.getpid(), 'card_id': card_id, 'p8': p8, 'p9': p9, 'p10': p10}\n",
    )

    block = pricing_hook.price_block(CARD_ID, GRADE)

    assert block["card_id"] == CARD_ID
    assert (block["p8"], block["p9"], block["p10"]) == (0.2, 0.45, 0.35)
    assert block["pid"] != os.getpid(), "the pricing module must not run in the grader's process"


def test_a_raising_module_reports_the_exception_type(tmp_path, monkeypatch):
    name = _fresh(monkeypatch, tmp_path / "site", "cardlab_subproc_raising")
    _write_module(
        tmp_path / "site",
        name,
        "def price(card_id, p8, p9, p10):\n"
        "    raise ValueError('pricing backend is down: https://secret.example/?token=x')\n",
    )

    block = pricing_hook.price_block(CARD_ID, GRADE)

    assert block == {"error": "ValueError"}
    assert "secret" not in str(block)


def test_an_absent_module_is_none(tmp_path, monkeypatch):
    monkeypatch.delenv("CARDLAB_PRICING_MODULE", raising=False)
    monkeypatch.setenv(pricing_hook.SUBPROCESS_ENV, "1")

    assert pricing_hook.price_block(
        CARD_ID, GRADE, module_name="cardlab_subproc_not_installed"
    ) is None


def test_a_namespace_package_is_unavailable(tmp_path, monkeypatch):
    site = tmp_path / "site"
    package = site / "cardlab_subproc_ns"
    package.mkdir(parents=True)
    (package / "inner.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "cardlab_subproc_ns", raising=False)
    monkeypatch.setenv(pricing_hook.SUBPROCESS_ENV, "1")

    assert pricing_hook.price_block(CARD_ID, GRADE, module_name="cardlab_subproc_ns") is None


def test_a_module_without_price_is_an_attribute_error(tmp_path, monkeypatch):
    name = _fresh(monkeypatch, tmp_path / "site", "cardlab_subproc_no_price")
    _write_module(tmp_path / "site", name, "VALUE = 1\n")

    assert pricing_hook.price_block(CARD_ID, GRADE) == {"error": "AttributeError"}


def test_a_non_dict_answer_is_a_type_error(tmp_path, monkeypatch):
    name = _fresh(monkeypatch, tmp_path / "site", "cardlab_subproc_list")
    _write_module(
        tmp_path / "site", name, "def price(card_id, p8, p9, p10):\n    return [1, 2, 3]\n"
    )

    assert pricing_hook.price_block(CARD_ID, GRADE) == {"error": "TypeError"}


def test_a_nan_answer_is_an_error_not_a_stored_nan(tmp_path, monkeypatch):
    name = _fresh(monkeypatch, tmp_path / "site", "cardlab_subproc_nan")
    _write_module(
        tmp_path / "site",
        name,
        "def price(card_id, p8, p9, p10):\n    return {'expected_value': float('nan')}\n",
    )

    assert pricing_hook.price_block(CARD_ID, GRADE) == {"error": "ValueError"}


def test_a_crashing_pricing_process_is_an_error_not_a_failed_job(tmp_path, monkeypatch):
    """A pricing model that kills its interpreter (a native crash) is an error entry."""
    name = _fresh(monkeypatch, tmp_path / "site", "cardlab_subproc_crash")
    _write_module(
        tmp_path / "site",
        name,
        "import os\n"
        "def price(card_id, p8, p9, p10):\n"
        "    os._exit(9)\n",
    )

    assert pricing_hook.price_block(CARD_ID, GRADE) == {"error": "PricingProcessCrashed"}


def test_a_slow_pricing_process_times_out(tmp_path, monkeypatch):
    name = _fresh(monkeypatch, tmp_path / "site", "cardlab_subproc_slow")
    _write_module(
        tmp_path / "site",
        name,
        "import time\n"
        "def price(card_id, p8, p9, p10):\n"
        "    time.sleep(30)\n"
        "    return {}\n",
    )
    monkeypatch.setattr(pricing_hook, "SUBPROCESS_TIMEOUT_S", 0.5)

    assert pricing_hook.price_block(CARD_ID, GRADE) == {"error": "TimeoutError"}


def test_without_the_switch_pricing_runs_in_this_process(tmp_path, monkeypatch):
    """The default (and every existing caller): import and call here, same process."""
    name = "cardlab_inprocess_pricing"
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv(pricing_hook.SUBPROCESS_ENV, raising=False)
    _write_module(
        tmp_path / "site",
        name,
        "import os\n"
        "def price(card_id, p8, p9, p10):\n"
        "    return {'pid': os.getpid()}\n",
    )

    block = pricing_hook.price_block(CARD_ID, GRADE, module_name=name)

    assert block == {"pid": os.getpid()}


def test_an_injected_module_stays_in_process(monkeypatch):
    """A module the caller put in ``sys.modules`` is used as-is, here, even with the switch."""
    seen: dict = {}
    module = types.ModuleType("cardlab_injected_pricing")
    module.price = lambda card_id, p8, p9, p10: seen.update(
        {"pid": os.getpid(), "card_id": card_id}
    ) or {"price_psa10": 1.0}
    monkeypatch.setitem(sys.modules, "cardlab_injected_pricing", module)
    monkeypatch.delenv(pricing_hook.SUBPROCESS_ENV, raising=False)

    block = pricing_hook.price_block(CARD_ID, GRADE, module_name="cardlab_injected_pricing")

    assert block == {"price_psa10": 1.0}
    assert seen["pid"] == os.getpid()
