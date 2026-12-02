"""The pricing hook when ``pricing`` is not a pricing package at all.

This branch vendors David's package under ``pricing/`` (a subtree merge), and
``pricing/`` has no ``__init__.py``: from the repository root, ``import pricing``
therefore resolves to a PEP 420 **namespace package** — a directory, not code — and
``pricing.price`` does not exist.  The hook used to record ``{"error": "AttributeError"}``
for that, which tells the frontend "pricing is broken" when the truth is "no pricing
package is installed here" — the contract's ``null``.

A namespace package (no ``__file__``, a search path, no code of its own) is treated as
*unavailable*. A real module that is installed but has no ``price`` is still a contract
violation and keeps its ``AttributeError`` entry, which
``tests/cardlab/test_pricing_hook.py`` pins; that file is untouched.
"""
from __future__ import annotations

import importlib
import sys

import cv2
import numpy as np
import pytest

import cardlab.service.pricing_hook as pricing_hook
import cardlab.service.runner as runner
from cardlab.service.jobs import JobStore
from cardlab.service.runtime import export_runtime, load_runtime
from tests.cardlab.service_fakes import (
    CARD_ID,
    FakeSegmenter,
    synthetic_photo,
    write_fake_data_root,
)

GRADE = {
    "score": 9.25,
    "interval": [9.0, 10.0],
    "p8": 0.2,
    "p9": 0.5,
    "p10": 0.3,
    "can_tell": True,
    "reason": None,
    "experimental": True,
    "model": "2026-12-01",
    "model_accuracy": {"balanced": 0.34, "exact": 0.41},
    "grade": 9,
    "model_kind": "gradernet",
    "attention": [],
    "attention_image": None,
}


def _namespace_package(site, name: str = "cardlab_ns_pricing") -> str:
    """A directory ``name/`` with code inside but no ``__init__.py``: a namespace package."""
    package = site / name
    package.mkdir(parents=True)
    (package / "inner.py").write_text("VALUE = 1\n")
    return name


# --- the bug itself --------------------------------------------------------


def test_a_namespace_package_reads_as_pricing_unavailable(tmp_path, monkeypatch):
    site = tmp_path / "site"
    name = _namespace_package(site)
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv("CARDLAB_PRICING_MODULE", raising=False)

    assert pricing_hook.price_block(CARD_ID, GRADE, module_name=name) is None


def test_the_repository_pricing_directory_reads_as_unavailable(monkeypatch):
    """The real case: ``<repo>/pricing`` is a directory on the path, not a package."""
    monkeypatch.delenv("CARDLAB_PRICING_MODULE", raising=False)
    module = importlib.import_module("pricing")
    if getattr(module, "__file__", None) is not None:
        pytest.skip("pricing is a real module here (a package was installed)")

    assert pricing_hook.price_block(CARD_ID, GRADE, module_name="pricing") is None


def test_a_real_module_without_price_stays_an_attribute_error(monkeypatch, tmp_path):
    """An installed module that is simply not the pricing package is a violation."""
    site = tmp_path / "site"
    package = site / "cardlab_importable_pricing"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "cardlab_importable_pricing", raising=False)

    block = pricing_hook.price_block(
        CARD_ID, GRADE, module_name="cardlab_importable_pricing"
    )

    assert block == {"error": "AttributeError"}


# --- the job still finishes, with the contract's null ----------------------


def _runtime(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    runtime_dir = export_runtime(settings, tmp_path / "runtime", include_sam=False)
    return load_runtime(runtime_dir)


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_a_job_with_the_repository_pricing_directory_prices_null(tmp_path, monkeypatch):
    """End to end: the runner's block is ``None`` (not an error entry) and the job is done."""
    site = tmp_path / "site"
    name = _namespace_package(site, "cardlab_ns_pricing")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", name)

    ctx = _runtime(tmp_path)
    store = JobStore(tmp_path / "jobs")
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )
    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    result = store.read(job_id)
    assert result["job"]["status"] == "done"
    assert result["grade"]["can_tell"] is True
    assert result["price"] is None
