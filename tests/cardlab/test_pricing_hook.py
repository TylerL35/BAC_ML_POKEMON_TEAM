"""The pricing hook: a teammate's ``pricing.price`` behind a contract that never fails a job.

Task 1 of the GraderNet service plan.  ``price_block`` imports the module named by
``CARDLAB_PRICING_MODULE`` (default ``pricing``), calls
``price(card_id, p8, p9, p10)`` only when the grade can tell, and turns every
failure into ``None`` or ``{"error": "<ExceptionType>"}``.  The two runner tests
use the synthetic runtime from ``service_fakes``: no real data root, no network,
no ``.env``.
"""
from __future__ import annotations

import sys
import types

import cv2
import numpy as np

import cardlab.service.pricing_hook as pricing_hook
import cardlab.service.runner as runner
from cardlab.service.jobs import JobStore
from cardlab.service.runtime import export_runtime, load_runtime
from cardlab.synth import place, render_miscut
from tests.cardlab.service_fakes import (
    CARD_ID,
    FakeSegmenter,
    synthetic_photo,
    write_fake_data_root,
)

PRICE = {
    "price_psa8": 21.5,
    "price_psa9": 45.0,
    "price_psa10": 132.0,
    "expected_value": 61.25,
    "currency": "USD",
    "as_of": "2026-12-01",
}


def _grade(**overrides) -> dict:
    """The ``grade`` block of a finished result, as the runner hands it over."""
    grade = {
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
    grade.update(overrides)
    return grade


def _module(**members) -> types.ModuleType:
    module = types.ModuleType("pricing")
    for name, value in members.items():
        setattr(module, name, value)
    return module


def _fake_price(seen: dict, answer=None):
    def price(card_id, p8, p9, p10):
        seen.update({"card_id": card_id, "p8": p8, "p9": p9, "p10": p10})
        return dict(PRICE) if answer is None else answer

    return price


# --- the call contract -----------------------------------------------------


def test_price_block_calls_price_with_card_id_and_the_three_probabilities(monkeypatch):
    monkeypatch.delenv("CARDLAB_PRICING_MODULE", raising=False)
    seen: dict = {}
    monkeypatch.setitem(sys.modules, "pricing", _module(price=_fake_price(seen)))

    block = pricing_hook.price_block(CARD_ID, _grade())

    assert block == PRICE
    assert seen == {"card_id": CARD_ID, "p8": 0.2, "p9": 0.5, "p10": 0.3}


def test_the_env_var_names_the_pricing_module(monkeypatch):
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", "cardlab_fake_pricing")
    monkeypatch.setitem(
        sys.modules, "cardlab_fake_pricing", _module(price=_fake_price({}))
    )

    assert pricing_hook.price_block(CARD_ID, _grade()) == PRICE


def test_the_explicit_module_name_wins_over_the_env_var(monkeypatch):
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", "cardlab_other_pricing")
    monkeypatch.setitem(sys.modules, "cardlab_other_pricing", _module(price=_fake_price({})))
    monkeypatch.setitem(sys.modules, "cardlab_winning_pricing", _module(price=lambda *a: {"who": "explicit"}))

    block = pricing_hook.price_block(CARD_ID, _grade(), module_name="cardlab_winning_pricing")

    assert block == {"who": "explicit"}


# --- nothing to price ------------------------------------------------------


def test_an_absent_module_is_none(monkeypatch):
    assert (
        pricing_hook.price_block(
            CARD_ID, _grade(), module_name="cardlab_pricing_module_that_is_not_installed"
        )
        is None
    )


def test_a_cannot_tell_grade_is_never_priced(monkeypatch):
    calls: list = []
    monkeypatch.setitem(
        sys.modules,
        "pricing",
        _module(price=lambda *args: calls.append(args) or dict(PRICE)),
    )

    grade = _grade(can_tell=False, p8=None, p9=None, p10=None, grade=None)
    assert pricing_hook.price_block(CARD_ID, grade) is None
    assert pricing_hook.price_block(None, _grade()) is None
    assert pricing_hook.price_block(CARD_ID, None) is None
    assert calls == []


def test_a_module_that_raises_on_import_is_an_error(tmp_path, monkeypatch):
    """An installed pricing package that blows up on import is a failure, not a ``None``."""
    site = tmp_path / "site"
    package = site / "cardlab_broken_pricing"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('bad pricing config')\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "cardlab_broken_pricing", raising=False)

    block = pricing_hook.price_block(CARD_ID, _grade(), module_name="cardlab_broken_pricing")

    assert block == {"error": "RuntimeError"}


def test_a_module_with_a_missing_dependency_is_an_error(tmp_path, monkeypatch):
    """``ModuleNotFoundError`` inside the package is the package's failure, not "absent"."""
    site = tmp_path / "site"
    package = site / "cardlab_orphan_pricing"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("import cardlab_pricing_dependency_absent_xyz\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "cardlab_orphan_pricing", raising=False)

    block = pricing_hook.price_block(CARD_ID, _grade(), module_name="cardlab_orphan_pricing")

    assert block == {"error": "ModuleNotFoundError"}


# --- failures are recorded, never raised -----------------------------------


def test_a_raising_price_function_reports_the_exception_type_only(monkeypatch):
    def blow_up(*args):
        raise ValueError("pricing backend is down: https://secret.example/?token=x")

    monkeypatch.setitem(sys.modules, "pricing", _module(price=blow_up))

    assert pricing_hook.price_block(CARD_ID, _grade()) == {"error": "ValueError"}


def test_a_module_without_price_is_an_attribute_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pricing", _module())

    assert pricing_hook.price_block(CARD_ID, _grade()) == {"error": "AttributeError"}


def test_a_non_dict_answer_is_an_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pricing", _module(price=lambda *args: [PRICE]))

    assert pricing_hook.price_block(CARD_ID, _grade()) == {"error": "TypeError"}


def test_an_unserialisable_answer_is_an_error(monkeypatch):
    answer = dict(PRICE, price_psa8=object())
    monkeypatch.setitem(sys.modules, "pricing", _module(price=lambda *args: answer))

    assert pricing_hook.price_block(CARD_ID, _grade()) == {"error": "TypeError"}


def test_a_nan_in_the_answer_is_an_error_not_a_written_nan(monkeypatch):
    """``NaN`` is not JSON: it must be an error entry, never a stored document."""
    answer = dict(PRICE, price_psa8=float("nan"))
    monkeypatch.setitem(sys.modules, "pricing", _module(price=lambda *args: answer))

    assert pricing_hook.price_block(CARD_ID, _grade()) == {"error": "ValueError"}


# --- the runner writes the block into the graded result ---------------------


def _runtime(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    runtime_dir = export_runtime(settings, tmp_path / "runtime", include_sam=False)
    return load_runtime(runtime_dir)


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _back_photo() -> np.ndarray:
    """A centred synthetic back photo (saturated-blue 4 mm frame)."""
    return place(render_miscut((0.0, 0.0), back=True)).image


def _graded_job(tmp_path):
    ctx = _runtime(tmp_path)
    store = JobStore(tmp_path / "jobs")
    photos = [
        ("front.jpg", _jpg_bytes(synthetic_photo())),
        ("back.jpg", _jpg_bytes(_back_photo())),
    ]
    job_id = store.create("photos", CARD_ID, None, photos)
    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))
    return store.read(job_id)


def test_the_runner_writes_the_price_into_a_graded_job(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pricing", _module(price=_fake_price({})))

    result = _graded_job(tmp_path)

    assert result["job"]["status"] == "done"
    assert result["grade"]["can_tell"] is True
    assert result["price"] == PRICE


def test_a_broken_pricing_module_still_finishes_the_job(tmp_path, monkeypatch):
    def blow_up(*args):
        raise RuntimeError("pricing backend is down")

    monkeypatch.setitem(sys.modules, "pricing", _module(price=blow_up))

    result = _graded_job(tmp_path)

    assert result["job"]["status"] == "done"
    assert result["job"]["step"] == "graded"
    assert result["price"] == {"error": "RuntimeError"}


def test_a_nan_price_never_reaches_the_stored_result(tmp_path, monkeypatch):
    answer = dict(PRICE, expected_value=float("nan"))
    monkeypatch.setitem(
        sys.modules, "pricing", _module(price=_fake_price({}, answer))
    )

    result = _graded_job(tmp_path)

    assert result["job"]["status"] == "done"
    assert result["price"] == {"error": "ValueError"}
    stored = (tmp_path / "jobs" / result["job"]["id"] / "result.json").read_text(
        encoding="utf-8"
    )
    assert "NaN" not in stored
