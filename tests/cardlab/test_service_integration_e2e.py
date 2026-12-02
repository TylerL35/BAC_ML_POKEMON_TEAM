"""End-to-end contract test: HTTP submit, a real job, the schema-1.1 document.

Task 4 of the team integration plan.  The three parts meet here: the frontend's
contract (``docs/api/result-v1.schema.json``), the grading service (the real app,
``create_app``, driven through ``TestClient``), and the pricing package named by
``CARDLAB_PRICING_MODULE``.  The grader is the synthetic GBM fallback from
``service_fakes``; the pricing side is either a small fake package written under
``tmp_path`` (fixed prices) or the real ``pokeprice.hook`` with no pricing data
installed, which is the failure the frontend shows as "Pricing unavailable".

Everything runs offline under ``tmp_path``: no network, no real data root, no
``.env``, and no real price model.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest
from fastapi.testclient import TestClient

import cardlab.service.runner as runner
from cardlab.service.app import create_app
from cardlab.service.jobs import JobStore
from cardlab.service.runtime import export_runtime, load_runtime
from cardlab.synth import place, render_miscut
from tests.cardlab.service_fakes import (
    CARD_ID,
    FakeSegmenter,
    synthetic_photo,
    write_fake_data_root,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads(
    (ROOT / "docs" / "api" / "result-v1.schema.json").read_text(encoding="utf-8")
)
PRICING_DIR = ROOT / "pricing"

#: the six keys the contract requires of every present price (docs/service/CONTRACT.md).
PRICE_KEYS = {
    "price_psa8",
    "price_psa9",
    "price_psa10",
    "expected_value",
    "currency",
    "as_of",
}

#: what the fake pricing package answers, whatever card and probabilities it is given.
FAKE_PRICE = {
    "price_psa8": 12.5,
    "price_psa9": 40.0,
    "price_psa10": 120.0,
    "expected_value": 55.0,
    "currency": "USD",
    "as_of": "2026-12-01",
}

#: a pricing package written under ``tmp_path``: fixed prices, and a record of calls.
FAKE_MODULE_SOURCE = (
    '"""A stand-in pricing package: fixed prices, no data, no network."""\n'
    "CALLS = []\n\n"
    f"PRICE = {FAKE_PRICE!r}\n\n\n"
    "def price(card_id, p8, p9, p10):\n"
    "    CALLS.append((card_id, p8, p9, p10))\n"
    "    return dict(PRICE)\n"
)

#: the four fields of a 1.1 attention entry.
ATTENTION_KEYS = {"photo_index", "side", "region", "weight"}


@pytest.fixture
def _forget_pokeprice():
    """Drop ``pokeprice`` from ``sys.modules`` afterwards, so nothing leaks between files."""
    before = set(sys.modules)
    yield
    for module_name in set(sys.modules) - before:
        if module_name == "pokeprice" or module_name.startswith("pokeprice."):
            sys.modules.pop(module_name, None)


def _runtime(tmp_path):
    """A loaded synthetic runtime bundle (one card, one trained GBM grader, refs)."""
    settings = write_fake_data_root(tmp_path / "owner")
    runtime_dir = export_runtime(settings, tmp_path / "runtime", include_sam=False)
    return load_runtime(runtime_dir)


def _app(tmp_path):
    """The real app over a synthetic runtime, with no background worker."""
    ctx = _runtime(tmp_path)
    store = JobStore(tmp_path / "jobs")
    return create_app(ctx, store, start_worker=False), store, ctx


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _back_photo() -> np.ndarray:
    """A centred synthetic back photo (saturated-blue 4 mm frame)."""
    return place(render_miscut((0.0, 0.0), back=True)).image


def _submit_photo_job(client: TestClient) -> str:
    """``POST /v1/jobs`` with the fixture photos; the queued job's id."""
    resp = client.post(
        "/v1/jobs",
        data={"card_id": CARD_ID},
        files=[
            ("photos", ("front.jpg", _jpg_bytes(synthetic_photo()), "image/jpeg")),
            ("photos", ("back.jpg", _jpg_bytes(_back_photo()), "image/jpeg")),
        ],
    )
    assert resp.status_code == 202, resp.text
    return resp.json()["job_id"]


def _run_and_poll(
    client: TestClient, store: JobStore, ctx, job_id: str, budget_s: int = 60
) -> dict:
    """Run the job once (as the worker would) and poll ``GET /v1/jobs/{id}`` to done."""
    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    deadline = time.time() + budget_s
    document = client.get(f"/v1/jobs/{job_id}").json()
    while document["job"]["status"] not in ("done", "failed") and time.time() < deadline:
        time.sleep(0.05)
        document = client.get(f"/v1/jobs/{job_id}").json()
    assert document["job"]["status"] == "done", document["job"]
    return document


def _install_fake_pricing(tmp_path, monkeypatch) -> str:
    """Write the fake pricing package under ``tmp_path`` and name it for the service."""
    site = tmp_path / "site"
    site.mkdir()
    name = "cardlab_e2e_fake_pricing"
    (site / f"{name}.py").write_text(FAKE_MODULE_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, name, raising=False)
    importlib.invalidate_caches()
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", name)
    return name


def _assert_schema_1_1_grade_fields(grade: dict) -> None:
    """The grade fields the frontend reads, well-typed."""
    assert grade["grade"] in (8, 9, 10, None)
    if grade["grade"] is not None:
        assert isinstance(grade["grade"], int) and not isinstance(grade["grade"], bool)
    assert grade["model_kind"] in ("gradernet", "gbm")
    attention = grade["attention"]
    assert isinstance(attention, (list, dict)), type(attention)
    if isinstance(attention, list):
        for entry in attention:
            assert set(entry) == ATTENTION_KEYS, entry
            assert isinstance(entry["photo_index"], int)
            assert entry["side"] in ("front", "back", "unknown")
            assert isinstance(entry["region"], str)
            assert isinstance(entry["weight"], float)


def test_a_photo_job_is_done_and_carries_the_pricing_contract(tmp_path, monkeypatch):
    """Submit, grade with the GBM fallback, price via the fake: a valid 1.1 document."""
    name = _install_fake_pricing(tmp_path, monkeypatch)
    app, store, ctx = _app(tmp_path)
    client = TestClient(app)

    job_id = _submit_photo_job(client)
    document = _run_and_poll(client, store, ctx, job_id)

    # the whole document is the contract the frontend builds against
    jsonschema.validate(document, SCHEMA)
    assert document["schema_version"] == "1.1"
    assert document["card"]["id"] == CARD_ID
    assert document["job"]["status"] == "done"

    # price: the fake's answer, copied verbatim, carrying the six keys the frontend reads
    price = document["price"]
    assert isinstance(price, dict)
    assert "error" not in price
    assert set(price) == PRICE_KEYS
    assert price == FAKE_PRICE

    # the pricing package really was called, once, with the card and its probabilities
    calls = sys.modules[name].CALLS
    assert len(calls) == 1, calls
    card_id, p8, p9, p10 = calls[0]
    assert card_id == CARD_ID
    for probability in (p8, p9, p10):
        assert isinstance(probability, float)
        assert 0.0 <= probability <= 1.0

    # the 1.1 grade fields the frontend now reads
    grade = document["grade"]
    assert grade["can_tell"] is True
    assert grade["model_kind"] == "gbm"  # the fallback model, no GraderNet bundle here
    _assert_schema_1_1_grade_fields(grade)


def test_no_pricing_data_leaves_the_job_done_with_the_error(
    tmp_path, monkeypatch, _forget_pokeprice
):
    """``pokeprice.hook`` without its data: still done, ``{"error": "FileNotFoundError"}``."""
    monkeypatch.delenv("POKEPRICE_DATA", raising=False)
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", "pokeprice.hook")
    assert PRICING_DIR.is_dir(), "pricing/ is where pokeprice lives on this branch"
    monkeypatch.syspath_prepend(str(PRICING_DIR))
    for module_name in [
        module
        for module in list(sys.modules)
        if module == "pokeprice" or module.startswith("pokeprice.")
    ]:
        monkeypatch.delitem(sys.modules, module_name)

    pokeprice_config = importlib.import_module("pokeprice.config")
    if pokeprice_config.DATA_DIR.exists():
        pytest.skip(
            f"pricing data is installed at {pokeprice_config.DATA_DIR}: this test needs "
            "the no-data failure mode and must never read the real price model"
        )

    app, store, ctx = _app(tmp_path)
    client = TestClient(app)

    job_id = _submit_photo_job(client)
    document = _run_and_poll(client, store, ctx, job_id)

    jsonschema.validate(document, SCHEMA)
    assert document["job"]["status"] == "done"
    # the exact failure entry the frontend renders as "Pricing unavailable (FileNotFoundError)"
    assert document["price"] == {"error": "FileNotFoundError"}
    _assert_schema_1_1_grade_fields(document["grade"])
