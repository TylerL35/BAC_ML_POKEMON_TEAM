"""HTTP API and worker (cardlab local grading service).

Task 5.  ``create_app`` is the front door teammates use: the FastAPI routes, the
single background worker that runs one job at a time in a ``spawn`` child process,
and the ``cardlab serve`` command.  Everything here runs under ``tmp_path`` with
the synthetic runtime from ``service_fakes``; no real data root, no ``.env`` and no
network are touched.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest
from fastapi.testclient import TestClient

import cardlab.service.runner as runner
from cardlab.service.app import ERROR_CODES, create_app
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
SCHEMA_PATH = ROOT / "docs" / "api" / "result-v1.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

#: the worker's child looks the monkeypatched runner up through the module attribute
#: at dispatch time; for that to survive ``spawn`` (pickled by reference), the stand-in
#: must live at module level, not inside the test function.
def _sleeping_run_job(job_id, store, ctx, segmenter=None, client=None, downloader=None):
    time.sleep(5)


def _raise_run_job(job_id, store, ctx, segmenter=None, client=None, downloader=None):
    raise RuntimeError("child dies before the job is marked running")


#: a card_id no real job uses; the worker-child stand-in below exits 1 for it, so
#: the retry test can make one specific child "always exit 1".
_CRASH_CARD_ID = "crash-me"
#: the real runner, captured at import time before any monkeypatch, so the crash
#: stand-in can still run the other queued job through to ``done``.
_REAL_RUN_JOB = runner.run_job


def _crash_marker_then_run_real(job_id, store, ctx, segmenter=None, client=None, downloader=None):
    """Child entry: exit 1 for the crash job, else run the real runner to ``done``."""
    if store.read(job_id)["job"]["input"].get("card_id") == _CRASH_CARD_ID:
        os._exit(1)
    _REAL_RUN_JOB(
        job_id, store, ctx,
        segmenter=FakeSegmenter([]), client=client, downloader=downloader,
    )


def _runtime(tmp_path):
    """A loaded synthetic runtime bundle (one card, one trained grader, refs)."""
    settings = write_fake_data_root(tmp_path / "owner")
    runtime_dir = export_runtime(settings, tmp_path / "runtime", include_sam=False)
    return load_runtime(runtime_dir)


def _store(tmp_path) -> JobStore:
    return JobStore(tmp_path / "jobs")


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _back_photo() -> np.ndarray:
    """A centred synthetic back photo (saturated-blue 4 mm frame)."""
    return place(render_miscut((0.0, 0.0), back=True)).image


def test_error_codes_tuple():
    assert ERROR_CODES == (
        "no_photos",
        "too_many_photos",
        "photo_too_large",
        "bad_image",
        "unknown_card",
        "missing_card_id",
        "bad_url",
        "ebay_keys_missing",
    )


def test_health_and_cards(tmp_path, monkeypatch):
    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    ctx = _runtime(tmp_path)
    app = create_app(ctx, _store(tmp_path), start_worker=False)
    client = TestClient(app)

    health = client.get("/v1/health").json()
    assert health == {
        "service": "cardlab",
        "schema_version": "1.1",
        "bundle_id": ctx.manifest["bundle_id"],
        "model": ctx.bundle.version,
        "ebay_input": False,
    }

    cards = client.get("/v1/cards").json()
    card = next(c for c in cards if c["card_id"] == CARD_ID)
    assert card["number"] == "001"
    assert card["name"] == "Synthetic Card"
    assert card["rarity"] == "double_rare"
    assert card["reference_url"] == f"/v1/cards/{CARD_ID}/reference"

    reference = client.get(card["reference_url"])
    assert reference.status_code == 200
    assert reference.headers["content-type"].startswith("image/webp")


def test_submit_photos_then_poll(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    app = create_app(ctx, store, start_worker=False)
    client = TestClient(app)

    resp = client.post(
        "/v1/jobs",
        data={"card_id": CARD_ID},
        files=[
            ("photos", ("front.jpg", _jpg_bytes(synthetic_photo()), "image/jpeg")),
            ("photos", ("back.jpg", _jpg_bytes(_back_photo()), "image/jpeg")),
        ],
    )
    assert resp.status_code == 202
    body = resp.json()
    job_id = body["job_id"]
    assert body["status_url"] == f"/v1/jobs/{job_id}"

    poll = client.get(f"/v1/jobs/{job_id}")
    assert poll.status_code == 200
    queued_result = poll.json()
    assert queued_result["job"]["status"] == "queued"
    jsonschema.validate(queued_result, SCHEMA)

    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    result = client.get(f"/v1/jobs/{job_id}").json()
    jsonschema.validate(result, SCHEMA)
    assert result["job"]["status"] == "done"
    assert result["card"]["id"] == CARD_ID

    picture = result["photos"][0]["images"]["original"]
    assert picture == "p0_original.jpg"
    file_resp = client.get(f"/v1/jobs/{job_id}/files/{picture}")
    assert file_resp.status_code == 200
    assert file_resp.headers["content-type"].startswith("image/jpeg")

    missing = client.get("/v1/jobs/nope")
    assert missing.status_code == 404
    assert missing.json() == {"error": "not_found"}


def test_queue_drains_oldest_first_one_at_a_time(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    app = create_app(ctx, store, start_worker=False)
    client = TestClient(app)

    photo = _jpg_bytes(synthetic_photo())
    job_ids = []
    for _ in range(3):
        resp = client.post(
            "/v1/jobs",
            data={"card_id": CARD_ID},
            files=[
                ("photos", ("front.jpg", photo, "image/jpeg")),
                ("photos", ("back.jpg", _jpg_bytes(_back_photo()), "image/jpeg")),
            ],
        )
        assert resp.status_code == 202
        job_ids.append(resp.json()["job_id"])

    # the queue hands back the oldest job first, before and after each drain
    for expected in job_ids:
        assert store.next_queued() == expected
        queued = client.get(f"/v1/jobs/{expected}").json()
        assert queued["job"]["status"] == "queued"
        jsonschema.validate(queued, SCHEMA)
        runner.run_job(expected, store, ctx, segmenter=FakeSegmenter([]))
        assert client.get(f"/v1/jobs/{expected}").json()["job"]["status"] == "done"

    assert store.next_queued() is None


def test_bad_image_rejected_at_submit(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    app = create_app(ctx, store, start_worker=False)
    client = TestClient(app)

    resp = client.post(
        "/v1/jobs",
        data={"card_id": CARD_ID},
        files=[("photos", ("bad.jpg", b"not an image", "image/jpeg"))],
    )

    assert resp.status_code == 400
    assert resp.json()["error"] == "bad_image"
    # validation happened before any job folder existed
    assert not store.root.exists() or list(store.root.iterdir()) == []


def test_photo_limits(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    app = create_app(ctx, store, start_worker=False)
    client = TestClient(app)
    photo = _jpg_bytes(synthetic_photo())

    resp = client.post(
        "/v1/jobs",
        data={"card_id": CARD_ID},
        files=[("photos", (f"{index}.jpg", photo, "image/jpeg")) for index in range(13)],
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "too_many_photos"

    resp = client.post(
        "/v1/jobs",
        files=[("photos", ("front.jpg", photo, "image/jpeg"))],
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "missing_card_id"

    resp = client.post(
        "/v1/jobs",
        data={"card_id": "sv01-999"},
        files=[("photos", ("front.jpg", photo, "image/jpeg"))],
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "unknown_card"

    # a multipart submit with no photos at all
    boundary = "----cardlab-no-photos"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="card_id"\r\n\r\n'
        f"{CARD_ID}\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    resp = client.post(
        "/v1/jobs",
        content=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "no_photos"

    # a single upload larger than 20 MB
    big = b"x" * ((20 * 1024 * 1024) + 1)
    resp = client.post(
        "/v1/jobs",
        data={"card_id": CARD_ID},
        files=[("photos", ("big.jpg", big, "image/jpeg"))],
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "photo_too_large"


def test_ebay_without_keys(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    ctx = _runtime(tmp_path)
    app = create_app(ctx, _store(tmp_path), start_worker=False)
    client = TestClient(app)

    assert client.get("/v1/health").json()["ebay_input"] is False

    resp = client.post(
        "/v1/jobs",
        json={"ebay_url": "https://www.ebay.com/itm/366749903594"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "ebay_keys_missing"
    # never log or leak a key value (the names are fine, the values are not)
    assert "EBAY_CLIENT_ID" not in caplog.text
    assert "EBAY_CLIENT_SECRET" not in caplog.text


def test_ebay_url_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("EBAY_CLIENT_ID", "dummy-id")
    monkeypatch.setenv("EBAY_CLIENT_SECRET", "dummy-secret")
    ctx = _runtime(tmp_path)
    assert ctx.ebay_enabled is True
    app = create_app(ctx, _store(tmp_path), start_worker=False)
    client = TestClient(app)

    health = client.get("/v1/health").json()
    assert health["ebay_input"] is True
    assert "dummy-id" not in json.dumps(health)
    assert "dummy-secret" not in json.dumps(health)

    resp = client.post("/v1/jobs", json={"ebay_url": "https://example.com/x"})
    assert resp.status_code == 400
    assert resp.json()["error"] == "bad_url"
    assert "dummy-id" not in resp.text
    assert "dummy-secret" not in resp.text


def test_ebay_out_of_scope_listing_done(tmp_path, monkeypatch):
    monkeypatch.setenv("EBAY_CLIENT_ID", "dummy-id")
    monkeypatch.setenv("EBAY_CLIENT_SECRET", "dummy-secret")
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    app = create_app(ctx, store, start_worker=False)
    client = TestClient(app)

    resp = client.post(
        "/v1/jobs",
        json={"ebay_url": "https://www.ebay.com/itm/366749903594"},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    class FakeClient:
        def get_item(self, ref):
            return {
                "title": "Pokemon 151 lot",
                "image": {"imageUrl": "https://example.invalid/front.jpg"},
                "additionalImages": [],
            }

    photo_bytes = {"front.jpg": _jpg_bytes(synthetic_photo())}

    def downloader(url):
        return photo_bytes[url.rsplit("/", 1)[-1]]

    runner.run_job(
        job_id, store, ctx,
        segmenter=FakeSegmenter([]), client=FakeClient(), downloader=downloader,
    )

    result = store.read(job_id)
    jsonschema.validate(result, SCHEMA)
    assert result["job"]["status"] == "done"
    # schema v1: an out-of-scope listing has no card block (card is null)
    assert result["card"] is None
    assert result["grade"]["can_tell"] is False
    assert result["grade"]["reason"]
    assert any("another set" in warning for warning in result["warnings"])


def test_file_route_rejects_traversal(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    app = create_app(ctx, store, start_worker=False)
    client = TestClient(app)
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    assert client.get(f"/v1/jobs/{job_id}/files/../result.json").status_code == 404
    assert client.get(f"/v1/jobs/{job_id}/files/p0_x.png").status_code == 404


def test_worker_timeout_marks_failed(tmp_path, monkeypatch):
    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    ctx = _runtime(tmp_path)
    ctx.settings.segment_fallback = False
    store = _store(tmp_path)
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    monkeypatch.setattr(runner, "run_job", _sleeping_run_job)
    create_app(ctx, store, start_worker=True, job_timeout_s=1)

    deadline = time.time() + 10
    job = None
    while time.time() < deadline:
        job = store.read(job_id)["job"]
        if job["status"] == "failed":
            break
        time.sleep(0.1)

    assert job["status"] == "failed"
    assert job["reason"] == "timeout"


def test_worker_child_startup_failure_marks_failed(tmp_path, monkeypatch):
    # The child is a ``spawn`` process that imports cardlab.service.app + torch + cv2 + transformers
    # before run_job can fail; on a loaded pod that costs ~20 s (measured), and the job needs two
    # child lives (crash, retry, crash) before it is failed as worker_crashed. Budgets therefore
    # scale with the host instead of assuming a fast laptop.
    startup_budget_s = 180
    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    ctx = _runtime(tmp_path)
    ctx.settings.segment_fallback = False
    store = _store(tmp_path)
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    monkeypatch.setattr(runner, "run_job", _raise_run_job)
    create_app(ctx, store, start_worker=True, job_timeout_s=startup_budget_s)

    deadline = time.time() + 2 * startup_budget_s
    job = None
    while time.time() < deadline:
        job = store.read(job_id)["job"]
        if job["status"] == "failed":
            break
        time.sleep(0.1)

    assert job["status"] == "failed"
    assert job["reason"] == "worker_crashed"
    assert job["step"] is None
    assert job["attempts"] == 2
    jsonschema.validate(store.read(job_id), SCHEMA)


def test_worker_crash_retries_once_then_next_job_runs(tmp_path, monkeypatch):
    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    ctx = _runtime(tmp_path)
    ctx.settings.segment_fallback = False
    store = _store(tmp_path)
    crash_id = store.create(
        "photos", _CRASH_CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )
    next_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    monkeypatch.setattr(runner, "run_job", _crash_marker_then_run_real)
    create_app(ctx, store, start_worker=True, job_timeout_s=30)

    deadline = time.time() + 60
    crash_job = next_job = None
    while time.time() < deadline:
        crash_job = store.read(crash_id)["job"]
        next_job = store.read(next_id)["job"]
        if crash_job["status"] == "failed" and next_job["status"] == "done":
            break
        time.sleep(0.1)

    assert crash_job["status"] == "failed"
    assert crash_job["reason"] == "worker_crashed"
    assert crash_job["attempts"] == 2
    assert crash_job["step"] is None
    jsonschema.validate(store.read(crash_id), SCHEMA)

    assert next_job["status"] == "done"
    assert next_job["attempts"] == 1
    jsonschema.validate(store.read(next_id), SCHEMA)


def test_restart_recovers_running(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )
    store.set_status(job_id, "running", step="registered")

    create_app(ctx, store, start_worker=False)

    job = store.read(job_id)["job"]
    assert job["status"] == "failed"
    assert job["reason"] == "interrupted"
    assert job["step"] == "registered"
