"""The result document, its pictures and the job runner.

Task 4.  ``run_job`` drives one job through ``score_photos`` with an ``on_step``
callback, writing the versioned result and the JPEG pictures after every step; the
whole thing validates against ``docs/api/result-v1.schema.json`` at every step.
Everything here runs under ``tmp_path`` with the synthetic runtime from
``service_fakes``, so no real data root, no ``.env`` and no network are touched.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest

import cardlab.service.jobs as jobs
import cardlab.service.result as result_module
import cardlab.service.runner as runner
from cardlab.regions import REGION_NAMES
from cardlab.score_listing import score_photos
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

#: the synthetic miscut front's true left/right centering fraction (3 mm borders
#: shifted by ``render_miscut((1.0, -0.5))``: left 4.0 mm, right 2.0 mm).
FRONT_LR_TRUTH = 4.0 / 6.0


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


def _validate(result: dict) -> None:
    jsonschema.validate(result, SCHEMA)


def test_queued_result_validates(tmp_path):
    store = _store(tmp_path)
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    result = store.read(job_id)
    _validate(result)

    assert result["schema_version"] == "1.1"
    assert result["card"] is None
    assert result["photos"] == []
    assert result["centering"] is None
    assert result["grade"] is None
    assert result["warnings"] == []
    assert result["job"]["status"] == "queued"
    assert result["job"]["step"] is None


def test_photo_job_runs_to_done_and_validates(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    photos = [
        ("front.jpg", _jpg_bytes(synthetic_photo())),
        ("back.jpg", _jpg_bytes(_back_photo())),
    ]
    job_id = store.create("photos", CARD_ID, None, photos)

    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    result = store.read(job_id)
    _validate(result)

    job = result["job"]
    assert job["status"] == "done"
    assert job["step"] == "graded"
    assert list(job["timings_s"]) == [
        "fetched", "registered", "centering", "regions", "graded",
    ]
    assert all(value >= 0 for value in job["timings_s"].values())

    assert result["card"]["id"] == CARD_ID
    assert result["card"]["in_scope"] is True
    assert result["card"]["resolved_by"] == "card_id"

    assert len(result["photos"]) == 2
    front, back = result["photos"]
    assert front["side"] == "front"
    assert back["side"] == "back"
    assert front["registered"] is True
    assert abs(front["centering"]["lr"] - FRONT_LR_TRUTH) < 0.01
    assert len(front["regions"]) == len(REGION_NAMES)

    grade = result["grade"]
    assert grade["experimental"] is True
    assert grade["can_tell"] in (True, False)
    assert set(grade["model_accuracy"]) == {"balanced", "exact"}

    # listing centering picks one photo per side
    assert result["centering"]["front"] is not None
    assert result["centering"]["back"] is not None
    assert isinstance(result["centering"]["front"]["photo"], str)
    assert isinstance(result["centering"]["back"]["photo"], str)

    # every picture name the result references exists on disk
    files_dir = store.files_dir(job_id)
    for photo in result["photos"]:
        for name in photo["images"].values():
            if name:
                assert (files_dir / name).is_file()
        if photo["centering"]["overlay"]:
            assert (files_dir / photo["centering"]["overlay"]).is_file()
        for region in photo["regions"]:
            if region["image"]:
                assert (files_dir / region["image"]).is_file()


def test_steps_written_in_order(tmp_path, monkeypatch):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    photos = [
        ("front.jpg", _jpg_bytes(synthetic_photo())),
        ("back.jpg", _jpg_bytes(_back_photo())),
    ]
    job_id = store.create("photos", CARD_ID, None, photos)

    recorded: list[str | None] = []
    original = store.write

    def spy(job_id: str, result: dict) -> None:
        _validate(result)
        recorded.append(result["job"]["step"])
        original(job_id, result)

    monkeypatch.setattr(store, "write", spy)
    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    assert recorded == ["fetched", "registered", "centering", "regions", "graded"]


def test_grade_equals_cardlab_score(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    images = [synthetic_photo(), _back_photo()]
    photos = [
        (f"{index}.jpg", _jpg_bytes(img)) for index, img in enumerate(images)
    ]
    job_id = store.create("photos", CARD_ID, None, photos)

    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))
    grade = store.read(job_id)["grade"]

    expected = score_photos(
        images, None, ctx.bundle, ctx.settings, ctx.cards,
        card_id=CARD_ID, segmenter=FakeSegmenter([]),
    )

    assert grade["score"] == expected["score"]
    assert grade["p8"] == expected["p8"]
    assert grade["p9"] == expected["p9"]
    assert grade["p10"] == expected["p10"]
    assert grade["can_tell"] == expected["can_tell"]


def test_unregistered_photo_has_reasons(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    blank = np.zeros((64, 64, 3), np.uint8)
    job_id = store.create("photos", CARD_ID, None, [("blank.jpg", _jpg_bytes(blank))])

    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    result = store.read(job_id)
    _validate(result)

    photo = result["photos"][0]
    assert photo["registered"] is False
    assert photo["reason"] is not None
    assert photo["side"] == "unknown"
    assert photo["centering"]["lr"] is None
    assert photo["centering"]["reason"] is not None
    assert len(photo["regions"]) == len(REGION_NAMES)
    for region in photo["regions"]:
        assert region["gradable"] is False
        assert region["reason"] is not None

    assert result["grade"]["can_tell"] is False
    assert result["grade"]["reason"] is not None


def test_exception_marks_failed_without_message(tmp_path, monkeypatch):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    def boom(*args, **kwargs):
        raise RuntimeError("secret-url-123")

    monkeypatch.setattr(runner, "score_photos", boom)
    runner.run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))

    result = store.read(job_id)
    _validate(result)
    job = result["job"]
    assert job["status"] == "failed"
    assert job["reason"] == "error: RuntimeError"
    assert job["step"] == "fetched"  # the step that was running is kept
    assert "secret-url-123" not in json.dumps(result)


def test_ebay_job_downloads_into_input_and_done(tmp_path):
    ctx = _runtime(tmp_path)
    store = _store(tmp_path)
    job_id = store.create(
        "ebay", None, "https://www.ebay.com/itm/366749903594", []
    )

    class FakeClient:
        def get_item(self, ref):
            return {
                "title": "Synthetic Card 1/198",
                "image": {"imageUrl": "https://example.invalid/front.jpg"},
                "additionalImages": [
                    {"imageUrl": "https://example.invalid/back.jpg"},
                ],
            }

    photo_bytes = {
        "front.jpg": _jpg_bytes(synthetic_photo()),
        "back.jpg": _jpg_bytes(_back_photo()),
    }

    def downloader(url):
        return photo_bytes[url.rsplit("/", 1)[-1]]

    runner.run_job(
        job_id, store, ctx, segmenter=FakeSegmenter([]),
        client=FakeClient(), downloader=downloader,
    )

    result = store.read(job_id)
    _validate(result)
    assert result["job"]["status"] == "done"
    assert result["job"]["input"]["n_photos"] == 2
    assert result["card"]["resolved_by"] == "title"
    assert result["card"]["id"] == CARD_ID
    assert len(result["photos"]) == 2
    # downloaded photos live only in the job's own input/ folder
    inputs = store.input_paths(job_id)
    assert [path.name for path in inputs] == ["p0_front.jpg", "p1_back.jpg"]
    assert all(path.parent == store.root / job_id / "input" for path in inputs)


def test_set_status_failed_keeps_step(tmp_path):
    store = _store(tmp_path)
    job_id = store.create("photos", CARD_ID, None, [])
    created = store.read(job_id)["job"]["created"]

    store.set_status(job_id, "running", step="registered")
    store.set_status(job_id, "failed", reason="timeout")
    job = store.read(job_id)["job"]
    assert (job["status"], job["step"], job["reason"]) == (
        "failed", "registered", "timeout",
    )
    assert job["created"] == created

    store.set_status(job_id, "done")
    job = store.read(job_id)["job"]
    assert (job["status"], job["step"]) == ("done", "graded")


def test_create_truncates_long_upload_names(tmp_path):
    store = _store(tmp_path)
    long_name = "a" * 251 + ".jpg"  # 255 bytes, past the 200-byte stored-name cap

    job_id = store.create("photos", CARD_ID, None, [(long_name, b"x")])

    inputs = store.input_paths(job_id)
    assert len(inputs) == 1
    name = inputs[0].name
    assert len(name.encode("utf-8")) <= 200
    assert name.endswith(".jpg")
    assert name.startswith("p0_")
    assert inputs[0].read_bytes() == b"x"
    assert store.read(job_id)["job"]["input"]["n_photos"] == 1


def test_schema_version_has_one_source(tmp_path):
    assert jobs.SCHEMA_VERSION is result_module.SCHEMA_VERSION
    assert result_module.SCHEMA_VERSION == "1.1"
    source = (ROOT / "cardlab" / "service" / "jobs.py").read_text(encoding="utf-8")
    assert "SCHEMA_VERSION = " not in source
