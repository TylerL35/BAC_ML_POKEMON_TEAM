"""The on-disk job store: one folder per job, an atomic ``result.json``, a queue.

Task 3.  ``JobStore`` is the queue the service's worker drains and the place a job's
result is written after every step.  Every test builds its own store under
``tmp_path``: no ``data/cardlab/``, no HTTP, no runner.  The result's full schema
belongs to task 4, so nothing here asserts more than task 3's job block.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

import cardlab.service.jobs as jobs
from cardlab.service.jobs import JobStore

PHOTOS = [("front.jpg", b"front-bytes"), ("back.jpg", b"back-bytes")]
T0 = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)


def _store(tmp_path) -> JobStore:
    return JobStore(tmp_path / "jobs")


def _create(store: JobStore, **overrides) -> str:
    fields = {
        "kind": "photos",
        "card_id": "sv01-253",
        "ebay_url": None,
        "photos": list(PHOTOS),
    }
    fields.update(overrides)
    return store.create(**fields)


def _set_created(store: JobStore, job_id: str, created: datetime, **job_fields) -> None:
    """Rewrite a job's ``created`` (the honest age source) and any other job fields."""
    result = store.read(job_id)
    result["job"]["created"] = created.isoformat()
    result["job"].update(job_fields)
    store.write(job_id, result)


def test_create_read_roundtrip(tmp_path):
    store = _store(tmp_path)
    job_id = _create(store)

    result = store.read(job_id)

    assert set(result) == {
        "schema_version", "job", "card", "photos", "centering", "grade", "price", "warnings",
    }
    assert result["schema_version"] == "1.1"
    assert result["card"] is None
    assert result["photos"] == []
    assert result["centering"] is None
    assert result["grade"] is None
    assert result["warnings"] == []
    job = result["job"]
    assert set(job) == {
        "id",
        "status",
        "step",
        "reason",
        "created",
        "updated",
        "attempts",
        "timings_s",
        "input",
    }
    assert job["id"] == job_id
    assert job["status"] == "queued"
    assert job["step"] is None
    assert job["reason"] is None
    assert job["timings_s"] == {}
    assert job["input"] == {
        "kind": "photos",
        "card_id": "sv01-253",
        "ebay_url": None,
        "n_photos": 2,
    }
    # ISO-8601, so cleanup can compare ages and the API can show a clock time
    assert datetime.fromisoformat(job["created"]).tzinfo is not None
    assert job["created"] == job["updated"]

    # the photos land in input/ in upload order and files/ is ready for the runner
    inputs = store.input_paths(job_id)
    assert [path.name for path in inputs] == ["p0_front.jpg", "p1_back.jpg"]
    assert [path.read_bytes() for path in inputs] == [b"front-bytes", b"back-bytes"]
    assert (store.root / job_id / "input" / "p0_front.jpg").read_bytes() == b"front-bytes"
    assert store.files_dir(job_id) == store.root / job_id / "files"
    assert store.files_dir(job_id).is_dir()


def test_create_ebay_job_records_url(tmp_path):
    store = _store(tmp_path)
    job_id = _create(
        store,
        kind="ebay",
        card_id=None,
        ebay_url="https://www.ebay.com/itm/366749903594",
        photos=[],
    )

    job = store.read(job_id)["job"]

    assert job["input"] == {
        "kind": "ebay",
        "card_id": None,
        "ebay_url": "https://www.ebay.com/itm/366749903594",
        "n_photos": 0,
    }
    assert store.input_paths(job_id) == []


def test_create_sanitises_photo_names_to_the_basename(tmp_path):
    store = _store(tmp_path)
    job_id = _create(
        store,
        photos=[("../../escape.jpg", b"a"), ("sub/back.png", b"b")],
    )

    assert [path.name for path in store.input_paths(job_id)] == [
        "p0_escape.jpg",
        "p1_back.png",
    ]
    assert not (tmp_path / "escape.jpg").exists()
    assert store.read(job_id)["job"]["input"]["n_photos"] == 2


def test_create_stores_a_photo_named_dot_dot_inside_input(tmp_path):
    store = _store(tmp_path)
    job_id = _create(store, photos=[("..", b"a"), (".", b"b")])

    assert [path.name for path in store.input_paths(job_id)] == ["p0_photo", "p1_photo"]
    assert all(path.is_file() for path in store.input_paths(job_id))
    assert store.input_paths(job_id)[0].parent == store.root / job_id / "input"
    assert store.read(job_id)["job"]["input"]["n_photos"] == 2


def test_create_keeps_two_photos_with_the_same_name_apart(tmp_path):
    store = _store(tmp_path)
    job_id = _create(store, photos=[("photo.jpg", b"a"), ("photo.jpg", b"b")])

    inputs = store.input_paths(job_id)
    assert [path.read_bytes() for path in inputs] == [b"a", b"b"]
    assert store.read(job_id)["job"]["input"]["n_photos"] == 2


def test_input_paths_returns_upload_order_not_alphabetical(tmp_path):
    store = _store(tmp_path)
    # alphabetical order would put a.jpg first, i.e. the second upload
    job_id = _create(store, photos=[("z.jpg", b"first"), ("a.jpg", b"second")])

    assert [path.name for path in store.input_paths(job_id)] == ["p0_z.jpg", "p1_a.jpg"]
    assert [path.read_bytes() for path in store.input_paths(job_id)] == [
        b"first",
        b"second",
    ]


def test_input_paths_orders_more_than_nine_photos_by_upload(tmp_path):
    store = _store(tmp_path)
    photos = [(f"{index}.jpg", str(index).encode()) for index in range(11)]

    job_id = _create(store, photos=photos)
    inputs = store.input_paths(job_id)

    # sorting by name alone would put p10_10.jpg first; the index is read as a number
    assert [path.name for path in inputs][:3] == ["p0_0.jpg", "p1_1.jpg", "p2_2.jpg"]
    assert [path.read_bytes() for path in inputs] == [str(index).encode() for index in range(11)]


def test_next_queued_is_oldest_first(tmp_path):
    store = _store(tmp_path)
    ids = [_create(store) for _ in range(3)]
    for offset, job_id in enumerate(ids):
        _set_created(store, job_id, T0 + timedelta(minutes=offset))

    assert store.next_queued() == ids[0]
    store.set_status(ids[0], "running", step="fetched")
    assert store.next_queued() == ids[1]
    store.set_status(ids[1], "done")
    assert store.next_queued() == ids[2]
    store.set_status(ids[2], "failed", reason="interrupted")
    assert store.next_queued() is None


def test_next_queued_is_deterministic_when_created_ties(tmp_path):
    store = _store(tmp_path)
    ids = [_create(store) for _ in range(3)]
    for job_id in ids:
        _set_created(store, job_id, T0)

    expected = sorted(
        ids,
        key=lambda job_id: ((store.root / job_id).stat().st_mtime, job_id),
    )

    assert store.next_queued() == expected[0]
    assert store.next_queued() == expected[0]


def test_next_queued_on_an_empty_store_is_none(tmp_path):
    store = _store(tmp_path)

    assert store.next_queued() is None
    assert JobStore(tmp_path / "missing").next_queued() is None


def test_recover_interrupted(tmp_path):
    store = _store(tmp_path)
    running = _create(store)
    queued = _create(store)
    done = _create(store)
    store.set_status(running, "running", step="centering")
    store.set_status(done, "done")

    assert store.recover_interrupted() == 1

    job = store.read(running)["job"]
    assert job["status"] == "failed"
    assert job["reason"] == "interrupted"
    assert store.read(queued)["job"]["status"] == "queued"
    assert store.read(done)["job"]["status"] == "done"
    # nothing is left running, so a second recovery changes nothing
    assert store.recover_interrupted() == 0


def test_cleanup_removes_only_old_jobs(tmp_path):
    store = _store(tmp_path)
    old = _create(store)
    recent = _create(store)
    now = datetime.now(timezone.utc)
    _set_created(store, old, now - timedelta(days=8))
    _set_created(store, recent, now - timedelta(days=6))

    assert store.cleanup(max_age_days=7, now=now) == 1

    assert not (store.root / old).exists()
    assert (store.root / recent / "result.json").is_file()


def test_cleanup_removes_an_old_job_without_a_readable_result(tmp_path):
    store = _store(tmp_path)
    job_id = _create(store)
    (store.root / job_id / "result.json").write_text("{not json")
    age = (datetime.now(timezone.utc) - timedelta(days=8)).timestamp()
    os.utime(store.root / job_id, (age, age))

    assert store.cleanup(max_age_days=7) == 1

    assert not (store.root / job_id).exists()


def test_write_is_atomic(tmp_path, monkeypatch):
    store = _store(tmp_path)
    job_id = _create(store)
    before = store.read(job_id)
    changed = json.loads(json.dumps(before))
    changed["job"]["status"] = "running"
    changed["job"]["step"] = "graded"

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(jobs.os, "replace", boom)
    with pytest.raises(OSError):
        store.write(job_id, changed)
    monkeypatch.undo()

    # the previous result survived the failed write
    assert store.read(job_id) == before


def test_set_status_updates_step_reason_and_updated(tmp_path):
    store = _store(tmp_path)
    job_id = _create(store)
    created = store.read(job_id)["job"]["created"]

    store.set_status(job_id, "running", step="registered")
    job = store.read(job_id)["job"]
    assert (job["status"], job["step"], job["reason"]) == ("running", "registered", None)
    assert job["created"] == created
    assert datetime.fromisoformat(job["updated"]) >= datetime.fromisoformat(created)

    store.set_status(job_id, "failed", reason="register failed")
    job = store.read(job_id)["job"]
    assert (job["status"], job["step"], job["reason"]) == (
        "failed", "registered", "register failed",
    )


def test_unknown_job_raises_keyerror(tmp_path):
    store = _store(tmp_path)

    with pytest.raises(KeyError):
        store.read("nope")
    with pytest.raises(KeyError):
        store.read("../x")
    with pytest.raises(KeyError):
        store.read("..")
    with pytest.raises(KeyError):
        store.write("nope", {"schema_version": "1", "job": {}})
    with pytest.raises(KeyError):
        store.input_paths("nope")
    with pytest.raises(KeyError):
        store.files_dir("nope")
    with pytest.raises(KeyError):
        store.set_status("nope", "running")


def test_dot_job_ids_never_escape_the_root(tmp_path):
    store = _store(tmp_path)
    real = _create(store)  # the job root exists, so root / ".." really is tmp_path
    result = {"schema_version": "1", "job": {"id": "..", "status": "queued"}}

    for job_id in ("..", ".", "../x", "a/b", "/abs"):
        with pytest.raises(KeyError):
            store.write(job_id, result)
        with pytest.raises(KeyError):
            store.read(job_id)
        with pytest.raises(KeyError):
            store.files_dir(job_id)
        with pytest.raises(KeyError):
            store.input_paths(job_id)

    # nothing was written beside the job root, and no files/ was made there
    assert not (tmp_path / "result.json").exists()
    assert not (tmp_path / "result.json.tmp").exists()
    assert not (tmp_path / "files").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["jobs"]
    # the job that does exist is untouched
    assert store.read(real)["job"]["id"] == real
