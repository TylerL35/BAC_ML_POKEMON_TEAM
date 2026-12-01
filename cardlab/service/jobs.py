"""The on-disk job store: one folder per job for the local grading service.

A job is a folder, ``<root>/<job_id>/``, holding the photos the caller uploaded
(``input/``), the pictures the service made (``files/``) and the result so far
(``result.json``). Job ids come from ``uuid4().hex``: they are opaque, and the
folder name *is* the id.

``result.json`` is rewritten after every step, so it is replaced atomically
(write ``result.json.tmp`` beside it, then ``os.replace``): a reader sees either
the previous result or the new one, never a half-written file, and a write that
fails leaves the previous result in place.

The store is the queue as well: ``next_queued`` is the oldest ``queued`` job, so
one worker drains jobs in the order they arrived. ``recover_interrupted`` marks
the jobs a killed process left ``running`` as ``failed``, and ``cleanup`` drops
folders past their retention age.

Nothing here imports FastAPI or the runner: the store only knows about folders,
JSON and the job block. The result's other keys (card, photos, grade) are task 4's
business and are carried through untouched.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from cardlab.service.result import SCHEMA_VERSION, empty_result, normalise_result

__all__ = ["INPUT_DIR", "FILES_DIR", "RESULT_NAME", "SCHEMA_VERSION", "JobStore"]

#: where ``create`` writes the uploaded photos.
INPUT_DIR = "input"
#: where the runner writes the pictures it makes (``pictures.write_photo_pictures``).
FILES_DIR = "files"
#: the result file's name inside a job folder; ``.tmp`` is its atomic-write sibling.
RESULT_NAME = "result.json"
#: ``create`` stores the n-th upload as ``p<n>_<basename>``; this reads ``n`` back.
_UPLOAD_INDEX = re.compile(r"p(\d+)_")
#: the stored file name's byte budget (the uploader's name plus the ``p<n>_`` prefix).
_MAX_STORED_NAME_BYTES = 200

JobStatus = Literal["queued", "running", "done", "failed"]
JobStep = Literal["fetched", "registered", "centering", "regions", "graded"]
JobKind = Literal["photos", "ebay"]


def _utc_now() -> datetime:
    """The current time, aware and in UTC: every stored timestamp is this."""
    return datetime.now(timezone.utc)


def _initial_result(job: dict) -> dict:
    """The result written when a job is created: every top-level key, nothing graded.

    Everything that writes a fresh result goes through here, and it delegates to
    :func:`cardlab.service.result.empty_result` so the queued result already
    validates against ``docs/api/result-v1.schema.json``.
    """
    return empty_result(job)


def _new_job(
    job_id: str,
    kind: JobKind,
    card_id: str | None,
    ebay_url: str | None,
    n_photos: int,
) -> dict:
    """A fresh ``job`` block in the ``queued`` state, its timestamps equal."""
    created = _utc_now().isoformat()
    return {
        "id": job_id,
        "status": "queued",
        "step": None,
        "reason": None,
        "created": created,
        "updated": created,
        "timings_s": {},
        "input": {
            "kind": kind,
            "card_id": card_id,
            "ebay_url": ebay_url,
            "n_photos": n_photos,
        },
    }


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """``text`` cut to ``max_bytes`` UTF-8 bytes, never splitting a character."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _stored_name(index: int, name: str) -> str:
    """``p<index>_<name>``, truncated to ``_MAX_STORED_NAME_BYTES`` bytes.

    Only the stem shrinks; the extension is kept.  A 255-byte upload name (the
    macOS filename limit) plus the ``p<index>_`` prefix would otherwise fail
    mid-``create`` and leave a half-built job folder.
    """
    prefix = f"p{index}_"
    suffix = Path(name).suffix
    stem = name[: len(name) - len(suffix)] if suffix else name
    budget = (
        _MAX_STORED_NAME_BYTES
        - len(prefix.encode("utf-8"))
        - len(suffix.encode("utf-8"))
    )
    if budget <= 0:
        return _truncate_utf8(prefix, _MAX_STORED_NAME_BYTES)
    return prefix + _truncate_utf8(stem, budget) + suffix


def _photo_names(photos: list[tuple[str, bytes]]) -> list[str]:
    """Each upload's stored name: ``p<index>_<basename>``, in upload order.

    The caller names its files, and a name like ``../../etc/passwd`` must not
    escape ``input/``, so only the basename is kept; a name that is a dot (``.``
    or ``..``, whose basename *is* the traversal) has no name to keep and becomes
    ``photo`` instead, so it cannot address the job folder or its parent.

    The ``p<index>`` prefix is the upload's position in ``photos``: it keeps
    :meth:`JobStore.input_paths` in upload order (front, back) rather than
    alphabetical order, and it stops two uploads both called ``photo.jpg`` from
    overwriting each other (``p0_photo.jpg``, ``p1_photo.jpg``).
    """
    names: list[str] = []
    for index, (raw, _) in enumerate(photos):
        name = Path(raw).name
        if name in {"", ".", ".."}:
            name = "photo"
        names.append(_stored_name(index, name))
    return names


def _upload_order(path: Path) -> tuple[int, int, str]:
    """Sort key putting ``p<n>_<basename>`` files in upload order.

    Compared numerically so ``p10_…`` comes after ``p2_…``; a file not named by
    :meth:`JobStore.create` sorts after them, by name.
    """
    match = _UPLOAD_INDEX.match(path.name)
    if match is None:
        return (1, 0, path.name)
    return (0, int(match.group(1)), path.name)


class JobStore:
    """One folder per job under ``root``; the queue and the results live there."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ layout
    def _job_dir(self, job_id: str) -> Path:
        """``root/<job_id>``, refusing an id that is not a single path component.

        Ids come from :meth:`create` and are hex, but a job id arrives from an HTTP
        path too (task 5), so ``..``, ``.`` or a separator must never reach the
        filesystem: ``root / ".."`` is ``root.parent``, so an unchecked id would
        let a write escape the store. A rejected id is simply not a job.
        """
        if not job_id or job_id in {".", ".."} or Path(job_id).parts != (job_id,):
            raise KeyError(job_id)
        return self.root / job_id

    def _result_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / RESULT_NAME

    def input_paths(self, job_id: str) -> list[Path]:
        """The photos the caller uploaded, in upload order.

        ``input_paths(job_id)[i]`` is the ``i``-th photo the caller sent, because
        :meth:`create` stores it as ``p<i>_<basename>``: the order here is upload
        order (front, back), not alphabetical order, and task 4 indexes
        ``photos[]`` and its pictures by that same order.
        """
        job_dir = self._job_dir(job_id)
        if not job_dir.is_dir():
            raise KeyError(job_id)
        input_dir = job_dir / INPUT_DIR
        if not input_dir.is_dir():
            return []
        return sorted(
            (path for path in input_dir.iterdir() if path.is_file()),
            key=_upload_order,
        )

    def files_dir(self, job_id: str) -> Path:
        """The folder the runner writes pictures into, created if needed."""
        job_dir = self._job_dir(job_id)
        if not job_dir.is_dir():
            raise KeyError(job_id)
        files_dir = job_dir / FILES_DIR
        files_dir.mkdir(exist_ok=True)
        return files_dir

    # ------------------------------------------------------------------- writing
    def add_input(self, job_id: str, photos: list[tuple[str, bytes]]) -> None:
        """Write downloaded photos into ``input/`` under the same ``p<index>_`` names.

        The eBay runner downloads after ``create`` (which stored zero uploads); this
        keeps that write inside :class:`JobStore`, so downloaded bytes never touch
        ``settings.photos_dir`` or any folder but the job's own ``input/``.
        """
        job_dir = self._job_dir(job_id)
        if not job_dir.is_dir():
            raise KeyError(job_id)
        input_dir = job_dir / INPUT_DIR
        input_dir.mkdir(parents=True, exist_ok=True)
        for name, (_, payload) in zip(_photo_names(photos), photos):
            (input_dir / name).write_bytes(payload)

    def create(
        self,
        kind: JobKind,
        card_id: str | None,
        ebay_url: str | None,
        photos: list[tuple[str, bytes]],
    ) -> str:
        """Store a new job as ``queued``; return its id.

        ``photos`` is ``(file name, bytes)`` per upload, in upload order; the
        ``i``-th is written into ``input/`` as ``p<i>_<basename>``, so
        :meth:`input_paths` can hand them back in that order (see
        :func:`_photo_names`). ``files/`` is created now so the runner never has
        to think about whether it exists.
        """
        job_id = uuid4().hex
        job_dir = self._job_dir(job_id)
        input_dir = job_dir / INPUT_DIR
        (job_dir / FILES_DIR).mkdir(parents=True)
        input_dir.mkdir(parents=True)

        for name, (_, payload) in zip(_photo_names(photos), photos):
            (input_dir / name).write_bytes(payload)

        job = _new_job(job_id, kind, card_id, ebay_url, n_photos=len(photos))
        self.write(job_id, _initial_result(job))
        return job_id

    def write(self, job_id: str, result: dict) -> None:
        """Replace the job's ``result.json`` atomically.

        The new result goes to ``result.json.tmp`` in the same folder and is then
        ``os.replace``d over the old one, which is one atomic rename on a POSIX
        filesystem. If anything fails before the rename, the previous result is
        still there and still readable: a reader never sees a partial file.
        """
        job_dir = self._job_dir(job_id)
        if not job_dir.is_dir():
            raise KeyError(job_id)
        target = job_dir / RESULT_NAME
        temporary = job_dir / f"{RESULT_NAME}.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        try:
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def set_status(
        self,
        job_id: str,
        status: JobStatus,
        step: JobStep | None = None,
        reason: str | None = None,
    ) -> None:
        """Set the job's ``status``, ``step`` and ``reason``; bump ``updated``.

        ``done`` forces ``step`` to ``"graded"`` (the final step).  ``failed`` keeps
        the step that was running unless ``step`` is given explicitly, so the
        frontend can show where a job failed.  ``reason`` defaults to ``None``,
        which clears it.  ``created`` and the rest of the result are carried
        through untouched.
        """
        result = self.read(job_id)
        job = result["job"]
        job["status"] = status
        if status == "done":
            job["step"] = "graded"
        elif step is not None or status != "failed":
            job["step"] = step
        job["reason"] = reason
        job["updated"] = _utc_now().isoformat()
        self.write(job_id, result)

    def mark_dispatched(self, job_id: str) -> int:
        """Record one worker dispatch and return the new attempt count.

        ``job.attempts`` counts how many times the worker has handed this job to a
        child process.  A freshly created job has never been dispatched, so the key
        is absent (equivalently, 0 attempts); the first dispatch writes ``1``.  The
        worker uses the returned count to give a crashed child exactly one retry.
        """
        result = self.read(job_id)
        attempts = int(result["job"].get("attempts", 0)) + 1
        result["job"]["attempts"] = attempts
        self.write(job_id, result)
        return attempts

    # ------------------------------------------------------------------- reading
    def read(self, job_id: str) -> dict:
        """The job's result; ``KeyError`` when there is no such job.

        The document passes through
        :func:`~cardlab.service.result.normalise_result`, so a job graded before
        schema 1.1 is upgraded on the way out and ``GET /v1/jobs/{id}`` always
        serves the documented 1.1 key set.  A job already at 1.1 is untouched.
        """
        try:
            result = json.loads(self._result_path(job_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise KeyError(job_id) from None
        except NotADirectoryError:
            raise KeyError(job_id) from None
        return normalise_result(result)

    def _jobs(self) -> list[tuple[Path, dict | None]]:
        """``(folder, job block)`` per job folder; the block is ``None`` if unreadable.

        A folder without a readable ``result.json`` is a job that never got as far
        as its first write (or one whose file was corrupted). It is not queued and
        not recovered, but :meth:`cleanup` can still remove it by its age.
        """
        if not self.root.is_dir():
            return []
        jobs: list[tuple[Path, dict | None]] = []
        for path in sorted(self.root.iterdir()):
            if not path.is_dir():
                continue
            try:
                result = json.loads((path / RESULT_NAME).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                jobs.append((path, None))
                continue
            job = result.get("job") if isinstance(result, dict) else None
            jobs.append((path, job if isinstance(job, dict) else None))
        return jobs

    def next_queued(self) -> str | None:
        """The oldest ``queued`` job's id, or ``None`` when the queue is empty.

        Ordered by ``job.created``, then by the job folder's mtime, then by id: a
        tight loop (a test, or three POSTs in one second) can give several jobs the
        same timestamp, and the worker must still pick the same one every time.
        """
        queued: list[tuple[tuple[str, float, str], str]] = []
        for path, job in self._jobs():
            if job is None or job.get("status") != "queued":
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            created = str(job.get("created") or "")
            queued.append(((created, mtime, path.name), path.name))
        if not queued:
            return None
        return min(queued)[1]

    # ------------------------------------------------------------------ lifecycle
    def recover_interrupted(self) -> int:
        """Mark every ``running`` job ``failed`` with reason ``interrupted``; count them.

        Called once at start-up: a ``running`` job means the process that owned it
        died mid-step, and its result.json is the last completed step, not the
        answer.
        """
        count = 0
        for path, job in self._jobs():
            if job is None or job.get("status") != "running":
                continue
            self.set_status(path.name, "failed", reason="interrupted")
            count += 1
        return count

    def _job_age_start(self, path: Path, job: dict | None) -> datetime:
        """When the job was created: ``job.created``, else the folder's mtime.

        ``job.created`` is the honest source. A folder with no readable result has
        no ``created``, so its mtime stands in: even a job that never got its first
        write must age out instead of living in ``jobs/`` forever.
        """
        if job is not None:
            created = job.get("created")
            if isinstance(created, str) and created:
                try:
                    return datetime.fromisoformat(created)
                except ValueError:
                    pass
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)

    def cleanup(self, max_age_days: int = 7, now: datetime | None = None) -> int:
        """Delete the job folders older than ``max_age_days``; count them.

        Age is measured from ``job.created`` (see :meth:`_job_age_start`). ``now``
        exists for tests; a naive value is taken as UTC.
        """
        if now is None:
            now = _utc_now()
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        cutoff = timedelta(days=max_age_days)

        removed = 0
        for path, job in self._jobs():
            if now - self._job_age_start(path, job) <= cutoff:
                continue
            shutil.rmtree(path)
            removed += 1
        return removed
