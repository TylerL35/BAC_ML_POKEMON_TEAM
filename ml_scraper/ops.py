"""Budget accounting and the job queue.

The ledger is what makes "budget" real: every outbound API call is recorded,
and adapters ask `Budget` before spending. Dry-run estimates and the GUI quota
meters both read the same numbers.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .store import Store


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class Limit:
    """Declared by an adapter; drives budget checks and 429 handling."""

    per_period: int | None = None
    period: str = "month"  # "day" | "month"
    rpm: int | None = None
    # Providers bill on their own cycle (sold-comps runs anchor -> anchor each month).
    # When known, the provider's anchor beats the calendar month, otherwise the local
    # ledger and the real quota disagree about when the counter resets.
    anchor: datetime | None = None

    def period_start(self, at: datetime | None = None) -> datetime:
        at = at or datetime.now(timezone.utc)
        if self.period == "day":
            return at.replace(hour=0, minute=0, second=0, microsecond=0)
        return at.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    def window_start(self, at: datetime | None = None) -> datetime:
        """Start of the window the ledger should count from."""
        at = at or datetime.now(timezone.utc)
        if self.anchor is None:
            return self.period_start(at)
        start = self.anchor
        while True:
            candidate = (start + timedelta(days=32)).replace(day=self.anchor.day)
            if candidate > at:
                return start
            start = candidate

    def next_reset(self, at: datetime | None = None) -> datetime:
        at = at or datetime.now(timezone.utc)
        if self.anchor is not None:
            start = self.window_start(at)
            return (start + timedelta(days=32)).replace(day=self.anchor.day)
        start = self.period_start(at)
        if self.period == "day":
            return start + timedelta(days=1)
        return (start + timedelta(days=32)).replace(day=1)


class Budget:
    def __init__(self, store: Store, adapter: str, limit: Limit):
        self.store = store
        self.adapter = adapter
        self.limit = limit
        self._spent_this_run = 0

    def used(self, since: datetime | None = None) -> int:
        since = since or self.limit.window_start()
        n = 0
        for rec in self.store.read("api_calls", adapter=self.adapter):
            ts = rec.get("ts")
            if not ts:
                continue
            if datetime.fromisoformat(ts) >= since:
                n += 1
        return n

    @property
    def remaining(self) -> int | None:
        if self.limit.per_period is None:
            return None
        return max(0, self.limit.per_period - self.used())

    def can_afford(self, n: int = 1) -> bool:
        remaining = self.remaining
        return remaining is None or remaining >= n

    def charge(self, endpoint: str, job_id: str | None = None, status: int = 200) -> None:
        self.store.append(
            "api_calls",
            [
                {
                    "call_id": new_id("call"),
                    "ts": now(),
                    "adapter": self.adapter,
                    "endpoint": endpoint,
                    "job_id": job_id,
                    "status_code": status,
                }
            ],
        )
        self._spent_this_run += 1

    def __str__(self) -> str:
        if self.limit.per_period is None:
            return f"{self.adapter}: unmetered ({self.used()} calls this {self.limit.period})"
        return (
            f"{self.adapter}: {self.used()}/{self.limit.per_period} this {self.limit.period}"
            f", resets {self.limit.next_reset().date()}"
        )


# ---------------------------------------------------------------- job queue

JOB_STATES = ("queued", "running", "done", "failed", "cancelled")


@dataclass
class Job:
    job_id: str
    adapter: str
    config: dict = field(default_factory=dict)
    preset: str | None = None
    caps: dict = field(default_factory=dict)
    estimated_calls: int = 0
    state: str = "queued"
    created_by: str = "local"
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None

    def to_record(self) -> dict:
        return {
            "job_id": self.job_id,
            "adapter": self.adapter,
            "config": self.config,
            "preset": self.preset,
            "caps": self.caps,
            "estimated_calls": self.estimated_calls,
            "state": self.state,
            "created_by": self.created_by,
            "created_at": self.created_at or now(),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }


class Queue:
    """Append-only job log, folded to current state. One worker, so no locking."""

    def __init__(self, store: Store):
        self.store = store

    def enqueue(self, job: Job) -> Job:
        job.created_at = job.created_at or now()
        self.store.append("jobs", [job.to_record()])
        return job

    def update(self, job: Job, **changes) -> Job:
        for k, v in changes.items():
            setattr(job, k, v)
        self.store.append("jobs", [job.to_record()])
        return job

    def all(self) -> dict[str, Job]:
        state: dict[str, Job] = {}
        for rec in self.store.read("jobs"):
            job = Job(**{k: rec.get(k) for k in Job.__dataclass_fields__})
            state[job.job_id] = job
        return state

    def next_queued(self) -> Job | None:
        for job in self.all().values():
            if job.state == "queued":
                return job
        return None

    def claim(self) -> Job | None:
        job = self.next_queued()
        if job:
            self.update(job, state="running", started_at=now())
        return job

    def finish(self, job: Job, ok: bool, error: str | None = None) -> Job:
        return self.update(
            job,
            state="done" if ok else "failed",
            finished_at=now(),
            error=error,
        )


def log_run(store: Store, job: Job, stats: dict, started: float) -> dict:
    rec = {
        "run_id": new_id("run"),
        "job_id": job.job_id,
        "adapter": job.adapter,
        "started_at": job.started_at,
        "finished_at": now(),
        "duration_s": round(time.monotonic() - started, 2),
        **stats,
    }
    store.append("runs", [rec])
    return rec
