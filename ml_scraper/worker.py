"""The worker: claims queued jobs and runs adapters.

Deliberately a separate process from the GUI so a long run survives closing the
tab (masterplan.md §12, decision D17). One worker, so no locking — see
scraper-gui-and-storage.md on why SQLite's lack of SKIP LOCKED is fine locally.
"""

from __future__ import annotations

import time
import traceback
from typing import Any

from .adapters import get
from .ops import Job, Queue, log_run, new_id, now
from .store import Store


def make_job(
    adapter: str,
    config: dict[str, Any],
    *,
    caps: dict | None = None,
    preset: str | None = None,
    store: Store | None = None,
) -> Job:
    cls = get(adapter)
    # estimate needs the store: "every in-scope card" is only knowable from the catalog
    estimated = cls(store).estimate(config)
    return Job(
        job_id=new_id("job"),
        adapter=adapter,
        config=config,
        caps=caps or {},
        preset=preset,
        estimated_calls=estimated,
        created_at=now(),
    )


def run_job(store: Store, job: Job) -> dict[str, Any]:
    """Execute one job. Stages are idempotent, so re-running is always safe."""
    started = time.monotonic()
    cls = get(job.adapter)
    adapter = cls(store, job)
    queue = Queue(store)

    ok, msg = adapter.preflight()
    if not ok:
        queue.finish(job, ok=False, error=msg)
        return {"ok": False, "error": msg}

    stats = {
        "records": 0,
        "added": 0,
        "skipped": 0,
        "entities": {},
        "calls": 0,
    }
    try:
        pending: dict[str, list[dict]] = {}

        def flush() -> None:
            for entity, rows in list(pending.items()):
                if not rows:
                    continue
                added, skipped = store.append(entity, rows)
                stats["records"] += len(rows)
                stats["added"] += added
                stats["skipped"] += skipped
                bucket = stats["entities"].setdefault(entity, {"added": 0, "skipped": 0})
                bucket["added"] += added
                bucket["skipped"] += skipped
                pending[entity] = []

        for record in adapter.fetch(job.config):
            pending.setdefault(record.entity, [])
            data = dict(record.data)
            if not data.get("fetched_at"):
                data["fetched_at"] = now()
            pending[record.entity].append(data)
            # flush in batches so a crash keeps partial progress (append-only = safe)
            if len(pending[record.entity]) >= 200:
                flush()
        flush()

        stats["calls"] = adapter.budget._spent_this_run
        queue.finish(job, ok=True)
        stats["ok"] = True
    except Exception as exc:  # noqa: BLE001 - jobs must fail loudly, not crash the worker
        stats["ok"] = False
        stats["error"] = f"{type(exc).__name__}: {exc}"
        stats["traceback"] = traceback.format_exc(limit=3)
        queue.finish(job, ok=False, error=stats["error"])

    log_run(store, job, stats, started)
    return stats


def run_once(store: Store | None = None) -> dict[str, Any] | None:
    store = store or Store()
    queue = Queue(store)
    job = queue.claim()
    if not job:
        return None
    return run_job(store, job)


def run_forever(poll_s: float = 5.0, store: Store | None = None) -> None:
    store = store or Store()
    print(f"worker up — polling every {poll_s}s (ctrl-c to stop)")
    try:
        while True:
            result = run_once(store)
            if result is None:
                time.sleep(poll_s)
            else:
                print(f"job finished: {result}")
    except KeyboardInterrupt:
        print("\nworker stopped")
