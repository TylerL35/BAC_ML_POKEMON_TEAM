"""CLI. Every job must be runnable without the GUI, so this is the real interface.

    python -m ml_scraper.cli adapters
    python -m ml_scraper.cli status
    python -m ml_scraper.cli catalog --set sv01 --scope hyper
    python -m ml_scraper.cli job fake --config '{"count":3}'
    python -m ml_scraper.cli jobs
    python -m ml_scraper.cli worker --once
    python -m ml_scraper.cli tables
    python -m ml_scraper.cli usage
"""

from __future__ import annotations

import argparse
import json

from . import config
from .adapters import describe, get
from .ops import Budget, Queue
from .store import ALL_ENTITIES, Store
from .worker import make_job, run_job, run_forever


def _store() -> Store:
    config.ensure_dirs()
    return Store()


def cmd_adapters(_: argparse.Namespace) -> None:
    for row in describe():
        keys = ", ".join(row["auth_keys"]) or "none"
        print(f"\n{row['adapter']}  [{', '.join(row['capabilities'])}]")
        print(f"  auth: {keys}   limit: {row['limit']}")
        for f in row["config"]:
            flag = "" if f["required"] else " (optional)"
            print(f"  - {f['name']}: {f['type']} = {f['default']!r}{flag}")


def cmd_status(args: argparse.Namespace) -> None:
    store = _store()
    print(f"data root: {config.DATA_ROOT}\n")
    print("entities:")
    for entity in ALL_ENTITIES:
        n = store.count(entity)
        if n:
            print(f"  {entity:16} {n:>7}")
    cards = list(store.read("cards"))
    if cards:
        in_scope = [c for c in cards if c.get("in_scope")]
        print(f"\ncards: {len(cards)} total, {len(in_scope)} in scope")
        for c in in_scope:
            print(f"  {c['card_id']:12} {c.get('local_id'):>4}  {c.get('rarity_norm'):22} {c.get('name')}")


def cmd_usage(_: argparse.Namespace) -> None:
    store = _store()
    for row in describe():
        cls = get(row["adapter"])
        inst = cls(store)
        # preflight is what syncs the provider's real quota window (free endpoints only)
        ok, msg = inst.preflight()
        flag = "ok     " if ok else "BLOCKED"
        print(f"  {row['adapter']:10} {flag} {msg}")


def cmd_catalog(args: argparse.Namespace) -> None:
    store = _store()
    cfg = {"set_ids": args.set or ["sv01"], "scope": args.scope, "workers": args.workers}
    job = make_job("tcgdex", cfg, preset=f"catalog:{','.join(cfg['set_ids'])}:{args.scope}", store=store)
    print(f"job {job.job_id} — estimated {job.estimated_calls} calls, scope={args.scope}")
    if args.dry_run:
        print("dry run: nothing fetched")
        return
    Queue(store).enqueue(job)
    stats = run_job(store, job)
    print(json.dumps(stats, indent=2, default=str))


def cmd_job(args: argparse.Namespace) -> None:
    store = _store()
    cfg = json.loads(args.config) if args.config else {}
    job = make_job(args.adapter, cfg, store=store)
    print(f"job {job.job_id} — {job.adapter}, estimated {job.estimated_calls} calls")
    cls = get(job.adapter)
    ok, msg = cls(store, job).preflight()
    print(("preflight: " if ok else "preflight BLOCKED: ") + msg)
    if args.dry_run:
        print("dry run: nothing fetched")
        return
    if not ok:
        raise SystemExit(1)
    Queue(store).enqueue(job)
    stats = run_job(store, job)
    print(json.dumps(stats, indent=2, default=str))


def cmd_jobs(_: argparse.Namespace) -> None:
    store = _store()
    jobs = Queue(store).all()
    if not jobs:
        print("no jobs")
        return
    for job in jobs.values():
        state = job.state.upper()
        print(f"{job.job_id}  {state:9} {job.adapter:10} est={job.estimated_calls:<5} {job.error or ''}")


def cmd_worker(args: argparse.Namespace) -> None:
    store = _store()
    if args.once:
        result = Queue(store).claim()
        if not result:
            print("no queued jobs")
            return
        print(json.dumps(run_job(store, result), indent=2, default=str))
    else:
        run_forever(args.poll, store)


def cmd_reset(args: argparse.Namespace) -> None:
    """The store is append-only by design; corrections need an explicit wipe."""
    store = _store()
    for entity in args.entity:
        path = store.path(entity)
        if not path.exists():
            print(f"{entity}: nothing to reset")
            continue
        if not args.yes:
            raise SystemExit(f"refusing to delete {store.count(entity)} {entity} rows — re-run with --yes")
        path.unlink()
        print(f"{entity}: deleted {path}")
    store._keys.clear()


def cmd_backfill_images(_: argparse.Namespace) -> None:
    """Rebuild image rows from listings.image_url — no network, no quota.

    Needed when the images dedupe key changes, or after listings were ingested by a
    source that did not emit image records. Cost is zero because the URL is already
    stored on the listing.
    """
    store = _store()
    rows = [
        {
            "item_id": l["item_id"],
            "position": 0,
            "url": l["image_url"],
            "card_id": l.get("card_id"),
            "image_hash": None,
            "source": l.get("source"),
            "job_id": None,
            "fetched_at": l.get("fetched_at"),
        }
        for l in store.read("listings")
        if l.get("image_url")
    ]
    added, skipped = store.append("images", rows)
    print(f"images: {added} added, {skipped} already present")


def cmd_tables(_: argparse.Namespace) -> None:
    store = _store()
    paths = store.materialize_all()
    if not paths:
        print("nothing to materialize")
    for p in paths:
        print(f"wrote {p}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="ml", description="card data acquisition")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("adapters", help="list adapters and their config").set_defaults(func=cmd_adapters)

    p = sub.add_parser("status", help="entity counts and card scope")
    p.set_defaults(func=cmd_status)

    sub.add_parser("usage", help="budget per adapter").set_defaults(func=cmd_usage)

    p = sub.add_parser("catalog", help="build the card catalog from tcgdex")
    p.add_argument("--set", action="append", default=None, help="set id (repeatable)")
    p.add_argument("--scope", default="hyper", choices=["all", "rare_plus", "sir", "hyper"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_catalog)

    p = sub.add_parser("job", help="enqueue and run one job")
    p.add_argument("adapter")
    p.add_argument("--config", help="JSON config for the adapter")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_job)

    sub.add_parser("jobs", help="list jobs").set_defaults(func=cmd_jobs)

    p = sub.add_parser("worker", help="run the background worker")
    p.add_argument("--once", action="store_true")
    p.add_argument("--poll", type=float, default=5.0)
    p.set_defaults(func=cmd_worker)

    p = sub.add_parser("reset", help="delete an entity's JSONL (append-only store)")
    p.add_argument("entity", nargs="+")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_reset)

    sub.add_parser("backfill-images", help="rebuild images from listings (free)").set_defaults(
        func=cmd_backfill_images
    )

    sub.add_parser("tables", help="materialize CSV from JSONL").set_defaults(func=cmd_tables)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
