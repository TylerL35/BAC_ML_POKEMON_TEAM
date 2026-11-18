"""The HTTP API and the single background worker for the local grading service.

``create_app`` is the front door teammates use.  It serves the health and card
endpoints, accepts a grading job either as uploaded photos or as an eBay listing
URL, and exposes each job's result document and the pictures the runner wrote.
One daemon thread drains the oldest ``queued`` job at a time and runs it in a
``multiprocessing`` ``spawn`` child so a crashed grader can never take the web
process down with it; a child that exits non-zero is re-queued once and, on a
second crash, failed as ``worker_crashed`` (keeping its step), while a child that
hangs past ``job_timeout_s`` is terminated and the job is marked ``failed`` /
``timeout`` (no retry).

Nothing here reads a dotenv file: the eBay keys come from the process environment
(via ``RuntimeContext``, which builds its ``Settings`` with ``_env_file=None``),
and no key value is ever logged or returned.
"""
from __future__ import annotations

import multiprocessing as mp
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

import cardlab.service.runner as runner
from cardlab.service.jobs import JobStore
from cardlab.service.result import SCHEMA_VERSION
from cardlab.service.runtime import RuntimeContext

#: every 400 error code the API can return; Task 6's documentation test reads this
#: and asserts each appears in ``docs/api/v1.md``, so it must stay in sync with the
#: error paths below.
ERROR_CODES = (
    "no_photos",
    "too_many_photos",
    "photo_too_large",
    "bad_image",
    "unknown_card",
    "missing_card_id",
    "bad_url",
    "ebay_keys_missing",
)

#: the one-page demo frontend served at ``/`` (plain HTML, talks only to the v1 API).
DEMO_PAGE = Path(__file__).parent / "demo" / "index.html"

_MAX_PHOTOS = 12
_MAX_PHOTO_BYTES = 20 * 1024 * 1024
_WORKER_IDLE_S = 0.5
_CLEANUP_INTERVAL_S = 3600

#: a picture file name as ``pictures.write_photo_pictures`` writes it; anything else
#: (including a traversal like ``../result.json`` or a ``.png``) is not served.
_FILE_NAME = re.compile(r"^p\d+_[a-z_]+\.jpg$")
#: an eBay legacy-item URL: ``ebay.com/itm/<digits>``.
_EBAY_URL = re.compile(r"^https?://(?:[^/]+\.)?ebay\.com/itm/(\d+)(?:[?#].*)?$")


def _error(code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": code, "detail": detail})


def _not_found() -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": "not_found"})


def _text(value: object) -> str | None:
    """A JSON-safe string, or ``None`` when the value is missing or NaN."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return str(value)


def _card_reference_path(ctx: RuntimeContext, card_id: str) -> Path | None:
    """The ``.webp`` reference for ``card_id`` inside the bundle, or ``None``."""
    row = ctx.cards.loc[ctx.cards["card_id"].astype(str) == str(card_id)]
    if row.empty:
        return None
    set_id = _text(row.iloc[0].get("set_id"))
    local_id = _text(row.iloc[0].get("local_id"))
    if not set_id or not local_id:
        return None
    return ctx.settings.pristine_dir / set_id / f"{local_id}.webp"


def _job_created(job_id: str) -> dict:
    return {"job_id": job_id, "status_url": f"/v1/jobs/{job_id}"}


def _child_entry(run_job, job_id: str, store: JobStore, ctx: RuntimeContext) -> None:
    """The ``spawn`` child's entry point: build the heavy objects, run one job.

    ``run_job`` is the *function object* the worker looked up through
    ``cardlab.service.runner.run_job`` at dispatch time, passed in so ``spawn``
    pickles it by reference (a monkeypatched module-level stand-in survives that
    way).  The segmenter and the eBay client are built here, inside the child:
    ``EbayClient`` holds an ``httpx.Client`` once used, which does not pickle, and
    the SAM segmenter never needs to cross the process boundary either.
    """
    segmenter = None
    if ctx.settings.segment_fallback:
        from cardlab.segment import Sam2Segmenter

        segmenter = Sam2Segmenter(ctx.settings.sam_checkpoint)

    client = None
    if ctx.ebay_enabled:
        import cardlab.cli as cli

        client, _ = cli._ebay_client(ctx.settings)

    try:
        run_job(job_id, store, ctx, segmenter=segmenter, client=client)
    finally:
        if client is not None:
            client.close()


def _mark_failed(store: JobStore, job_id: str, reason: str) -> None:
    """Mark a job ``failed``; a job that vanished under us is not an error."""
    try:
        store.set_status(job_id, "failed", reason=reason)
    except KeyError:
        pass


def _handle_child_crash(store: JobStore, job_id: str, attempts: int) -> None:
    """After a non-zero child exit: re-queue once, then fail as ``worker_crashed``.

    A child can die before ``run_job`` marks the job ``running`` (building the
    segmenter or the eBay client happens inside ``_child_entry`` first) or
    segfault part-way through a step.  ``attempts`` is the count
    :meth:`JobStore.mark_dispatched` wrote just before this dispatch: the first
    crash sends the job back to ``queued`` for one retry, and the second crash
    fails it with reason ``worker_crashed``, keeping whatever ``step`` it had
    (``set_status`` already keeps the step on a ``failed`` transition).  A job the
    child already finished (``done`` or ``failed``) is left alone.
    """
    try:
        job = store.read(job_id)["job"]
    except KeyError:
        return
    if job.get("status") not in ("queued", "running"):
        return
    try:
        if attempts < 2:
            store.set_status(job_id, "queued")
        else:
            store.set_status(job_id, "failed", reason="worker_crashed")
    except KeyError:
        pass


def _worker_loop(
    store: JobStore,
    ctx: RuntimeContext,
    job_timeout_s: int,
    stop_event: threading.Event,
) -> None:
    """Drain one queued job at a time in a ``spawn`` child; clean up hourly."""
    context = mp.get_context("spawn")
    next_cleanup = time.monotonic() + _CLEANUP_INTERVAL_S
    while not stop_event.is_set():
        if time.monotonic() >= next_cleanup:
            try:
                store.cleanup()
            except Exception:  # noqa: BLE001 - housekeeping must never stop the worker
                pass
            next_cleanup = time.monotonic() + _CLEANUP_INTERVAL_S

        job_id = store.next_queued()
        if job_id is None:
            time.sleep(_WORKER_IDLE_S)
            continue

        # Record the dispatch before the child starts: ``job.attempts`` is how the
        # worker knows whether a crashing child has already used its one retry.
        try:
            attempts = store.mark_dispatched(job_id)
        except KeyError:
            continue  # the job vanished between next_queued and here

        # Look the runner up through the module attribute at dispatch time, never at
        # import time: a test can monkeypatch ``cardlab.service.runner.run_job`` with a
        # module-level stand-in and the ``spawn`` child picks it up by reference.
        run_job = runner.run_job
        process = context.Process(
            target=_child_entry,
            args=(run_job, job_id, store, ctx),
        )
        process.start()
        process.join(job_timeout_s)
        if process.is_alive():
            process.terminate()
            process.join()
            _mark_failed(store, job_id, "timeout")
        elif process.exitcode != 0:
            _handle_child_crash(store, job_id, attempts)
            time.sleep(_WORKER_IDLE_S)


async def _submit_photos(request: Request, ctx: RuntimeContext, store: JobStore):
    """Validate and store a multipart photo submission (all checks before any job folder)."""
    form = await request.form()
    card_id = str(form.get("card_id") or "").strip()
    if not card_id:
        return _error("missing_card_id", "a card_id form field is required")

    photos = form.getlist("photos")
    if not photos:
        return _error("no_photos", "at least one photo is required")
    if len(photos) > _MAX_PHOTOS:
        return _error("too_many_photos", f"at most {_MAX_PHOTOS} photos are allowed")

    uploads: list[tuple[str, bytes]] = []
    for upload in photos:
        data = await upload.read()
        if len(data) > _MAX_PHOTO_BYTES:
            return _error("photo_too_large", "each photo must be at most 20 MB")
        # Decode the bytes (never trust the file name); a corrupt upload is refused
        # before any job folder exists.
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
            return _error("bad_image", "a photo could not be decoded as an image")
        uploads.append((upload.filename or "photo", data))

    if card_id not in set(ctx.cards["card_id"].astype(str)):
        return _error("unknown_card", f"unknown card_id: {card_id}")

    return _job_created(store.create("photos", card_id, None, uploads))


async def _submit_ebay(request: Request, ctx: RuntimeContext, store: JobStore):
    """Validate and store an eBay URL submission."""
    if not ctx.ebay_enabled:
        return _error(
            "ebay_keys_missing",
            "set EBAY_CLIENT_ID and EBAY_CLIENT_SECRET to score eBay listings",
        )

    try:
        body = await request.json()
    except Exception:  # noqa: BLE001 - a non-JSON body is just a bad request
        return _error("bad_url", "a JSON body with an ebay_url is required")

    url = body.get("ebay_url") if isinstance(body, dict) else None
    if not isinstance(url, str) or not _EBAY_URL.fullmatch(url):
        return _error("bad_url", "ebay_url must be an ebay.com/itm/<digits> URL")

    return _job_created(store.create("ebay", None, url, []))


def create_app(
    ctx: RuntimeContext,
    store: JobStore,
    start_worker: bool = True,
    job_timeout_s: int = 600,
) -> FastAPI:
    """Build the FastAPI app; recover/clean at start, then (optionally) start the worker."""
    store.recover_interrupted()
    store.cleanup()

    app = FastAPI(title="cardlab local grading service")

    stop_event = threading.Event()
    if start_worker:
        threading.Thread(
            target=_worker_loop,
            args=(store, ctx, job_timeout_s, stop_event),
            daemon=True,
        ).start()

    @app.get("/", include_in_schema=False)
    def demo_page():
        return FileResponse(DEMO_PAGE, media_type="text/html")

    @app.get("/v1/health")
    def health() -> dict:
        return {
            "service": "cardlab",
            "schema_version": SCHEMA_VERSION,
            "bundle_id": ctx.manifest.get("bundle_id"),
            "model": ctx.bundle.version,
            "ebay_input": ctx.ebay_enabled,
        }

    @app.get("/v1/cards")
    def cards() -> list[dict]:
        entries = []
        for _, row in ctx.cards.iterrows():
            card_id = _text(row.get("card_id"))
            entries.append({
                "card_id": card_id,
                "number": _text(row.get("local_id")),
                "name": _text(row.get("name")),
                "rarity": _text(row.get("rarity_norm")),
                "reference_url": f"/v1/cards/{card_id}/reference",
            })
        return entries

    @app.get("/v1/cards/{card_id}/reference")
    def reference(card_id: str):
        path = _card_reference_path(ctx, card_id)
        if path is None or not path.is_file():
            return _not_found()
        return FileResponse(path, media_type="image/webp")

    @app.post("/v1/jobs", status_code=202)
    async def create_job(request: Request):
        if "multipart/form-data" in request.headers.get("content-type", ""):
            return await _submit_photos(request, ctx, store)
        return await _submit_ebay(request, ctx, store)

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str):
        try:
            return store.read(job_id)
        except KeyError:
            return _not_found()

    @app.get("/v1/jobs/{job_id}/files/{name}")
    def get_job_file(job_id: str, name: str):
        if not _FILE_NAME.fullmatch(name):
            return _not_found()
        try:
            files_dir = store.files_dir(job_id)
        except KeyError:
            return _not_found()
        target = (files_dir / name).resolve()
        if target.parent != files_dir.resolve():
            return _not_found()
        if not target.is_file():
            return _not_found()
        return FileResponse(target, media_type="image/jpeg")

    return app
