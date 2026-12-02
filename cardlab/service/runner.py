"""The job runner: one grading run, written to disk after every step.

``run_job`` is the heart of the service.  It drives ``score_photos`` through an
``on_step`` callback, turning each checkpoint into the versioned result document and
the JPEG pictures, and writes the job's ``result.json`` after each of the five steps
(``fetched``, ``registered``, ``centering``, ``regions``, ``graded``).  The ``card``
hook has no step of its own: its payload is carried into the next write, and the
final ``card`` block is re-derived from ``score_photos``'s return value so a card the
grader dropped on an identity mismatch never appears in the final document.

When the runtime bundle carries a GraderNet bundle (``ctx.gradernet``), the graded step
replaces the old grader's answer with GraderNet's — probabilities, decision, ``can_tell``
and attention, all inside the same schema-1.1 ``grade`` block — and writes one attention
picture. Without one, the old grader's answer is served exactly as before.

Nothing here imports FastAPI, and nothing here calls ``fetch_urls``: eBay photos are
downloaded into the job's own ``input/`` folder through :class:`JobStore`, never into
the owner's ``settings.photos_dir``.  Any exception becomes ``failed`` with a reason
that carries only the exception type — the message is never written, because it could
hold a URL with credentials.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np

from cardlab.collect import image_urls
from cardlab.pipeline import photo_columns
from cardlab.score_listing import score_photos
from cardlab.service.pictures import write_attention_picture, write_photo_pictures
from cardlab.service.pricing_hook import price_block
from cardlab.service.result import (
    card_block,
    grade_block,
    listing_centering_block,
    photo_block,
)

__all__ = ["run_job"]

_DOWNLOAD_TIMEOUT_S = 30

#: the ``score_photos`` keys GraderNet's answer replaces. ``model_kind`` is what tells the
#: result block which model spoke; ``score``/``interval`` are re-derived from GraderNet's
#: probabilities with the v1 rules so one document never mixes two models' numbers.
_GRADERNET_KEYS = (
    "score", "interval", "p8", "p9", "p10", "can_tell", "reason", "grade", "attention",
    "model_kind",
)


def _now() -> str:
    """The current time, aware and in UTC, matching :mod:`cardlab.service.jobs`."""
    return datetime.now(timezone.utc).isoformat()


def _default_downloader(url: str) -> bytes | None:
    """A plain GET for one image URL; ``None`` on a failure or an empty body.

    This is the only network path the runner owns, and it never writes through
    ``fetch_urls`` (which would land under ``settings.photos_dir``).
    """
    response = httpx.get(url, timeout=_DOWNLOAD_TIMEOUT_S, follow_redirects=True)
    if response.status_code >= 400:
        return None
    return response.content or None


def _read_image(path: Path) -> np.ndarray:
    """Decode one input file as a BGR image; an undecodable file is an error."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"undecodable image: {path}")
    return image


def _grade_with_gradernet(score_out: dict, ctx, store, job_id, images, results, tiles) -> dict:
    """``score_out`` with GraderNet's answer in place of the old grader's.

    The predictor gets the listing exactly as ``score_photos`` built it: the photos, their
    registration/centering columns and the graded tile frame. It rebuilds the training-time
    bag from those and returns every 1.1 field; the v1 keys it does not own (``model``,
    ``experimental``) keep the runtime grader bundle's values. ``model_accuracy`` is *not*
    copied across: the bundle's figures describe the old GBM, so a GraderNet grade reports
    ``{"balanced": null, "exact": null}`` (``result.grade_block`` decides that).
    """
    # Imported here so the runner (and the whole service) stays free of torch unless a
    # GraderNet bundle is actually being served.
    from cardlab.gn_infer import listing_photos, listing_pristine

    card_id = score_out.get("card_id")
    features = {
        "tiles": tiles,
        "card_id": card_id,
        "sharp_refs": ctx.bundle.sharpness_refs,
        "settings": ctx.settings,
    }
    prediction = ctx.gradernet.predict(
        listing_photos(images, results, tiles),
        listing_pristine(ctx.settings, ctx.cards, card_id),
        features,
    )
    score_out = {**score_out, **{key: prediction[key] for key in _GRADERNET_KEYS}}
    # The picture is optional by contract: ``None`` (no attention, nothing drawable)
    # leaves ``grade.attention_image`` null and costs the job nothing.
    score_out["attention_image"] = write_attention_picture(
        store.files_dir(job_id), images, results, prediction["attention"]
    )
    return score_out


def _url_name(url: str) -> str:
    """A safe basename for a downloaded image URL (the query string is dropped)."""
    name = Path(urlparse(url).path).name
    if name in {"", ".", ".."}:
        return "photo"
    return name


def run_job(job_id, store, ctx, segmenter=None, client=None, downloader=None) -> None:
    """Run one job to ``done`` (or ``failed``), writing the result after each step.

    ``client`` is an eBay client with ``get_item``; ``downloader(url) -> bytes | None``
    defaults to a plain ``httpx`` GET.  Both exist so an eBay job can run offline
    against fakes in tests.
    """
    result = store.read(job_id)
    job = result["job"]
    kind = job["input"]["kind"]

    card_payload: dict = {}
    resolved_by = "card_id" if job["input"]["card_id"] is not None else None
    tiles = None
    results: list = []
    pictures: list = []
    columns: list = []

    def on_step(name: str, payload: dict) -> None:
        nonlocal card_payload, resolved_by, tiles, results, pictures, columns

        if name == "card":
            # No step of its own: the resolution is carried into the next write.
            card_payload = payload
            if resolved_by is None:
                resolved_by = "title" if payload.get("card_id") is not None else "none"
            return

        if name == "registered":
            start = time.perf_counter()
            results = payload["results"]
            files_dir = store.files_dir(job_id)
            pictures = [
                write_photo_pictures(files_dir, index, images[index], photo, ctx.settings)
                for index, photo in enumerate(results)
            ]
            columns = [photo_columns(photo) for photo in results]

            card_id = card_payload.get("card_id")
            card = card_block(
                card_id,
                ctx.cards,
                card_payload.get("in_scope", False),
                card_payload.get("title_other_set", False),
                card_payload.get("warning"),
                resolved_by,
            )
            warning = card_payload.get("warning")

            job["step"] = "registered"
            job["updated"] = _now()
            result["card"] = card
            result["photos"] = [
                photo_block(index, columns[index], None, None, pictures[index])
                for index in range(len(results))
            ]
            result["warnings"] = [warning] if warning else []
            job["timings_s"]["registered"] = time.perf_counter() - start
            store.write(job_id, result)

            start = time.perf_counter()
            job["step"] = "centering"
            job["updated"] = _now()
            result["photos"] = [
                photo_block(index, columns[index], results[index].ctr, None, pictures[index])
                for index in range(len(results))
            ]
            job["timings_s"]["centering"] = time.perf_counter() - start
            store.write(job_id, result)
            return

        if name == "regions":
            start = time.perf_counter()
            tiles = payload["tiles"]
            job["step"] = "regions"
            job["updated"] = _now()
            result["photos"] = [
                photo_block(index, columns[index], results[index].ctr, tiles, pictures[index])
                for index in range(len(results))
            ]
            result["centering"] = listing_centering_block(tiles)
            job["timings_s"]["regions"] = time.perf_counter() - start
            store.write(job_id, result)
            return

    try:
        start = time.perf_counter()
        job["status"] = "running"
        job["step"] = "fetched"
        job["updated"] = _now()
        result["card"] = None
        result["photos"] = []
        result["centering"] = None
        result["grade"] = None
        result["price"] = None
        result["warnings"] = []

        title = None
        if kind == "ebay":
            item = client.get_item(job["input"]["ebay_url"])
            title = item.get("title")
            download = downloader or _default_downloader
            downloaded: list[tuple[str, bytes]] = []
            for url in image_urls(item):
                payload = download(url)
                if payload is None:
                    continue
                downloaded.append((_url_name(url), payload))
            store.add_input(job_id, downloaded)
            job["input"]["n_photos"] = len(downloaded)

        images = [_read_image(path) for path in store.input_paths(job_id)]

        job["timings_s"]["fetched"] = time.perf_counter() - start
        store.write(job_id, result)

        score_out = score_photos(
            images,
            title,
            ctx.bundle,
            ctx.settings,
            ctx.cards,
            segmenter=segmenter,
            card_id=job["input"]["card_id"],
            on_step=on_step,
        )

        start = time.perf_counter()
        job["step"] = "graded"
        job["status"] = "done"
        job["updated"] = _now()
        warnings = list(score_out.get("warnings") or [])
        result["card"] = card_block(
            score_out.get("card_id"),
            ctx.cards,
            score_out.get("in_scope", False),
            score_out.get("title_other_set", False),
            warnings[0] if warnings else None,
            resolved_by or "none",
        )
        result["photos"] = [
            photo_block(index, columns[index], results[index].ctr, tiles, pictures[index])
            for index in range(len(results))
        ]
        result["centering"] = listing_centering_block(tiles)
        if ctx.gradernet is not None:
            score_out = _grade_with_gradernet(
                score_out, ctx, store, job_id, images, results, tiles
            )
        result["grade"] = grade_block(score_out, ctx.bundle)
        # The pricing hook runs after the grade: it prices a grade that can tell,
        # and never raises, so a broken pricing package cannot fail this job.
        result["price"] = price_block(score_out.get("card_id"), result["grade"])
        result["warnings"] = warnings
        job["timings_s"]["graded"] = time.perf_counter() - start
        store.write(job_id, result)
    except Exception as exc:  # noqa: BLE001 - the job must end failed, never raise
        # The message is never written anywhere: it can carry a URL with credentials.
        failed = store.read(job_id)
        failed["job"]["status"] = "failed"
        failed["job"]["reason"] = f"error: {type(exc).__name__}"
        failed["job"]["updated"] = _now()
        store.write(job_id, failed)
