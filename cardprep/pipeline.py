"""Stage 1: fetch → download → crop → center → blur → manifest."""

import html
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import pandas as pd

from cardprep.blur import score_blur
from cardprep.center import center_on_canvas
from cardprep.config import Settings
from cardprep.crop import crop_content
from cardprep.download import download_images
from cardprep.soldcomps import Listing, SoldCompsClient

log = logging.getLogger(__name__)


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fetch_listings(
    settings: Settings,
    keyword: str,
    sold_after: str | None,
    sold_before: str | None,
    max_pages: int,
    run_id: str,
) -> list[Listing]:
    client = SoldCompsClient(
        settings.soldcomps_api_key,
        settings.soldcomps_base_url,
        cache_dir=settings.cache_dir,
        requests_per_minute=settings.requests_per_minute,
        max_retries=settings.max_retries,
    )
    try:
        by_id = {
            l.itemId: l
            for l in client.search(keyword, sold_after, sold_before, settings.category_id, max_pages)
        }
    finally:
        client.close()

    listings = list(by_id.values())
    settings.listings_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([l.model_dump() for l in listings])
    df["keyword"] = keyword
    df.to_parquet(settings.listings_dir / f"{run_id}.parquet", index=False)
    log.info("fetched %d listings", len(listings))
    return listings


def process_image(settings: Settings, raw_path: Path, out_path: Path) -> dict:
    img = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
    if img is None:
        return {"process_error": "unreadable image"}

    crop = crop_content(
        img,
        border_frac=settings.border_frac,
        color_tol=settings.color_tol,
        min_component_frac=settings.min_component_frac,
        margin_frac=settings.crop_margin_frac,
        full_frame_area=settings.full_frame_area,
        fallback_min_area=settings.fallback_min_area,
    )
    fill = crop.background_bgr if settings.pad_with_background else (128, 128, 128)
    centered = center_on_canvas(crop.image, settings.canvas_size, fill)
    blur = score_blur(crop.image, settings.blur_long_side, settings.blur_lap_var_threshold)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), centered.image)
    return {
        "processed_path": str(out_path),
        "src_w": img.shape[1],
        "src_h": img.shape[0],
        "crop_box": list(crop.box),
        "crop_area_ratio": crop.area_ratio,
        "crop_status": crop.status,
        "scale": centered.scale,
        "lap_var": blur.lap_var,
        "tenengrad": blur.tenengrad,
        "is_blurry": blur.is_blurry,
    }


def process_listings(settings: Settings, listings: list[Listing], run_id: str) -> pd.DataFrame:
    downloads = download_images(listings, settings.raw_dir, settings.download_concurrency)
    by_id = {l.itemId: l for l in listings}

    rows = []
    for d in downloads:
        l = by_id[d.item_id]
        row = {
            "itemId": l.itemId,
            "title": l.title,
            "soldPrice": l.soldPrice,
            "soldCurrency": l.soldCurrency,
            "totalPrice": l.totalPrice,
            "endedAt": l.endedAt,
            "url": l.url,
            "image_url": d.image_url,
            "raw_path": str(d.raw_path) if d.raw_path else None,
            "sha256": d.sha256,
            "duplicate_of": d.duplicate_of,
            "download_error": d.error,
        }
        if d.raw_path:
            row |= process_image(settings, d.raw_path, settings.processed_dir / f"{l.itemId}.png")
        rows.append(row)

    df = pd.DataFrame(rows)
    settings.manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest = settings.manifests_dir / f"{run_id}.parquet"
    df.to_parquet(manifest, index=False)
    write_review_page(df, settings.manifests_dir / f"{run_id}.html")
    log.info("wrote manifest %s (%d rows)", manifest, len(df))
    return df


def write_review_page(df: pd.DataFrame, out: Path) -> None:
    """Before/after grid for eyeballing crop and blur results."""
    cards = []
    for r in df.to_dict("records"):
        if not r.get("processed_path"):
            continue
        raw = os.path.relpath(r["raw_path"], out.parent)
        proc = os.path.relpath(r["processed_path"], out.parent)
        flag = "blurry" if r["is_blurry"] else "sharp"
        cards.append(
            f'<div class="c {flag}"><div class="imgs"><img src="{html.escape(raw)}"><img src="{html.escape(proc)}"></div>'
            f'<p>{html.escape(str(r["title"]))}</p>'
            f'<p>lap_var {r["lap_var"]:.0f} · tenengrad {r["tenengrad"]:.0f} · <b>{flag}</b> · '
            f'crop {r["crop_status"]} ({r["crop_area_ratio"]:.0%})</p></div>'
        )
    out.write_text(
        "<!doctype html><meta charset=utf-8><title>Stage 1 review</title><style>"
        "body{font:13px system-ui;margin:16px;background:#f4f4f4}"
        ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}"
        ".c{background:#fff;padding:8px;border-left:4px solid #2a9d4b}.c.blurry{border-color:#d33}"
        ".imgs{display:flex;gap:6px}.imgs img{width:50%;height:200px;object-fit:contain;background:#ddd}"
        "p{margin:4px 0}</style><div class=g>" + "".join(cards) + "</div>"
    )
