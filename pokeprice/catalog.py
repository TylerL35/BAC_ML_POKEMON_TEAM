"""Scarlet & Violet card catalog, built from the open pokemon-tcg-data repository."""
from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from . import config


def _get_json(url: str):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def _number_int(number: str) -> int | None:
    m = re.search(r"\d+", number or "")
    return int(m.group()) if m else None


def build_catalog() -> pd.DataFrame:
    """Download every Scarlet & Violet set and write data/catalog.parquet."""
    config.ensure_dirs()
    sets = [s for s in _get_json(f"{config.CATALOG_REPO_RAW}/sets/en.json") if s["series"] == config.SERIES]
    rows = []
    for s in tqdm(sets, desc="sets"):
        for c in _get_json(f"{config.CATALOG_REPO_RAW}/cards/en/{s['id']}.json"):
            n = _number_int(c.get("number", ""))
            rows.append(
                {
                    "card_id": c["id"],
                    "name": c["name"],
                    "set_id": s["id"],
                    "set_name": s["name"],
                    "number": c.get("number", ""),
                    "number_int": n,
                    "printed_total": s["printedTotal"],
                    "set_total": s["total"],
                    "release_date": s["releaseDate"].replace("/", "-"),
                    "supertype": c.get("supertype", ""),
                    "subtypes": "|".join(c.get("subtypes", [])),
                    "types": "|".join(c.get("types", [])),
                    "rarity": c.get("rarity", "Unknown"),
                    "hp": float(c["hp"]) if str(c.get("hp", "")).isdigit() else None,
                    "artist": c.get("artist", ""),
                    "is_secret": bool(n is not None and n > s["printedTotal"]),
                    "image_small": c["images"]["small"],
                    "image_large": c["images"]["large"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_parquet(config.CATALOG_PATH, index=False)
    return df


@lru_cache(maxsize=1)
def load_catalog() -> pd.DataFrame:
    if not config.CATALOG_PATH.exists():
        raise FileNotFoundError("Catalog missing. Run `pokeprice catalog` first.")
    return pd.read_parquet(config.CATALOG_PATH)


def ref_image_path(card_id: str):
    return config.REF_IMAGE_DIR / f"{card_id}.jpg"


def download_reference_images(workers: int = 16) -> int:
    """Fetch one clean scan per card (used to identify cards in photos)."""
    config.ensure_dirs()
    cat = load_catalog()
    todo = [(r.card_id, r.image_small) for r in cat.itertuples() if not ref_image_path(r.card_id).exists()]

    def fetch(item):
        card_id, url = item
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            Image.open(io.BytesIO(r.content)).convert("RGB").save(ref_image_path(card_id), quality=92)
            return 1
        except Exception:
            return 0

    with ThreadPoolExecutor(workers) as ex:
        ok = sum(tqdm(ex.map(fetch, todo), total=len(todo), desc="reference images"))
    return ok


@lru_cache(maxsize=8192)
def reference_profile(card_id: str) -> dict | None:
    """Borders and border-crossing art of a card's clean reference scan (calibrates condition measurements)."""
    import cv2

    from .vision import condition

    img = cv2.imread(str(ref_image_path(card_id)))
    return condition.reference_profile(img) if img is not None else None
