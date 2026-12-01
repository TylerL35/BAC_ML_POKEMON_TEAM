"""Paths and constants shared across the pipeline."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """Read KEY=VALUE lines from the project's .env (real environment variables win)."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


_load_dotenv()

DATA_DIR = Path(os.environ.get("POKEPRICE_DATA", Path(__file__).resolve().parent.parent / "data"))

CATALOG_PATH = DATA_DIR / "catalog.parquet"
REF_IMAGE_DIR = DATA_DIR / "ref_images"
REF_EMBED_PATH = DATA_DIR / "ref_embeddings.npz"
LISTINGS_PATH = DATA_DIR / "listings.jsonl"
COLLECT_STATE_PATH = DATA_DIR / "collect_state.json"
LISTING_IMAGE_DIR = DATA_DIR / "listing_images"
IMAGE_FEATURES_PATH = DATA_DIR / "image_features.parquet"
TRAIN_TABLE_PATH = DATA_DIR / "train_table.parquet"
MODEL_PATH = DATA_DIR / "model.joblib"
HISTORY_PATH = DATA_DIR / "price_history.parquet"
CARDLAB_FEATURES_PATH = DATA_DIR / "cardlab_features.parquet"

SERIES = "Scarlet & Violet"
CATALOG_REPO_RAW = "https://raw.githubusercontent.com/PokemonTCG/pokemon-tcg-data/master"

# Canonical rectified card size (63mm x 88mm at 10 px/mm).
CARD_W, CARD_H = 630, 880
CARD_ASPECT = CARD_W / CARD_H          # 0.716
SLAB_ASPECT = 3.25 / 5.375             # PSA holder, 0.605

# eBay category "CCG Individual Cards".
EBAY_CATEGORY_ID = "183454"


def ensure_dirs() -> None:
    for d in (DATA_DIR, REF_IMAGE_DIR, LISTING_IMAGE_DIR):
        d.mkdir(parents=True, exist_ok=True)
