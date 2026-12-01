"""Turn raw eBay listings into a clean training table, and compute image features for listing photos."""
from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import config
from .cardlab import FEATURE_COLUMNS as CARDLAB_FEATURES
from .catalog import load_catalog
from .titles import number_matches, parse_title
from .vision.condition import FEATURES as CONDITION_FEATURES


def load_listings() -> pd.DataFrame:
    if not config.LISTINGS_PATH.exists():
        raise FileNotFoundError("No listings yet. Run `pokeprice collect` first.")
    with open(config.LISTINGS_PATH) as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _name_in_title(name: str, title: str) -> bool:
    toks = [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) > 1]
    tl = title.lower()
    return all(t in tl for t in toks)


def clean_listings(listings: pd.DataFrame, catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    """Keep single, English, correctly-matched cards with sane prices; attach parsed title fields."""
    cat = (catalog if catalog is not None else load_catalog()).set_index("card_id")
    # A listing seen in several collection rounds keeps only its most recent price.
    if "collected" in listings:
        order = pd.to_datetime(listings["collected"], errors="coerce", utc=True)
        listings = (listings.assign(_t=order)
                    .sort_values("_t", kind="stable", na_position="first").drop(columns="_t"))
    df = listings.drop_duplicates("item_id", keep="last").copy()
    df = df[df.card_id.isin(cat.index) & df.title.notna() & df.price.notna()]
    if "currency" in df:
        df = df[df.currency.fillna("USD") == "USD"]
    parsed = pd.DataFrame([parse_title(t).as_dict() for t in df.title], index=df.index)
    df = pd.concat([df, parsed], axis=1)
    df = df.join(cat[["name", "set_id", "number", "printed_total"]].rename(columns={"number": "number_cat"}), on="card_id")

    ok = ~(df.is_lot | df.is_sealed | df.is_fake | df.is_foreign)
    match = [
        number_matches(parse_title(t), n, pt, s) for t, n, pt, s in zip(df.title, df["number_cat"], df.printed_total, df.set_id)
    ]
    name_ok = [_name_in_title(n, t) for n, t in zip(df.name, df.title)]
    # Title must name the card, and its collector number must agree (or be absent).
    ok &= np.array([(m is not False) and nm for m, nm in zip(match, name_ok)])
    ok &= ~(df.is_graded & df.grade.isna())          # "graded" but grade unreadable
    df = df[ok].copy()

    df["total_price"] = df.price + df.shipping.fillna(0.0)
    df = df[(df.total_price >= 0.75) & (df.total_price < 100_000)]

    # Asking prices contain wild outliers; trim within each (card, grade) group.
    key = df.card_id + "|" + df.grader.fillna("raw") + df.grade.fillna(0).astype(str)
    med = df.groupby(key).total_price.transform("median")
    n = df.groupby(key).total_price.transform("size")
    keep = (n < 5) | ((df.total_price <= 4 * med) & (df.total_price >= med / 4))
    df = df[keep].drop(columns=["number", "total", "name", "set_id", "number_cat", "printed_total"], errors="ignore")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- image features

def _image_features_one(args: tuple[str, str]) -> dict | None:
    item_id, card_id = args
    import cv2

    from .catalog import reference_profile
    from .ebay import listing_image_path
    from .vision.condition import condition_features
    from .vision.rectify import load_bgr, rectify

    cv2.setNumThreads(1)
    try:
        r = rectify(load_bgr(listing_image_path(item_id)))
        feats = condition_features(r.card, r.px_per_mm, r.found, reference_profile(card_id))
        feats.update(item_id=item_id, photo_kind=r.kind, outline_area_frac=r.area_frac)
        return feats
    except Exception:
        return None


def compute_image_features(workers: int = 4) -> pd.DataFrame:
    """Rectify every downloaded listing photo and measure condition features.  Resumable."""
    from .ebay import listing_image_path

    listings = load_listings()
    done = pd.read_parquet(config.IMAGE_FEATURES_PATH) if config.IMAGE_FEATURES_PATH.exists() else pd.DataFrame({"item_id": []})
    have = set(done.item_id)
    first = listings.drop_duplicates("item_id")
    todo = [(i, c) for i, c in zip(first.item_id, first.card_id) if i not in have and listing_image_path(i).exists()]
    rows = []
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for r in tqdm(ex.map(_image_features_one, todo, chunksize=16), total=len(todo), desc="image features"):
                if r:
                    rows.append(r)
    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if rows else done
    out.to_parquet(config.IMAGE_FEATURES_PATH, index=False)
    return out


def merge_cardlab(df: pd.DataFrame, cl: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach imported Cardlab features by eBay item id.  Rows whose Cardlab card differs from the
    listing's card are not attached (counted in the returned stats)."""
    m = df.merge(cl, on="item_id", how="left")
    has = m["cl_card_id"].notna()
    mismatch = has & (m["cl_card_id"] != m["card_id"])
    m.loc[mismatch, CARDLAB_FEATURES] = np.nan
    stats = {"matched": int((has & ~mismatch).sum()), "card_mismatch": int(mismatch.sum()),
             "not_in_listings": int((~cl.item_id.isin(df.item_id)).sum())}
    return m.drop(columns="cl_card_id"), stats


def build_training_table() -> pd.DataFrame:
    df = clean_listings(load_listings())
    if config.IMAGE_FEATURES_PATH.exists():
        df = df.merge(pd.read_parquet(config.IMAGE_FEATURES_PATH), on="item_id", how="left")
    for c in CONDITION_FEATURES:
        if c not in df:
            df[c] = np.nan
    df.attrs["cardlab"] = None
    if config.CARDLAB_FEATURES_PATH.exists():
        df, stats = merge_cardlab(df, pd.read_parquet(config.CARDLAB_FEATURES_PATH))
        df.attrs["cardlab"] = stats
    for c in CARDLAB_FEATURES:
        if c not in df:
            df[c] = np.nan
    stats = df.attrs.get("cardlab")
    df.to_parquet(config.TRAIN_TABLE_PATH, index=False)
    df.attrs["cardlab"] = stats
    return df
