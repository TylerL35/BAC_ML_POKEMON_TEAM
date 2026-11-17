"""Score one eBay listing: the spec section 11a.4 answer for a single item.

``score_photos`` is the single-listing form of the batch pipeline: it resolves the
roster card from the title, registers/measures/cuts each photo with
``process_photo``, grades the tiles against the bundle's sharpness references,
scores the anomalies and builds the one-listing feature vector ``listing_features``
expects before calling ``bundle.predict``. ``score_listing`` fronts the same path
with eBay: one ``get_item`` call, then ``image_urls`` -> ``fetch_urls`` -> read the
files -> ``score_photos``.

The returned dict is the spec section 11a.4 shape: a 1-10 ``score`` (or ``None``)
plus everything that made the number honest -- the per-region accounting, centering,
holder, resolved card identity and the in-scope flag.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.anomaly import score_tiles
from cardlab.collect import image_urls
from cardlab.config import Settings
from cardlab.fetch import fetch_urls
from cardlab.pipeline import photo_columns, process_photo
from cardlab.pristine import load_pristine
from cardlab.regions import REGION_NAMES, region_gradable
from cardlab.scorer import ScorerBundle, listing_features
from cardlab.sources import read_cards

#: the set total in a title's ``NNN/198`` number (sv01 holds 198 cards).
SET_TOTAL = 198
_IDENTITY_MIN = 0.3

_PLAIN_ID = re.compile(r"(\d+)")
_V1_ID = re.compile(r"v1\|(\d+)\|0")
_URL_ID = re.compile(r"ebay\.com/itm/(\d+)")
_TITLE_NUMBER = re.compile(rf"\b(\d{{1,3}})\s*/\s*{SET_TOTAL}\b")
_TITLE_HASH = re.compile(r"#\s*(\d{1,3})\b")
#: lot/bundle/playset titles: these must answer "can't tell", never score one card from a lot.
_LOT_TITLE = re.compile(r"\b(lot|bundle|joblot|playset)\b", re.IGNORECASE)

#: columns of the one-listing tile frame handed to ``listing_features`` / ``score_tiles``.
_TILE_COLUMNS = [
    "photo_id", "tile_name", "px", "is_back", "gradable", "gradable_reason",
    "sharpness", "glare_frac", "whitening_frac", "outline_dev_mm",
    "centering_lr", "centering_tb", "centering_measurable", "centering_reason",
    "px_per_mm", "holder", "register_quality", "register_reason",
]

_SIDES = ("front", "back")


def parse_listing_ref(ref: str) -> str:
    """The legacy item id from plain digits, ``v1|<id>|0`` or an ``ebay.com/itm/<id>`` URL."""
    text = str(ref).strip()
    match = _PLAIN_ID.fullmatch(text) or _V1_ID.fullmatch(text)
    if match:
        return match.group(1)
    match = _URL_ID.search(text)
    if match:
        return match.group(1)
    raise ValueError(f"cannot parse listing reference: {ref!r}")


def resolve_card(title: str | None, cards: pd.DataFrame) -> str | None:
    """The roster card whose ``local_id`` appears as ``<local_id>/198`` or ``#<local_id>``."""
    if title is None or cards is None or len(cards) == 0:
        return None
    text = str(title)
    match = _TITLE_NUMBER.search(text) or _TITLE_HASH.search(text)
    if match is None:
        return None
    number = int(match.group(1))
    for _, row in cards.iterrows():
        local_id = row.get("local_id")
        if local_id is None or (isinstance(local_id, float) and np.isnan(local_id)):
            continue
        try:
            if int(str(local_id)) == number:
                card_id = row.get("card_id")
                return None if card_id is None else str(card_id)
        except (TypeError, ValueError):
            continue
    return None


def _blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return False


def _is_lot(title: str | None) -> bool:
    """True when the title names a lot/bundle/job lot/playset (case-insensitive)."""
    if title is None:
        return False
    return _LOT_TITLE.search(str(title)) is not None


def _load_pristine(card_id: str | None, cards: pd.DataFrame, settings: Settings):
    if card_id is None or cards is None or len(cards) == 0:
        return None
    match = cards.loc[cards["card_id"].astype(str) == str(card_id)]
    if match.empty:
        return None
    row = match.iloc[0]
    set_id, local_id = row.get("set_id"), row.get("local_id")
    if _blank(set_id) or _blank(local_id):
        return None
    path = settings.pristine_dir / str(set_id) / f"{local_id}.webp"
    return load_pristine(path) if path.exists() else None


def _most_common(values: list) -> str | None:
    if not values:
        return None
    return Counter(values).most_common(1)[0][0]


def _finite(value: object) -> float | None:
    """A value as a JSON-safe float, or None when missing/NaN."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else number


def _text(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value)


def _identity_mismatch(results: list) -> bool:
    """True when every registered front photo disagrees with the resolved card."""
    scores = [r.reg.identity_score for r in results if r.reg.identity_score is not None]
    if not scores:
        return False
    return all(s < _IDENTITY_MIN for s in scores)


def _tile_rows(images: list, pristine, settings: Settings) -> tuple[list[dict], list]:
    """``process_photo`` every image, then flatten the (ungraded) tiles into rows."""
    results = [process_photo(img, pristine, "unknown", settings) for img in images]
    rows: list[dict] = []
    for index, result in enumerate(results):
        columns = photo_columns(result)
        for tile in result.tiles:
            rows.append({
                "photo_id": str(index),
                "tile_name": tile["tile_name"],
                "px": tile["px"],
                "is_back": columns["is_back"],
                "sharpness": tile["sharpness"],
                "glare_frac": tile["glare_frac"],
                "whitening_frac": tile["whitening_frac"],
                "outline_dev_mm": tile["outline_dev_mm"],
                "centering_lr": columns["centering_lr"],
                "centering_tb": columns["centering_tb"],
                "centering_measurable": columns["centering_measurable"],
                "centering_reason": columns["centering_reason"],
                "px_per_mm": columns["px_per_mm"],
                "holder": columns["holder"],
                "register_quality": columns["register_quality"],
                "register_reason": columns["register_reason"],
            })
    return rows, results


def _regions(tiles: pd.DataFrame) -> dict:
    """Per ``"<side>:<region>"`` the gradability and the chosen view's accounting."""
    regions: dict[str, dict] = {}
    if tiles.empty:
        return regions
    back = tiles["is_back"].fillna(False).astype(bool)
    names = tiles["tile_name"].astype(str)
    for side in _SIDES:
        side_mask = back if side == "back" else ~back
        for region in REGION_NAMES:
            key = f"{side}:{region}"
            subset = tiles.loc[side_mask & (names == region)]
            gradable = subset.loc[subset["gradable"].astype(bool)]
            if gradable.empty:
                reasons = [r for r in subset["gradable_reason"].tolist() if r is not None]
                regions[key] = {
                    "gradable": False,
                    "reason": _most_common(reasons),
                    "photo": None,
                    "anomaly_border": None,
                    "anomaly_silhouette": None,
                }
            else:
                row = gradable.loc[gradable["sharpness"].idxmax()]
                regions[key] = {
                    "gradable": True,
                    "reason": None,
                    "photo": str(row["photo_id"]),
                    "anomaly_border": _finite(row["anomaly_border"]),
                    "anomaly_silhouette": _finite(row["anomaly_silhouette"]),
                }
    return regions


def _centering_and_holder(tiles: pd.DataFrame) -> tuple[dict, str | None]:
    """The listing's centering and holder from the sharpest front photo, like the scorer."""
    if tiles.empty:
        return {"unmeasurable": "no_frame"}, None
    back = tiles["is_back"].fillna(False).astype(bool)
    front = tiles.loc[~back]
    if front.empty:
        return {"unmeasurable": "no_frame"}, None

    measurable = front.loc[front["centering_measurable"].fillna(False).astype(bool)]
    if not measurable.empty:
        sharpest = measurable.groupby("photo_id")["sharpness"].max().idxmax()
        rep = measurable.loc[measurable["photo_id"] == sharpest].iloc[0]
        centering = {"lr": _finite(rep["centering_lr"]), "tb": _finite(rep["centering_tb"])}
        return centering, _text(rep["holder"])

    sharpest = front.groupby("photo_id")["sharpness"].max().idxmax()
    rep = front.loc[front["photo_id"] == sharpest].iloc[0]
    reason = _text(rep["centering_reason"]) or "no_frame"
    return {"unmeasurable": reason}, _text(rep["holder"])


def _dominant_suffix(rows: list[dict], results: list) -> str | None:
    """The dominant registration/gradability reason across the listing's photos."""
    if not rows:
        return _most_common([r.reg.register_reason for r in results if r.reg.register_reason is not None])
    return _most_common([t["gradable_reason"] for t in rows if t["gradable_reason"] is not None])


def _cannot_tell_reason(coverage_reason: str | None, rows: list[dict], results: list) -> str | None:
    """The coverage reason plus the dominant region/registration reason behind it."""
    suffix = _dominant_suffix(rows, results)
    if coverage_reason and suffix:
        return f"{coverage_reason}: {suffix}"
    return coverage_reason or suffix


def _lot_reason(rows: list[dict], results: list) -> str:
    """The "lot listing" refusal plus the dominant reason behind it."""
    suffix = _dominant_suffix(rows, results)
    return f"lot listing: {suffix}" if suffix else "lot listing"


def _empty_result(bundle: ScorerBundle, card_id: str | None, in_scope: bool, reason: str) -> dict:
    return {
        "score": None,
        "interval": None,
        "trained_range": bundle.trained_range,
        "can_tell": False,
        "reason": reason,
        "label_basis": bundle.label_basis,
        "regions": {},
        "centering": {"unmeasurable": "no photos"},
        "holder": None,
        "card_id": card_id,
        "in_scope": in_scope,
    }


def score_photos(
    images: list[np.ndarray],
    title: str | None,
    bundle: ScorerBundle,
    settings: Settings,
    cards: pd.DataFrame,
) -> dict:
    """Score one listing's photos; ``images`` is a list of BGR arrays."""
    card_id = resolve_card(title, cards)
    in_scope = card_id is not None
    pristine = _load_pristine(card_id, cards, settings) if card_id is not None else None

    if not images:
        return _empty_result(bundle, card_id, in_scope, "no photos")

    rows, results = _tile_rows(images, pristine, settings)

    # Drop-to-unrecognised: when the title resolved a card but no front photo
    # actually matches it, forget the card and re-measure without a pristine.
    if card_id is not None and pristine is not None and _identity_mismatch(results):
        card_id = None
        in_scope = False
        pristine = None
        rows, results = _tile_rows(images, pristine, settings)

    for row in rows:
        gradable, reason = region_gradable(
            row, row["register_quality"], row["px_per_mm"], card_id,
            bundle.sharpness_refs, settings,
        )
        row["gradable"] = gradable
        row["gradable_reason"] = reason

    tiles = pd.DataFrame(rows) if rows else pd.DataFrame(columns=_TILE_COLUMNS)
    tiles = score_tiles(tiles)

    centering, holder = _centering_and_holder(tiles)
    regions = _regions(tiles)

    if _is_lot(title):
        return {
            "score": None,
            "interval": None,
            "trained_range": bundle.trained_range,
            "can_tell": False,
            "reason": _lot_reason(rows, results),
            "label_basis": bundle.label_basis,
            "regions": regions,
            "centering": centering,
            "holder": holder,
            "card_id": card_id,
            "in_scope": in_scope,
        }

    prediction = bundle.predict(listing_features(tiles))
    reason = None if prediction.can_tell else _cannot_tell_reason(prediction.reason, rows, results)

    return {
        "score": prediction.score,
        "interval": prediction.interval,
        "trained_range": bundle.trained_range,
        "can_tell": prediction.can_tell,
        "reason": reason,
        "label_basis": bundle.label_basis,
        "regions": regions,
        "centering": centering,
        "holder": holder,
        "card_id": card_id,
        "in_scope": in_scope,
    }


def _read_image(path: str | Path) -> np.ndarray | None:
    path = Path(path)
    if not path.exists():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _fetched_images(log: pd.DataFrame, urls: list[str]) -> list[np.ndarray]:
    ok = log.loc[log["status"] == "ok"]
    by_url = dict(zip(ok["url"], ok["local_path"]))
    images: list[np.ndarray] = []
    for url in urls:
        local = by_url.get(url)
        if local is None:
            continue
        image = _read_image(local)
        if image is not None:
            images.append(image)
    return images


def score_listing(
    ref: str,
    bundle: ScorerBundle,
    settings: Settings,
    client,
) -> dict:
    """Fetch one listing's gallery and score it; ``client`` needs ``get_item``."""
    item = client.get_item(ref)
    urls = image_urls(item)
    images = _fetched_images(fetch_urls(urls, settings), urls)
    cards = read_cards(settings.silver_dir)
    return score_photos(images, item.get("title"), bundle, settings, cards)
