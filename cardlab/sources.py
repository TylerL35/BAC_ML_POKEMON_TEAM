"""Readers for B's silver tables: cards, and candidate listing/sale rows.

This module is read-only. It never writes to `silver/`; `fetch` and later stages own anything
that leaves `cardlab/`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

CANDIDATE_COLUMNS = [
    "source",
    "item_id",
    "item_group",
    "position",
    "url",
    "card_id",
    "card_set_id",
    "card_local_id",
    "match_confidence",
    "title",
    "price",
    "ended_at",
    "buying_format",
    "best_offer_accepted",
    "seller",
    "grader",
    "grade_raw",
    "grade_source",
    "raw_condition",
    "psa_cert",
]

CARD_COLUMNS = [
    "card_id",
    "set_id",
    "local_id",
    "name",
    "rarity_norm",
    "rarity_rank",
    "image_url_hi",
]

LISTING_SOURCE = "soldcomps_listing"
SALE_SOURCE = "soldcomps_sale"
CARD_SET_ID = "sv01"

#: set codes and names that name a set other than sv01; a title that matches is another card.
_OTHER_SET_CODES = r"PAL|OBF|PAR|MEW|PAF|TEF|TWM|SFA|SCR|SSP|PRE|JTG|DRI|BLK|WHT|SVP|SVE|MEP"
OTHER_SET = re.compile(
    r"\b(?:" + _OTHER_SET_CODES + r")\s*EN\b"
    r"|PALDEA EVOLVED|OBSIDIAN FLAMES|PARADOX RIFT|PALDEAN FATES|TEMPORAL FORCES|TWILIGHT MASQUERADE"
    r"|SHROUDED FABLE|STELLAR CROWN|SURGING SPARKS|PRISMATIC EVOLUTION|JOURNEY TOGETHER|DESTINED RIVALS"
    r"|BLACK BOLT|WHITE FLARE|\bPOKEMON 151\b|\bSV ?151\b"
    r"|\bJP\b|\bJPN\b|JAPANESE|\bSV1[VSA]\b|\bSV-P\b|CHINESE|KOREAN"
    r"|\bSWSH\b|SWORD\s*(?:&|AND)\s*SHIELD"
    r"|\bSVP\b|BLACK STAR PROMO|SUN\s*(?:&|AND)\s*MOON|\bXY\b",
    re.IGNORECASE,
)


def other_set_title(title: object) -> bool:
    """True when the title names another set, a non-English print, or a different SV1 subset."""
    return title is not None and OTHER_SET.search(str(title)) is not None


def rematch_card(title: object, scope: pd.DataFrame) -> str | None:
    """The one card a mismatched title actually names, or ``None``.

    Exactly one registry set must be named, the title must carry ``NNN/<printed total>`` for
    that set, and the resulting ``card_id`` must be in ``scope``. Anything ambiguous stays
    unlabelled rather than guessing.
    """
    from cardlab.sets import SETS, title_set_ids

    named = title_set_ids(title)
    if len(set(named)) != 1:
        return None
    set_id = named[0]
    info = SETS.get(set_id)
    if info is None:
        return None
    match = re.search(r"\b(\d{1,3})\s*/\s*(\d{1,3})\b", "" if title is None else str(title))
    if match is None:
        return None
    number, total = int(match.group(1)), int(match.group(2))
    if total != info.printed_total:
        return None
    card_id = f"{set_id}-{number:03d}"
    if "card_id" not in scope.columns:
        return None
    return card_id if card_id in set(scope["card_id"].astype(str)) else None


def item_group(item_id: str) -> str:
    """Legacy numeric eBay item id: `"v1|366749903594|0"` -> `"366749903594"`."""
    parts = str(item_id).split("|")
    return parts[1] if len(parts) >= 2 else parts[0]


def _read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """A column as object dtype with missing values held as `None`, or all-`None` if absent."""
    if name not in frame.columns:
        return pd.Series([None] * len(frame), index=frame.index, dtype=object)
    series = frame[name].astype(object)
    return series.where(series.notna(), None)


def _numeric_column(frame: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(_column(frame, name), errors="coerce")


def _local_id(card_id: object) -> str | None:
    if not isinstance(card_id, str) or "-" not in card_id:
        return None
    return card_id.split("-")[1]


def _item_group_or_none(item_id: object) -> str | None:
    return None if item_id is None else item_group(item_id)


def _grade_source(graders: pd.Series) -> list[str]:
    return ["title" if grader is not None else "none" for grader in graders]


def _empty_candidates() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=object) for column in CANDIDATE_COLUMNS})


def _confidence(confidence: pd.Series, titles: pd.Series) -> pd.Series:
    """Stored `match_confidence`, overridden to `mismatch` where the title names another set."""
    flagged = titles.map(other_set_title)
    return confidence.mask(flagged, "mismatch")


def _listing_rows(listings: pd.DataFrame) -> pd.DataFrame:
    if listings.empty:
        return _empty_candidates()
    item_ids = _column(listings, "item_id")
    graders = _column(listings, "grader")
    card_ids = _column(listings, "card_id")
    titles = _column(listings, "title")
    return pd.DataFrame(
        {
            "source": LISTING_SOURCE,
            "item_id": item_ids,
            "item_group": item_ids.map(_item_group_or_none),
            "position": 0,
            "url": _column(listings, "image_url"),
            "card_id": card_ids,
            "card_set_id": CARD_SET_ID,
            "card_local_id": card_ids.map(_local_id),
            "match_confidence": _confidence(_column(listings, "match_confidence"), titles),
            "title": titles,
            "price": _numeric_column(listings, "price"),
            "ended_at": None,
            "buying_format": _column(listings, "listing_type"),
            "best_offer_accepted": None,
            "seller": _column(listings, "seller"),
            "grader": graders,
            "grade_raw": _numeric_column(listings, "grade"),
            "grade_source": _grade_source(graders),
            "raw_condition": None,
            "psa_cert": _column(listings, "cert_number"),
        },
        index=listings.index,
    )[CANDIDATE_COLUMNS]


def _sale_rows(sales: pd.DataFrame) -> pd.DataFrame:
    if sales.empty:
        return _empty_candidates()
    item_ids = _column(sales, "sale_id")
    graders = _column(sales, "grader")
    card_ids = _column(sales, "card_id")
    titles = _column(sales, "title")
    return pd.DataFrame(
        {
            "source": SALE_SOURCE,
            "item_id": item_ids,
            "item_group": item_ids.map(_item_group_or_none),
            "position": 0,
            "url": _column(sales, "image_url"),
            "card_id": card_ids,
            "card_set_id": CARD_SET_ID,
            "card_local_id": card_ids.map(_local_id),
            "match_confidence": _confidence(_column(sales, "match_confidence"), titles),
            "title": titles,
            "price": _numeric_column(sales, "sold_price"),
            "ended_at": _column(sales, "ended_at"),
            "buying_format": _column(sales, "buying_format"),
            "best_offer_accepted": _column(sales, "best_offer_accepted"),
            "seller": _column(sales, "seller"),
            "grader": graders,
            "grade_raw": _numeric_column(sales, "grade"),
            "grade_source": _grade_source(graders),
            "raw_condition": None,
            "psa_cert": None,
        },
        index=sales.index,
    )[CANDIDATE_COLUMNS]


def read_cards(silver_dir: Path) -> pd.DataFrame:
    """B's `cards.jsonl`, narrowed to the identity columns the corpus needs."""
    cards = _read_jsonl(Path(silver_dir) / "cards.jsonl")
    if cards.empty:
        return pd.DataFrame({column: pd.Series(dtype=object) for column in CARD_COLUMNS})
    out = pd.DataFrame(
        {column: _column(cards, column) for column in CARD_COLUMNS}, index=cards.index
    )[CARD_COLUMNS]
    out["rarity_rank"] = pd.to_numeric(out["rarity_rank"], errors="coerce").astype("Int64")
    return out.reset_index(drop=True)


def scope_cards(cards: pd.DataFrame, min_rank: int = 2) -> pd.DataFrame:
    """Keep rare-and-above cards; flagging happens later, this narrows the corpus scope."""
    ranks = pd.to_numeric(cards["rarity_rank"], errors="coerce").fillna(-1)
    return cards[ranks >= min_rank].reset_index(drop=True)


def read_b(silver_dir: Path) -> pd.DataFrame:
    """B's listings and sales as candidate rows, in `CANDIDATE_COLUMNS` order.

    Rows are never dropped: a sale without an image still becomes a candidate with a null `url`.
    """
    silver_dir = Path(silver_dir)
    listings = _listing_rows(_read_jsonl(silver_dir / "listings.jsonl"))
    sales = _sale_rows(_read_jsonl(silver_dir / "sales.jsonl"))
    out = pd.concat([listings, sales], ignore_index=True)
    for column in ("price", "grade_raw"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out[CANDIDATE_COLUMNS]
