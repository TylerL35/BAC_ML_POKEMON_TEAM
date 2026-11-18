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

Stage 2: the same path takes the 8/9/10 grader as well as slice 1's scorer. A grader
whose saved variant uses the network embeds every gradable tile with that variant's
encoder, adds the per-region ``nn_grade`` and predicts from ``grader_features``; the
answer then also carries ``p8`` / ``p9`` / ``p10`` and the per-photo
``register_methods``. The encoder is made only when a gradable tile exists, so a
measurement-only grader never loads a model.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from cardlab.anomaly import score_tiles
from cardlab.centering import CTR_COLUMNS
from cardlab.centering_refs import CenteringRefs, load_centering_refs
from cardlab.collect import image_urls
from cardlab.config import Settings
from cardlab.fetch import fetch_urls
from cardlab.grader import GraderBundle, grader_features
from cardlab.labels import parse_title_grade
from cardlab.pipeline import photo_columns, process_photo
from cardlab.pristine import load_pristine
from cardlab.regions import REGION_NAMES, cut_regions, region_gradable
from cardlab.scorer import ScorerBundle, listing_features
from cardlab.sources import OTHER_SET, other_set_title, read_cards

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
    *CTR_COLUMNS,
]

_SIDES = ("front", "back")

#: the per-tile probe columns a network grader reads (``cardlab.grader.NN_COLUMNS``).
_NN_TILE_COLUMNS = ("nn_p8", "nn_p9", "nn_p10", "nn_grade")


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


def _tile_rows(
    images: list,
    pristine,
    settings: Settings,
    segmenter=None,
    grader_hint: str | None = None,
    centering_refs: CenteringRefs | None = None,
) -> tuple[list[dict], list]:
    """``process_photo`` every image, then flatten the (ungraded) tiles into rows."""
    results = [
        process_photo(
            img,
            pristine,
            "unknown",
            settings,
            grader_hint=grader_hint,
            segmenter=segmenter,
            centering_refs=centering_refs,
        )
        for img in images
    ]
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
                **{column: columns[column] for column in CTR_COLUMNS},
            })
    return rows, results


def _regions(tiles: pd.DataFrame, with_nn: bool = False) -> dict:
    """Per ``"<side>:<region>"`` the gradability and the chosen view's accounting.

    ``with_nn`` adds the chosen view's ``nn_grade`` (``None`` when that region has no
    probe output) to every region, gradable or not; slice 1's scorer keeps its slice 1
    region shape.
    """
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
                entry = {
                    "gradable": False,
                    "reason": _most_common(reasons),
                    "photo": None,
                    "anomaly_border": None,
                    "anomaly_silhouette": None,
                }
                if with_nn:
                    entry["nn_grade"] = None
                regions[key] = entry
            else:
                row = gradable.loc[gradable["sharpness"].idxmax()]
                entry = {
                    "gradable": True,
                    "reason": None,
                    "photo": str(row["photo_id"]),
                    "anomaly_border": _finite(row["anomaly_border"]),
                    "anomaly_silhouette": _finite(row["anomaly_silhouette"]),
                }
                if with_nn:
                    entry["nn_grade"] = _finite(row.get("nn_grade"))
                regions[key] = entry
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


def _label_basis(bundle) -> list[int] | None:
    """Slice 1's label ranks; the 8/9/10 grader trains on point labels only, so ``None``."""
    return getattr(bundle, "label_basis", None)


def _register_methods(results: list) -> list[str]:
    """The registration method of each photo, in the order the photos were given."""
    return [str(result.reg.register_method) for result in results]


def _grader_keys(
    is_grader: bool,
    probs: dict | None,
    methods: list[str],
    title_other_set: bool = False,
    warning: str | None = None,
) -> dict:
    """The stage 2 trailing keys (probabilities, methods, other-set flag); none for the scorer.

    Slice 1's ``test_score_listing.py`` compares the scorer's key set exactly, so a
    scorer's answer keeps its slice 1 shape and only a grader gains these keys.
    """
    if not is_grader:
        return {}
    probs = probs or {}
    return {
        "p8": probs.get("p8"),
        "p9": probs.get("p9"),
        "p10": probs.get("p10"),
        "register_methods": list(methods),
        "title_other_set": title_other_set,
        "warnings": [] if warning is None else [warning],
    }


def _other_set_info(title: str | None) -> tuple[bool, str | None]:
    """``(is_other_set, warning)`` for a title that names another set."""
    if not other_set_title(title):
        return False, None
    match = OTHER_SET.search(str(title)) if title is not None else None
    named = match.group(0).strip() if match else str(title)
    return True, f"title names another set: {named}"


def _title_grader(title: str | None) -> str | None:
    """The grader a title states (``"PSA"``), or ``None`` when it states none."""
    parsed = parse_title_grade(title)
    return None if parsed is None else parsed[0]


def _encoder_for(model_name: str):
    """The frozen encoder for ``model_name``: SigLIP 2 by name, DINOv3 otherwise."""
    from cardlab.embed import DinoV3Encoder, SiglipEncoder

    if "siglip" in str(model_name).lower():
        return SiglipEncoder(model_name)
    return DinoV3Encoder(model_name)


def _gradable_tiles(
    rows: list[dict], images: list, results: list, settings: Settings
) -> list[tuple[int, object]]:
    """``(row index, RegionTile)`` for every gradable tile of every registered photo.

    ``process_photo`` keeps only each tile's measurements, so the region is cut again
    from the registered photo, exactly as ``cardlab.embed`` cuts it.
    """
    from cardlab.embed import KIND

    wanted: dict[str, list[tuple[int, str]]] = {}
    for index, row in enumerate(rows):
        if row.get("gradable") and row["tile_name"] in KIND:
            wanted.setdefault(row["photo_id"], []).append((index, row["tile_name"]))

    pairs: list[tuple[int, object]] = []
    for photo_id, entries in wanted.items():
        position = int(photo_id)
        reg = results[position].reg
        if reg.quad is None:
            continue
        cut = {
            tile.name: tile
            for tile in cut_regions(images[position], reg, settings)
        }
        for index, name in entries:
            tile = cut.get(name)
            if tile is not None:
                pairs.append((index, tile))
    return pairs


def _attach_nn(
    rows: list[dict],
    images: list,
    results: list,
    bundle: GraderBundle,
    settings: Settings,
    encoder,
) -> None:
    """Give every gradable tile its probe output (``nn_p8`` ... ``nn_grade``).

    The encoder is created only when there is at least one gradable tile to embed, so a
    measurement-only grader (no probes) and a listing with nothing gradable never load
    a model. The tiles are embedded exactly as ``cardlab.embed`` embeds them, so a
    scored region sees the same vector its probe was trained on.
    """
    from cardlab.embed import KIND, _tile_vectors

    pairs = _gradable_tiles(rows, images, results, settings)
    if not pairs:
        return
    if encoder is None:
        encoder = _encoder_for(bundle.embed_model)
    for (index, tile), vector in zip(
        pairs, _tile_vectors([tile for _, tile in pairs], encoder)
    ):
        frame = bundle.probes.predict(KIND[tile.name], np.asarray(vector).reshape(1, -1))
        for column in _NN_TILE_COLUMNS:
            rows[index][column] = float(frame[column].iloc[0])


def _empty_result(
    bundle: ScorerBundle,
    card_id: str | None,
    in_scope: bool,
    reason: str,
    is_grader: bool = False,
    title_other_set: bool = False,
    warning: str | None = None,
) -> dict:
    return {
        "score": None,
        "interval": None,
        "trained_range": bundle.trained_range,
        "can_tell": False,
        "reason": reason,
        "label_basis": _label_basis(bundle),
        "regions": {},
        "centering": {"unmeasurable": "no photos"},
        "holder": None,
        "card_id": card_id,
        "in_scope": in_scope,
        **_grader_keys(is_grader, None, [], title_other_set, warning),
    }


def score_photos(
    images: list[np.ndarray],
    title: str | None,
    bundle: ScorerBundle | GraderBundle,
    settings: Settings,
    cards: pd.DataFrame,
    segmenter=None,
    encoder=None,
    strict_set: bool = False,
    card_id: str | None = None,
    on_step: Callable[[str, dict], None] | None = None,
) -> dict:
    """Score one listing's photos; ``images`` is a list of BGR arrays.

    ``bundle`` is slice 1's scorer or the stage 2 8/9/10 grader. ``segmenter`` is the
    registration fallback (used only by rules v2) and ``encoder`` overrides the frozen
    encoder the grader's network variant would otherwise create for itself. An other-set
    title (``cardlab.sources.other_set_title``) warns by default and refuses only when
    ``strict_set`` is true.

    ``card_id`` overrides ``resolve_card`` (an unknown id raises ``ValueError``), and
    ``on_step``, when given, receives the ``"card"``, ``"registered"`` and ``"regions"``
    checkpoints in that order as grading proceeds.
    """
    is_grader = isinstance(bundle, GraderBundle)
    with_nn = is_grader and bundle.probes is not None and bundle.embed_model is not None
    grader_hint = _title_grader(title)
    title_other_set, other_warning = _other_set_info(title)

    if card_id is not None:
        if cards is None or len(cards) == 0 or card_id not in set(cards["card_id"].astype(str)):
            raise ValueError(f"unknown card_id: {card_id}")
    else:
        card_id = resolve_card(title, cards)
    in_scope = card_id is not None
    if on_step is not None:
        on_step(
            "card",
            {
                "card_id": card_id,
                "in_scope": in_scope,
                "title_other_set": title_other_set,
                "warning": other_warning,
            },
        )
    pristine = _load_pristine(card_id, cards, settings) if card_id is not None else None
    # The stage 3 centering references are set-wide: loaded once, absent on a root
    # that has not run `cardlab centering-refs` (every ctr_reason is then
    # "no_reference", exactly as in the batch pipeline).
    centering_refs = load_centering_refs(settings)

    if not images:
        return _empty_result(
            bundle, card_id, in_scope, "no photos", is_grader, title_other_set, other_warning
        )

    rows, results = _tile_rows(
        images, pristine, settings, segmenter=segmenter, grader_hint=grader_hint,
        centering_refs=centering_refs,
    )

    # Drop-to-unrecognised: when the title resolved a card but no front photo
    # actually matches it, forget the card and re-measure without a pristine.
    if card_id is not None and pristine is not None and _identity_mismatch(results):
        card_id = None
        in_scope = False
        pristine = None
        rows, results = _tile_rows(
            images, pristine, settings, segmenter=segmenter, grader_hint=grader_hint,
            centering_refs=centering_refs,
        )

    if on_step is not None:
        on_step("registered", {"results": results, "card_id": card_id})

    for row in rows:
        gradable, reason = region_gradable(
            row, row["register_quality"], row["px_per_mm"], card_id,
            bundle.sharpness_refs, settings,
        )
        row["gradable"] = gradable
        row["gradable_reason"] = reason

    if with_nn:
        _attach_nn(rows, images, results, bundle, settings, encoder)

    tiles = pd.DataFrame(rows) if rows else pd.DataFrame(columns=_TILE_COLUMNS)
    tiles = score_tiles(tiles)

    if on_step is not None:
        on_step("regions", {"tiles": tiles})

    centering, holder = _centering_and_holder(tiles)
    regions = _regions(tiles, with_nn)
    methods = _register_methods(results)

    if _is_lot(title):
        return {
            "score": None,
            "interval": None,
            "trained_range": bundle.trained_range,
            "can_tell": False,
            "reason": _lot_reason(rows, results),
            "label_basis": _label_basis(bundle),
            "regions": regions,
            "centering": centering,
            "holder": holder,
            "card_id": card_id,
            "in_scope": in_scope,
            **_grader_keys(is_grader, None, methods, title_other_set, other_warning),
        }

    if title_other_set and strict_set:
        return {
            "score": None,
            "interval": None,
            "trained_range": bundle.trained_range,
            "can_tell": False,
            "reason": f"other set: {other_warning}",
            "label_basis": _label_basis(bundle),
            "regions": regions,
            "centering": centering,
            "holder": holder,
            "card_id": card_id,
            "in_scope": in_scope,
            **_grader_keys(is_grader, None, methods, title_other_set, other_warning),
        }

    features = (
        grader_features(tiles, with_nn, centering=bundle.centering)
        if is_grader
        else listing_features(tiles)
    )
    prediction = bundle.predict(features)
    reason = None if prediction.can_tell else _cannot_tell_reason(prediction.reason, rows, results)

    return {
        "score": prediction.score,
        "interval": prediction.interval,
        "trained_range": bundle.trained_range,
        "can_tell": prediction.can_tell,
        "reason": reason,
        "label_basis": _label_basis(bundle),
        "regions": regions,
        "centering": centering,
        "holder": holder,
        "card_id": card_id,
        "in_scope": in_scope,
        **_grader_keys(is_grader, prediction.probs, methods, title_other_set, other_warning),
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
    bundle: ScorerBundle | GraderBundle,
    settings: Settings,
    client,
    segmenter=None,
    strict_set: bool = False,
) -> dict:
    """Fetch one listing's gallery and score it; ``client`` needs ``get_item``."""
    item = client.get_item(ref)
    urls = image_urls(item)
    images = _fetched_images(fetch_urls(urls, settings), urls)
    cards = read_cards(settings.silver_dir)
    return score_photos(
        images, item.get("title"), bundle, settings, cards,
        segmenter=segmenter, strict_set=strict_set,
    )
