"""Read Cardlab's results (grade probabilities, centering, nine regions per side) as pokeprice input.

Cardlab writes one JSON object per physical card in the format below (schema_version 1).
docs/cardlab_format.md is the human-readable copy of this spec, and
docs/cardlab_example.json is a complete example.

{
  "schema_version": 1,
  "card_id": "sv01-199",                   required: TCGdex id ("sv01-199", "sv03.5-006")
                                            or pokeprice catalog id ("sv1-199")
  "card_name": "Charizard ex",              optional: checked against the catalog
  "listing_item_id": "v1|1234|0",           optional: eBay item id; only needed for training import
  "grade_probabilities": {"8": 0.2, "9": 0.5, "10": 0.3},
                                            required: keys "1".."10", values 0..1, summing to 1
                                            (+/- 0.01).  Cardlab's P(8) means "8 or lower".
  "predicted_grade": 9,                     optional: Cardlab's argmax(p + beta) prediction
  "centering": {                            optional
     "front": {"lr": 52.5, "tb": 55.0},     share of the LARGER border in percent: 50 = perfect,
     "back":  {"lr": 51.0, "tb": 50.5}      55 means 55/45.  Either axis may be null.
  },
  "regions": {                              optional; per side "front" / "back"
     "front": {
        "corner_tl": {"gradable": true, "whitening": 0.02, "attention": 0.11},
        ... any of the nine region names below
     }
  }
}

Region names (Cardlab's nine tiles per side): corner_tl, corner_tr, corner_bl, corner_br,
edge_top, edge_bottom, edge_left, edge_right, surface_art.
Region fields:
  gradable   bool, default true.  false = Cardlab dropped the tile; whitening/attention must be null.
  whitening  0..1 fraction of the region's border pixels that are whitened (corners and edges;
             null or absent for surface_art).
  attention  0..1 share of GraderNet's attention on this region (summed over all photos).  Across
             all regions of both sides the shares add up to at most 1.

Unknown keys are rejected so that a typo in Cardlab's output never silently becomes "missing".
Put anything else under "extra": {...}, which is kept but not used.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1
SIDES = ("front", "back")
REGIONS = (
    "corner_tl", "corner_tr", "corner_bl", "corner_br",
    "edge_top", "edge_bottom", "edge_left", "edge_right",
    "surface_art",
)
REGION_FIELDS = ("gradable", "whitening", "attention")
GRADES = tuple(range(1, 11))
PROB_TOLERANCE = 0.01
ATTENTION_TOLERANCE = 0.02

# TCGdex set id -> pokemontcg (pokeprice catalog) set id.  Verified against
# github.com/tcgdex/cards-database data/Scarlet & Violet/*.ts on 2026-12-01.
TCGDEX_TO_CATALOG = {
    "sv01": "sv1", "sv02": "sv2", "sv03": "sv3", "sv03.5": "sv3pt5", "sv04": "sv4",
    "sv04.5": "sv4pt5", "sv05": "sv5", "sv06": "sv6", "sv06.5": "sv6pt5", "sv07": "sv7",
    "sv08": "sv8", "sv08.5": "sv8pt5", "sv09": "sv9", "sv10": "sv10",
    "sv10.5b": "zsv10pt5", "sv10.5w": "rsv10pt5", "svp": "svp", "sve": "sve",
}

_TOP_KEYS = {
    "schema_version", "card_id", "card_name", "listing_item_id", "grade_probabilities",
    "predicted_grade", "centering", "regions", "extra",
}


class CardlabFormatError(ValueError):
    """Raised with a message naming the exact field that is wrong."""


@dataclass
class CardlabRecord:
    card_id: str                                # pokeprice catalog id
    source_card_id: str                         # as written by Cardlab
    grade_probs: dict[int, float]               # normalised, only grades present in the input
    predicted_grade: int | None = None
    listing_item_id: str | None = None
    centering: dict = field(default_factory=dict)   # {"front": {"lr": x|None, "tb": y|None}, ...}
    regions: dict = field(default_factory=dict)     # {"front": {"corner_tl": {...}}, ...}

    @property
    def only_top_grades(self) -> bool:
        """True when Cardlab gave only P(8), P(9), P(10): then P(8) means "8 or lower"."""
        return min(self.grade_probs) >= 8

    @property
    def expected_grade(self) -> float:
        return float(sum(g * p for g, p in self.grade_probs.items()))


# ---------------------------------------------------------------- validation helpers

def _num(value, where: str, lo: float | None = None, hi: float | None = None, allow_none: bool = False):
    if value is None:
        if allow_none:
            return None
        raise CardlabFormatError(f"{where}: missing value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CardlabFormatError(f"{where}: expected a number, got {value!r}")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise CardlabFormatError(f"{where}: {value} is outside {lo}..{hi}")
    return float(value)


def _norm_name(name) -> str:
    """Compare names ignoring case, accents, quote style and spacing ("Pokémon" == "Pokemon")."""
    import unicodedata

    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(s.casefold().split())


def resolve_card_id(card_id: str, catalog: pd.DataFrame) -> str:
    """Map a TCGdex or pokeprice card id to a pokeprice catalog id; raise if it is not in the catalog."""
    if not isinstance(card_id, str) or "-" not in card_id:
        raise CardlabFormatError(f"card_id: expected an id like 'sv01-199' or 'sv1-199', got {card_id!r}")
    ids = set(catalog.card_id)
    if card_id in ids:
        return card_id
    set_part, _, number = card_id.rpartition("-")
    set_id = TCGDEX_TO_CATALOG.get(set_part.lower())
    if set_id is None:
        raise CardlabFormatError(
            f"card_id: set {set_part!r} is not a Scarlet & Violet set this tool knows "
            f"(known TCGdex sets: {', '.join(TCGDEX_TO_CATALOG)})"
        )
    norm = number.strip().lstrip("0") or "0"
    candidate = f"{set_id}-{norm}"
    if candidate not in ids:
        raise CardlabFormatError(f"card_id: {card_id!r} maps to {candidate!r}, which is not in the card catalog")
    return candidate


def parse_record(obj: dict, catalog: pd.DataFrame, where: str = "card") -> CardlabRecord:
    """Validate one Cardlab JSON object and return a CardlabRecord.  Raises CardlabFormatError."""
    if not isinstance(obj, dict):
        raise CardlabFormatError(f"{where}: expected a JSON object")
    unknown = set(obj) - _TOP_KEYS
    if unknown:
        raise CardlabFormatError(f"{where}: unknown field(s) {sorted(unknown)} (put extra data under \"extra\")")
    if obj.get("schema_version") != SCHEMA_VERSION:
        raise CardlabFormatError(f"{where}.schema_version: expected {SCHEMA_VERSION}, got {obj.get('schema_version')!r}")

    if "card_id" not in obj:
        raise CardlabFormatError(f"{where}.card_id: missing")
    card_id = resolve_card_id(obj["card_id"], catalog)
    if obj.get("card_name") is not None:
        want = catalog.set_index("card_id").loc[card_id, "name"]
        if _norm_name(obj["card_name"]) != _norm_name(want):
            raise CardlabFormatError(
                f"{where}.card_name: {obj['card_name']!r} does not match catalog card {card_id} ({want!r}); "
                "check the card_id"
            )

    gp = obj.get("grade_probabilities")
    if not isinstance(gp, dict) or not gp:
        raise CardlabFormatError(f"{where}.grade_probabilities: required, e.g. {{\"8\": 0.2, \"9\": 0.5, \"10\": 0.3}}")
    probs: dict[int, float] = {}
    for k, v in gp.items():
        if str(k) not in {str(g) for g in GRADES}:
            raise CardlabFormatError(f"{where}.grade_probabilities: key {k!r} must be a whole grade \"1\"..\"10\"")
        probs[int(k)] = _num(v, f"{where}.grade_probabilities[{k}]", 0.0, 1.0)
    total = sum(probs.values())
    if abs(total - 1.0) > PROB_TOLERANCE:
        raise CardlabFormatError(f"{where}.grade_probabilities: values sum to {total:.4f}, expected 1")
    probs = {g: p / total for g, p in sorted(probs.items())}

    predicted = obj.get("predicted_grade")
    if predicted is not None:
        if isinstance(predicted, bool) or predicted not in GRADES:
            raise CardlabFormatError(f"{where}.predicted_grade: expected a whole grade 1..10, got {predicted!r}")

    item = obj.get("listing_item_id")
    if item is not None and (not isinstance(item, str) or not item):
        raise CardlabFormatError(f"{where}.listing_item_id: expected a non-empty string")

    centering: dict = {}
    cen = obj.get("centering")
    if cen is not None:
        if not isinstance(cen, dict) or set(cen) - set(SIDES):
            raise CardlabFormatError(f"{where}.centering: expected {{\"front\": {{...}}, \"back\": {{...}}}}")
        for side, axes in cen.items():
            if not isinstance(axes, dict) or set(axes) - {"lr", "tb"}:
                raise CardlabFormatError(f"{where}.centering.{side}: expected {{\"lr\": ..., \"tb\": ...}}")
            centering[side] = {
                ax: _num(axes.get(ax), f"{where}.centering.{side}.{ax}", 50.0, 100.0, allow_none=True)
                for ax in ("lr", "tb")
            }

    regions: dict = {}
    reg = obj.get("regions")
    attention_total = 0.0
    if reg is not None:
        if not isinstance(reg, dict) or set(reg) - set(SIDES):
            raise CardlabFormatError(f"{where}.regions: expected {{\"front\": {{...}}, \"back\": {{...}}}}")
        for side, tiles in reg.items():
            if not isinstance(tiles, dict):
                raise CardlabFormatError(f"{where}.regions.{side}: expected an object of region names")
            bad = set(tiles) - set(REGIONS)
            if bad:
                raise CardlabFormatError(
                    f"{where}.regions.{side}: unknown region(s) {sorted(bad)}; expected names from {list(REGIONS)}"
                )
            regions[side] = {}
            for name, vals in tiles.items():
                w = f"{where}.regions.{side}.{name}"
                if not isinstance(vals, dict) or set(vals) - set(REGION_FIELDS):
                    raise CardlabFormatError(f"{w}: expected an object with fields {list(REGION_FIELDS)}")
                gradable = vals.get("gradable", True)
                if not isinstance(gradable, bool):
                    raise CardlabFormatError(f"{w}.gradable: expected true or false")
                whitening = _num(vals.get("whitening"), f"{w}.whitening", 0.0, 1.0, allow_none=True)
                attention = _num(vals.get("attention"), f"{w}.attention", 0.0, 1.0, allow_none=True)
                if not gradable and (whitening is not None or attention is not None):
                    raise CardlabFormatError(f"{w}: a non-gradable region must have null whitening and attention")
                if name == "surface_art" and whitening is not None:
                    raise CardlabFormatError(f"{w}.whitening: surface_art has no border; leave whitening null")
                attention_total += attention or 0.0
                regions[side][name] = {"gradable": gradable, "whitening": whitening, "attention": attention}
    if attention_total > 1.0 + ATTENTION_TOLERANCE:
        raise CardlabFormatError(f"{where}.regions: attention shares add up to {attention_total:.3f}, more than 1")

    return CardlabRecord(
        card_id=card_id, source_card_id=obj["card_id"], grade_probs=probs,
        predicted_grade=predicted, listing_item_id=item, centering=centering, regions=regions,
    )


# ---------------------------------------------------------------- reading files

def read_objects(path: str | Path) -> list[tuple[str, dict]]:
    """[(location, object)] from a .json file (object or list), a .jsonl file, or a folder of them."""
    path = Path(path)
    if path.is_dir():
        out = []
        for p in sorted(path.iterdir()):
            if p.suffix.lower() in (".json", ".jsonl"):
                out += read_objects(p)
        return out
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        out = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    out.append((f"{path.name}:{i}", json.loads(line)))
                except json.JSONDecodeError as e:
                    raise CardlabFormatError(f"{path.name}:{i}: not valid JSON ({e.msg})") from e
        return out
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise CardlabFormatError(f"{path.name}: not valid JSON ({e.msg} at line {e.lineno})") from e
    if isinstance(data, list):
        return [(f"{path.name}[{i}]", o) for i, o in enumerate(data)]
    return [(path.name, data)]


def load_one(path_or_obj, catalog: pd.DataFrame) -> CardlabRecord:
    """Exactly one card from a file path or an already-parsed dict."""
    if isinstance(path_or_obj, dict):
        return parse_record(path_or_obj, catalog)
    objs = read_objects(path_or_obj)
    if len(objs) != 1:
        raise CardlabFormatError(f"{path_or_obj}: expected exactly one card, found {len(objs)}")
    where, obj = objs[0]
    return parse_record(obj, catalog, where)


# ---------------------------------------------------------------- features for the price model

def feature_columns() -> list[str]:
    cols = ["cl_p_le8", "cl_p9", "cl_p10", "cl_expected_grade"]
    cols += [f"cl_center_{s}_{a}" for s in SIDES for a in ("lr", "tb")]
    for s in SIDES:
        for r in REGIONS:
            cols.append(f"cl_{s}_{r}_attention")
            if r != "surface_art":
                cols.append(f"cl_{s}_{r}_whitening")
    cols += [f"cl_{s}_gradable_regions" for s in SIDES]
    cols += [f"cl_{s}_{k}_whitening_max" for s in SIDES for k in ("corner", "edge")]
    return cols


FEATURE_COLUMNS = feature_columns()


def to_features(rec: CardlabRecord) -> dict:
    """The record as cl_* model features (NaN where Cardlab gave nothing)."""
    nan = float("nan")
    f = {c: nan for c in FEATURE_COLUMNS}
    p = rec.grade_probs
    f["cl_p_le8"] = sum(v for g, v in p.items() if g <= 8)
    f["cl_p9"] = p.get(9, 0.0)
    f["cl_p10"] = p.get(10, 0.0)
    f["cl_expected_grade"] = rec.expected_grade
    for s, axes in rec.centering.items():
        for a, v in axes.items():
            f[f"cl_center_{s}_{a}"] = nan if v is None else v
    for s, tiles in rec.regions.items():
        f[f"cl_{s}_gradable_regions"] = float(sum(t["gradable"] for t in tiles.values()))
        for r, t in tiles.items():
            if t["attention"] is not None:
                f[f"cl_{s}_{r}_attention"] = t["attention"]
            if r != "surface_art" and t["whitening"] is not None:
                f[f"cl_{s}_{r}_whitening"] = t["whitening"]
        for kind in ("corner", "edge"):
            vals = [t["whitening"] for r, t in tiles.items() if r.startswith(kind) and t["whitening"] is not None]
            if vals:
                f[f"cl_{s}_{kind}_whitening_max"] = max(vals)
    return f


def import_for_training(path: str | Path, catalog: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate Cardlab outputs for eBay listings; return (feature table keyed by item_id, problems)."""
    rows, problems = [], []
    for where, obj in read_objects(path):
        try:
            rec = parse_record(obj, catalog, where)
        except CardlabFormatError as e:
            problems.append(str(e))
            continue
        if rec.listing_item_id is None:
            problems.append(f"{where}: listing_item_id is required for training import")
            continue
        rows.append({"item_id": rec.listing_item_id, "cl_card_id": rec.card_id, **to_features(rec)})
    df = pd.DataFrame(rows, columns=["item_id", "cl_card_id", *FEATURE_COLUMNS])
    dupes = df.item_id[df.item_id.duplicated()].unique().tolist()
    if dupes:
        problems.append(f"{len(dupes)} item id(s) appear more than once; kept the last: {dupes[:5]}")
        df = df.drop_duplicates("item_id", keep="last")
    return df.reset_index(drop=True), problems
