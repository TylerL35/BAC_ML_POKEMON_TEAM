"""GraderNet step 1: one bag per physical card, read from the training manifest.

The manifest is one row per (photo, tile). A physical card is a ``group`` of photos of
the same card, so its evidence is spread over many rows: every gradable tile of every
photo is one *token* (:class:`TokenRef`), and the bag also carries the measurement
vector ``grader.py`` builds for the whole group (:class:`Bag`). Two later steps consume
this interface unchanged: ``gn_tiles`` turns a ``TokenRef`` into encoder-ready images,
and ``gn_train`` trains on whole ``Bag`` lists.

Labelled bags come from :func:`build_bags`: one bag per group whose best-provenance
point label is in ``grader.GRADES``. A group that produces no bag is counted with the
reason it was dropped (``no_label``, then ``no_gradable_tokens``); the three counters
partition the manifest's groups, so nothing disappears silently.

The holder adversary also trains on raw (unslabbed) tokens of unlabelled listings, from
:func:`unlabelled_raw_bags`. That pool exists to teach the model what a raw card looks
like, so it must not contain a single sv01 token: it excludes sv01 both by set and by
``sha256`` (an sv01 photo can surface under another set through a shared listing), and
it drops slab tokens, since slab photos are what the pool is meant to counterbalance.

Holder type is never a model input: :data:`MEASURE_KEEP` is ``grader.MEASURE_COLUMNS``
without the four ``holder_*`` one-hots.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cardlab.grader import MEASURE_COLUMNS, _best_point_label, grader_features
from cardlab.regions import REGION_NAMES, SharpnessRefs

__all__ = [
    "Bag",
    "TokenRef",
    "MEASURE_KEEP",
    "build_bags",
    "measure_vector",
    "raw_view",
    "unlabelled_raw_bags",
]

#: the holder one-hots, never an input to GraderNet (spec §3.6, item 4).
HOLDER_COLUMNS = ("holder_none", "holder_sleeve", "holder_toploader", "holder_slab")

#: the measurement columns a bag carries: every ``MEASURE_COLUMNS`` value but the holder.
MEASURE_KEEP: list[str] = [c for c in MEASURE_COLUMNS if c not in HOLDER_COLUMNS]

_SIDE_ORDER = {"front": 0, "back": 1}
#: the region order tokens are sorted in, so a bag is deterministic across runs.
_REGION_ORDER = {name: i for i, name in enumerate(REGION_NAMES)}
_SLAB = "slab"


def _text(value: object) -> str:
    """A stripped string, or ``""`` when the value is absent."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _finite(value: object, default: float = 0.0) -> float:
    """A finite float, or ``default`` (``None``, NaN, inf and non-numbers included)."""
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _flag(value: object, default: bool) -> bool:
    """A boolean column value, ``default`` when it is missing."""
    if value is None or pd.isna(value):
        return default
    return bool(value)


def _gradable_mask(rows: pd.DataFrame) -> pd.Series:
    """The rows that are gradable tiles; a frame without the column is all gradable."""
    if "gradable" not in rows.columns:
        return pd.Series(True, index=rows.index)
    return rows["gradable"].fillna(False).astype(bool)


def _row_gradable(record: dict) -> bool:
    """Whether one manifest row is a gradable tile (missing column: yes, null: no)."""
    if "gradable" not in record:
        return True
    return _flag(record["gradable"], False)


def _text_column(rows: pd.DataFrame, name: str) -> pd.Series:
    """``rows[name]`` as stripped strings (``""`` when the column or a value is missing)."""
    if name not in rows.columns:
        return pd.Series("", index=rows.index, dtype=object)
    return pd.Series(
        [_text(value) for value in rows[name].tolist()], index=rows.index, dtype=object
    )


def _mode_text(rows: pd.DataFrame, name: str) -> str:
    """The most frequent non-empty value of ``name`` in ``rows``; first seen wins a tie."""
    best = ""
    best_count = 0
    counts: dict[str, int] = {}
    for value in _text_column(rows, name).tolist():
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
        if counts[value] > best_count:
            best, best_count = value, counts[value]
    return best


def _point_label(rows: pd.DataFrame) -> float | None:
    """The group's point label in ``GRADES``, as ``grader._best_point_label`` decides it."""
    needed = ("label_lo", "label_hi", "label_source_rank")
    if any(name not in rows.columns for name in needed):
        return None
    return _best_point_label(rows)


def _fold(rows: pd.DataFrame, train_only: bool) -> int | None:
    """The group's sv01 fold, or ``None`` for a train-only group (and one without a fold)."""
    if train_only or "fold" not in rows.columns:
        return None
    folds = pd.to_numeric(rows["fold"], errors="coerce").dropna()
    return int(folds.iloc[0]) if len(folds) else None


def _train_only(rows: pd.DataFrame) -> bool:
    """Whether the group joins every training split.

    Any train-only row makes the whole group train-only, so a group that spans a
    ``test_set_id`` card and another card is never scored on the sv01 side.
    """
    if "train_only" not in rows.columns:
        return False
    return bool(rows["train_only"].fillna(False).astype(bool).any())


def _quality(record: dict, sharp_refs: SharpnessRefs) -> tuple[float, float, float]:
    """The token's quality scalars: sharpness / reference, glare fraction, px per mm.

    Every component is 0 when it was not measured, and the sharpness ratio is 0 when
    the reference is unknown, so a token never carries NaN into the network.
    """
    card_id = _text(record.get("card_id")) or None
    reference = sharp_refs.lookup(card_id, _text(record.get("tile_name")))
    sharpness = _finite(record.get("sharpness"))
    ratio = sharpness / reference if np.isfinite(reference) and reference > 0 else 0.0
    return (
        float(ratio),
        _finite(record.get("glare_frac")),
        _finite(record.get("px_per_mm")),
    )


def _token(record: dict, sharp_refs: SharpnessRefs) -> TokenRef:
    return TokenRef(
        photo_id=_text(record.get("photo_id")),
        sha256=_text(record.get("sha256")),
        local_path=_text(record.get("local_path")),
        tile_name=_text(record.get("tile_name")),
        side="back" if _flag(record.get("is_back"), False) else "front",
        holder=_text(record.get("holder")),
        quality=_quality(record, sharp_refs),
    )


def _token_key(token: TokenRef) -> tuple:
    """Sort key: photo, then side, then region order, then holder."""
    return (
        token.photo_id,
        _SIDE_ORDER.get(token.side, len(_SIDE_ORDER)),
        _REGION_ORDER.get(token.tile_name, len(_REGION_ORDER)),
        token.holder,
    )


def _tokens(rows: pd.DataFrame, sharp_refs: SharpnessRefs) -> list[TokenRef]:
    """One token per gradable row, in a deterministic order."""
    tokens = [
        _token(record, sharp_refs)
        for record in rows.to_dict("records")
        if _row_gradable(record)
    ]
    return sorted(tokens, key=_token_key)


def measure_vector(rows: pd.DataFrame, centering: str = "align") -> np.ndarray:
    """The group's measurement vector: ``MEASURE_KEEP`` from ``grader.grader_features``.

    ``rows`` are one group's manifest rows. Missing measurements stay NaN (the saved
    model imputes them), and the vector is float32 -- without the four ``holder_*``
    one-hots, which are never a GraderNet input.
    """
    features = grader_features(rows, with_nn=False, centering=centering)
    return np.asarray([features.get(c, np.nan) for c in MEASURE_KEEP], dtype=np.float32)


def _bag(
    group: int,
    rows: pd.DataFrame,
    tokens: list[TokenRef],
    grade: float | None,
    centering: str,
    train_only: bool | None = None,
) -> Bag:
    """One physical card: its tokens, its measurement vector and its split bookkeeping.

    ``train_only`` overrides the manifest column when given; the unlabelled pool is
    always train-only, whatever the rows' bookkeeping says.
    """
    if train_only is None:
        train_only = _train_only(rows)
    return Bag(
        group=int(group),
        card_id=_mode_text(rows, "card_id"),
        card_set_id=_mode_text(rows, "card_set_id"),
        grade=grade,
        fold=_fold(rows, train_only),
        train_only=train_only,
        tokens=tokens,
        measure=measure_vector(rows, centering),
    )


def _grouped(manifest: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame]]:
    """``(group, rows)`` per physical card, in group order, row order preserved."""
    if "group" not in manifest.columns:
        raise KeyError("cardlab.gn_data: the manifest has no 'group' column")
    rows = manifest.loc[manifest["group"].notna()]
    for group, group_rows in rows.groupby("group", sort=True, dropna=True):
        yield int(group), group_rows


@dataclass(frozen=True)
class TokenRef:
    """Where one gradable tile lives and how good it is; the input of ``gn_tiles``.

    ``quality`` is ``(sharpness / reference, glare_frac, px_per_mm)``, the three scalars
    attention learns to weigh, each 0 when unmeasured. Deliberately just references:
    pixels are loaded and cached by ``gn_tiles``, so a bag stays cheap to build.
    """

    photo_id: str
    sha256: str
    local_path: str
    tile_name: str
    side: str                  # "front" | "back"
    holder: str
    quality: tuple[float, float, float]


@dataclass(eq=False)
class Bag:
    """One physical card: all its gradable tokens and its holder-free measurements.

    ``grade`` is ``None`` for the unlabelled adversary pool. ``fold`` is ``None`` for
    every ``train_only`` bag: those join all training splits and are never scored in
    sv01 metrics. ``measure`` is float32 of ``MEASURE_KEEP`` with NaN kept.
    ``eq`` is off because ``measure`` is an array (its ``==`` is ambiguous).
    """

    group: int
    card_id: str
    card_set_id: str
    grade: float | None
    fold: int | None
    train_only: bool
    tokens: list[TokenRef]
    measure: np.ndarray


def build_bags(
    manifest: pd.DataFrame,
    sharp_refs: SharpnessRefs,
    centering: str = "align",
) -> tuple[list[Bag], dict[str, int]]:
    """One bag per group with a point label in ``GRADES``, plus the drop counters.

    Tokens are the group's gradable rows. A group is counted, never silently dropped:
    ``no_label`` when its best-provenance label is absent or not a point grade (checked
    first), ``no_gradable_tokens`` when it is labelled but every tile is ungradable.
    ``bags + no_label + no_gradable_tokens`` is the number of groups in the manifest.
    """
    bags: list[Bag] = []
    counts = {"bags": 0, "no_label": 0, "no_gradable_tokens": 0}
    for group, rows in _grouped(manifest):
        grade = _point_label(rows)
        if grade is None:
            counts["no_label"] += 1
            continue
        tokens = _tokens(rows, sharp_refs)
        if not tokens:
            counts["no_gradable_tokens"] += 1
            continue
        bags.append(_bag(group, rows, tokens, grade, centering))
        counts["bags"] += 1
    return bags, counts


def raw_view(bag: Bag) -> Bag | None:
    """The bag's non-slab tokens only, or ``None`` when it has none.

    Raw-card scoring re-predicts a bag with only its non-slab photos (spec §4.4): a
    bag whose photos are all slab has no raw view and is counted -- never scored as
    raw -- by the caller. The group bookkeeping and the measurement vector (a
    group-level aggregate) are carried over unchanged.
    """
    tokens = [token for token in bag.tokens if str(token.holder) != _SLAB]
    if not tokens:
        return None
    return Bag(
        group=bag.group,
        card_id=bag.card_id,
        card_set_id=bag.card_set_id,
        grade=bag.grade,
        fold=bag.fold,
        train_only=bag.train_only,
        tokens=tokens,
        measure=bag.measure,
    )


def unlabelled_raw_bags(
    manifest: pd.DataFrame,
    sharp_refs: SharpnessRefs,
    test_set_id: str,
    centering: str = "align",
) -> list[Bag]:
    """The holder adversary's unlabelled pool: raw tokens of unlabelled, other-set cards.

    Kept groups have no point label, at least one gradable token, and the kept tokens
    are non-slab, from a set other than ``test_set_id``, and not carrying a ``sha256``
    that any ``test_set_id`` row has. The pool is ``train_only`` with ``grade`` and
    ``fold`` ``None``; the measurement vector uses the kept rows only, so a filtered
    sv01 row can never leak through a group-level aggregate.
    """
    test_set = str(test_set_id)
    # A RangeIndex keeps ``rows.index`` slices aligned even if the caller's frame repeats one.
    frame = manifest.reset_index(drop=True)
    sets = _text_column(frame, "card_set_id")
    shas = _text_column(frame, "sha256")
    test_shas = set(shas[(sets == test_set) & (shas != "")].tolist())
    keepable = (
        _gradable_mask(frame)
        & (_text_column(frame, "holder") != _SLAB)
        & (sets != test_set)
        & ~shas.isin(test_shas)
    )

    pool: list[Bag] = []
    for group, rows in _grouped(frame):
        if _point_label(rows) is not None:
            continue
        kept = rows.loc[keepable.loc[rows.index].to_numpy()]
        tokens = _tokens(kept, sharp_refs)
        if not tokens:
            continue
        pool.append(_bag(group, kept, tokens, None, centering, train_only=True))
    return pool
