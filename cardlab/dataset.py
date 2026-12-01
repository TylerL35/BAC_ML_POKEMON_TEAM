"""Stage 6: physical-card groups, the ``by_card`` split, labels and the training manifest.

The unit a split must respect is the **physical card**, not a photo and not a file hash:
one real card is photographed many times, relisted, and re-served at other sizes. Rows are
joined into one group when they share a listing (`item_group`), the same bytes (`sha256`),
a PSA cert, or -- inside one `card_id` -- perceptual hashes within `max_hamming` bits.

Perceptual hashes are compared only inside a `card_id`. That is the plan's rule, and on this
corpus it is also the only sane one: the gold energy cards 257 and 258 are sold with swapped
titles, so a corpus-wide hash component is 232 photos wide and, chained through `item_group`,
would swallow every card; the `by_card` split would collapse to a single fold.

The manifest is one row per (photo, tile). Every tile row survives: a photo with no label
gets null label columns and label rank 0 rather than being dropped.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from cardlab.config import Settings
from cardlab.labels import label_rank, target_interval
from cardlab.phash import from_hex, hamming

#: columns whose equality joins two rows into one physical-card group.
GROUP_KEYS = ("item_group", "sha256", "psa_cert")

#: perceptual-hash cluster distance, verbatim from the spec (<= 6).
PHASH_MAX_HAMMING = 6

#: measured columns that scores also writes per tile; the tile row is the unit here, so the
#: tile version wins and the photo-level aggregate is not duplicated into the manifest.
TILE_WINS = ("sharpness", "glare_frac", "gradable", "gradable_reason")

#: the label block ``build_labels`` writes, in order.
LABEL_COLUMNS = [
    "photo_id",
    "item_group",
    "tile_name",
    "label_type",
    "value",
    "value_lo",
    "value_hi",
    "grade_source",
    "label_source_rank",
    "annotator",
    "labelled_at",
    "seconds_spent",
    "triaged",
]

#: the columns ``find_leaks`` treats as leak keys, in report order.
LEAK_KEYS = ("group", "sha256", "phash_cluster")


def _present(value: object) -> bool:
    """True for a non-null, non-empty value (`None`, `NaN`, `""` are absent)."""
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    return str(value).strip() != ""


def _text(value: object) -> str | None:
    """A stripped string, or `None` when the value is absent."""
    return str(value).strip() if _present(value) else None


def _none(value: object) -> object:
    """Missing values as `None`, so the label helpers see a null rather than a NaN."""
    return None if value is None or pd.isna(value) else value


def _as_hash(value: object) -> int | None:
    """A stored perceptual hash (16 hex characters, or already an int) as an int."""
    if isinstance(value, str) and value.strip():
        return from_hex(value.strip())
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


class _UnionFind:
    """Union-find with path halving and union by rank."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _component_labels(n: int, pairs: list[tuple[int, int]]) -> list[int]:
    """Component ids for `n` rows, numbered by first appearance so they are deterministic."""
    uf = _UnionFind(n)
    for a, b in pairs:
        uf.union(a, b)
    labels: list[int] = []
    roots: dict[int, int] = {}
    for i in range(n):
        root = uf.find(i)
        labels.append(roots.setdefault(root, len(roots)))
    return labels


def _phash_pairs(corpus: pd.DataFrame, max_hamming: int) -> list[tuple[int, int]]:
    """Row pairs whose perceptual hashes are within `max_hamming`, compared per `card_id`.

    Only rows with a readable hash and a card are compared: without a `card_id` there is no
    claim that two photos show the same artwork, and the comparison is quadratic per card.
    """
    if "phash" not in corpus.columns or "card_id" not in corpus.columns:
        return []
    by_card: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, (card, phash) in enumerate(zip(corpus["card_id"].tolist(), corpus["phash"].tolist())):
        digest = _as_hash(phash)
        if digest is None or not _present(card):
            continue
        by_card[str(card)].append((i, digest))
    pairs: list[tuple[int, int]] = []
    for members in by_card.values():
        for a in range(len(members)):
            index_a, hash_a = members[a]
            for b in range(a + 1, len(members)):
                if hamming(hash_a, members[b][1]) <= max_hamming:
                    pairs.append((index_a, members[b][0]))
    return pairs


def physical_groups(corpus: pd.DataFrame, max_hamming: int = 6) -> pd.Series:
    """A physical-card group label per row of `corpus`, aligned with its index.

    Rows join when they share `item_group`, `sha256`, a non-null `psa_cert`, or -- within
    one `card_id` -- perceptual hashes within `max_hamming` bits. A row with none of those
    keys is its own group. The labels are sequential integers in order of first appearance.
    """
    n = len(corpus)
    pairs: list[tuple[int, int]] = []
    for key in GROUP_KEYS:
        if key not in corpus.columns:
            continue
        anchors: dict[str, int] = {}
        for i, value in enumerate(corpus[key].tolist()):
            if not _present(value):
                continue
            token = str(value)
            anchor = anchors.setdefault(token, i)
            if anchor != i:
                pairs.append((anchor, i))
    pairs.extend(_phash_pairs(corpus, max_hamming))
    return pd.Series(
        _component_labels(n, pairs), index=corpus.index, name="group", dtype="int64"
    )


def split_by_card(card_ids: list[str], k: int = 5, seed: int = 0) -> dict[str, int]:
    """Assign each card to one of `k` folds, as equally as possible.

    The unique cards are shuffled with `seed` and dealt round-robin, so fold sizes differ by
    at most one and the same ids and seed always give the same split. Raises `ValueError`
    when there are fewer than `k` cards, because a card cannot be in two folds.
    """
    cards = list(dict.fromkeys(str(card) for card in card_ids if _present(card)))
    if len(cards) < k:
        raise ValueError(
            f"by_card split needs at least {k} cards for {k} folds, got {len(cards)}"
        )
    order = cards[:]
    random.Random(seed).shuffle(order)
    return {card: position % k for position, card in enumerate(order)}


def _label_type(grader: str | None, raw_condition: str | None) -> str | None:
    """`psa_grade`, `other_grade`, `raw_condition`, or `None` when the row carries no label."""
    if grader is not None:
        return "psa_grade" if grader.upper() == "PSA" else "other_grade"
    if raw_condition is not None:
        return "raw_condition"
    return None


def build_labels(corpus: pd.DataFrame) -> pd.DataFrame:
    """One label record per row that carries a grade or a raw condition.

    A PSA grade is a point target, any other grader's grade is a label without a numeric
    target, and a raw condition maps to its trained-on band. The record keeps its provenance
    (`grade_source` and `label_source_rank`); `tile_name` stays null because these labels
    belong to the photo/card, not to one region. Human annotation columns are empty until
    the rubric labels exist.

    A row flagged `match_confidence == "mismatch"` (its title names another set) carries no
    label: the photo stays in the corpus and manifest, but its grade is not this card's.
    """
    has_rank = "label_source_rank" in corpus.columns
    has_confidence = "match_confidence" in corpus.columns
    rows: list[dict] = []
    for record in corpus.to_dict("records"):
        if has_confidence and record.get("match_confidence") == "mismatch":
            continue
        grader = _text(record.get("grader"))
        grade = _none(record.get("grade_raw"))
        raw_condition = _text(record.get("raw_condition"))
        label_type = _label_type(grader, raw_condition)
        if label_type is None:
            continue
        grade_source = _text(record.get("grade_source"))
        if has_rank and _present(record.get("label_source_rank")):
            source_rank = int(record["label_source_rank"])
        else:
            source_rank = label_rank(grade_source or "none")
        interval = target_interval(grader, grade, raw_condition)
        value_lo, value_hi = interval if interval is not None else (None, None)
        rows.append(
            {
                "photo_id": record.get("photo_id"),
                "item_group": _text(record.get("item_group")),
                "tile_name": None,
                "label_type": label_type,
                "value": float(grade) if grade is not None else None,
                "value_lo": value_lo,
                "value_hi": value_hi,
                "grade_source": grade_source,
                "label_source_rank": source_rank,
                "annotator": None,
                "labelled_at": pd.NaT,
                "seconds_spent": None,
                "triaged": False,
            }
        )
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def _photo_values(measured: pd.DataFrame, groups: pd.Series) -> pd.Series:
    """`groups` as a positional Series over `measured`, whatever index it arrived with."""
    values = pd.Series(groups).reset_index(drop=True)
    if len(values) != len(measured):
        raise ValueError(
            f"expected one group label per measured row ({len(measured)}), got {len(values)}"
        )
    return values


def _group_folds(
    measured: pd.DataFrame, groups: pd.Series, folds: dict[str, int]
) -> dict[int, int | None]:
    """Fold per group: the fold of its most frequent card (first seen wins a tie).

    A group that spans two `card_id`s (a listing whose title leaked another card, or two
    titles of one card) cannot be in both folds; it rides with the card that owns most of
    its rows. `run` lists those groups.
    """
    values = _photo_values(measured, groups)
    counts: dict[int, Counter] = defaultdict(Counter)
    for group, card in zip(values.tolist(), measured["card_id"].tolist()):
        if _present(card):
            counts[group][str(card)] += 1
    out: dict[int, int | None] = {}
    for group, card_counts in counts.items():
        card = max(card_counts, key=card_counts.get)  # Counter keeps insertion order
        out[group] = folds.get(card)
    return out


def _labels_for_manifest(labels: pd.DataFrame) -> pd.DataFrame:
    """The label block the manifest joins: one row per photo, best rank wins."""
    if labels.empty:
        return pd.DataFrame(
            {
                "photo_id": pd.Series(dtype=object),
                "label_lo": pd.Series(dtype=float),
                "label_hi": pd.Series(dtype=float),
                "label_source_rank": pd.Series(dtype=int),
            }
        )
    best = (
        labels.sort_values("label_source_rank", kind="stable")
        .drop_duplicates("photo_id", keep="last")
        .rename(columns={"value_lo": "label_lo", "value_hi": "label_hi"})
    )
    return best[["photo_id", "label_lo", "label_hi", "label_source_rank"]]


def build_manifest(
    measured: pd.DataFrame,
    scores: pd.DataFrame,
    labels: pd.DataFrame,
    groups: pd.Series,
    folds: dict[str, int],
    test_set_id: str = "sv01",
) -> pd.DataFrame:
    """One manifest row per (photo, tile): photo columns, tile columns, group, fold, labels.

    `groups` is the positional output of `physical_groups(measured)`; `folds` maps `card_id`
    to fold. A photo with no tiles contributes no row (there is nothing to train on), and a
    photo without a label keeps its rows with null `label_lo`/`label_hi` and rank 0. Rows
    whose `card_set_id` is not `test_set_id` are `train_only`: their fold is `<NA>` and they
    join the training side of every fold, never the test side.
    """
    measured = measured.reset_index(drop=True)
    scores = scores.reset_index(drop=True)

    photo_columns = [c for c in measured.columns if c not in TILE_WINS and c != "label_source_rank"]
    tile_columns = [
        c for c in scores.columns if c != "photo_id" and c not in photo_columns
    ]
    photo_frame = measured[photo_columns]
    tile_frame = scores[["photo_id", *tile_columns]]

    manifest = tile_frame.merge(photo_frame, on="photo_id", how="left", validate="many_to_one")

    values = _photo_values(measured, groups)
    group_by_photo = dict(zip(measured["photo_id"].tolist(), values.tolist()))
    group_folds = _group_folds(measured, groups, folds)

    photo_clusters = dict(
        zip(
            measured["photo_id"].tolist(),
            _component_labels(len(measured), _phash_pairs(measured, PHASH_MAX_HAMMING)),
        )
    )
    manifest["group"] = manifest["photo_id"].map(group_by_photo).astype("Int64")
    manifest["fold"] = pd.array(
        [group_folds.get(group) for group in manifest["group"]], dtype="Int64"
    )
    if "card_set_id" in manifest.columns:
        manifest["train_only"] = (
            manifest["card_set_id"].fillna(test_set_id).astype(str) != str(test_set_id)
        )
    else:
        manifest["train_only"] = False
    manifest.loc[manifest["train_only"], "fold"] = pd.NA
    manifest["phash_cluster"] = manifest["photo_id"].map(photo_clusters).astype("Int64")
    manifest = manifest.merge(
        _labels_for_manifest(labels), on="photo_id", how="left", validate="many_to_one"
    )
    manifest["label_source_rank"] = manifest["label_source_rank"].fillna(0).astype(int)

    order = [
        *photo_columns,
        *tile_columns,
        "group",
        "fold",
        "train_only",
        "phash_cluster",
        "label_lo",
        "label_hi",
        "label_source_rank",
    ]
    return manifest[order]


def find_leaks(manifest: pd.DataFrame) -> pd.DataFrame:
    """Every `group`, `sha256` or `phash_cluster` that appears in more than one fold.

    Returns `(kind, key, folds)` rows in key order; an empty frame means the split passes.
    Null keys (a photo without a hash) cannot leak and are skipped.
    """
    rows: list[dict] = []
    for kind in LEAK_KEYS:
        if kind not in manifest.columns:
            continue
        subset = manifest[[kind, "fold"]].dropna()
        for key, group in subset.groupby(kind, sort=False):
            folds = sorted({int(fold) for fold in group["fold"].tolist()})
            if len(folds) > 1:
                rows.append({"kind": kind, "key": key, "folds": folds})
    return pd.DataFrame(rows, columns=["kind", "key", "folds"])


def find_cross_set_leaks(manifest: pd.DataFrame, test_set_id: str) -> pd.DataFrame:
    """Keys that join a test-set row to a `train_only` row, plus mis-folded train rows.

    Returns `kind, key` rows for every `group`/`sha256`/`phash_cluster` spanning both sides,
    and a `fold` row for any `train_only` row carrying a fold number.
    """
    rows: list[dict] = []
    if "train_only" not in manifest.columns:
        return pd.DataFrame(rows, columns=["kind", "key"])
    train_only = manifest["train_only"].fillna(False).astype(bool)
    for kind in LEAK_KEYS:
        if kind not in manifest.columns:
            continue
        subset = manifest[[kind, "train_only"]].dropna(subset=[kind])
        for key, group in subset.groupby(kind, sort=False):
            flags = group["train_only"].fillna(False).astype(bool)
            if bool(flags.any()) and bool((~flags).any()):
                rows.append({"kind": kind, "key": key})
    if "fold" in manifest.columns:
        bad = manifest[train_only & manifest["fold"].notna()]
        if "photo_id" in bad.columns:
            for key in bad["photo_id"].tolist():
                rows.append({"kind": "fold", "key": key})
    return pd.DataFrame(rows, columns=["kind", "key"])


def always9_baseline(manifest: pd.DataFrame) -> dict:
    """The team bar: exact accuracy of always guessing 9 on the test-set physical groups.

    One row per physical group, a point label in (8, 9, 10), and a test-set fold. The
    coverage filter `train_grader` applies is deliberately left out, so this counts every
    group the grader could ever see.
    """
    grades = {8.0: 0, 9.0: 0, 10.0: 0}
    if manifest is None or len(manifest) == 0:
        return {"n": 0, "exact": None, "per_grade": grades}
    frame = manifest
    if "train_only" in frame.columns:
        frame = frame[~frame["train_only"].fillna(False).astype(bool)]
    if "fold" in frame.columns:
        frame = frame[frame["fold"].notna()]
    if "label_lo" not in frame.columns or "label_hi" not in frame.columns:
        return {"n": 0, "exact": None, "per_grade": grades}
    lo = pd.to_numeric(frame["label_lo"], errors="coerce")
    hi = pd.to_numeric(frame["label_hi"], errors="coerce")
    point = frame[(lo == hi) & lo.isin(list(grades))].copy()
    if point.empty:
        return {"n": 0, "exact": None, "per_grade": grades}
    point["grade"] = pd.to_numeric(point["label_lo"], errors="coerce")
    if "group" in point.columns:
        point = point.drop_duplicates("group")
    values = point["grade"].tolist()
    for grade in values:
        grades[float(grade)] = grades.get(float(grade), 0) + 1
    return {
        "n": len(values),
        "exact": float(sum(1 for g in values if g == 9.0)) / len(values),
        "per_grade": grades,
    }


def _multi_card_groups(measured: pd.DataFrame, groups: pd.Series) -> list[tuple[int, list[str]]]:
    """Groups whose rows name more than one `card_id`."""
    frame = pd.DataFrame(
        {
            "group": _photo_values(measured, groups).to_numpy(),
            "card_id": measured["card_id"].to_numpy(),
        }
    )
    out: list[tuple[int, list[str]]] = []
    for group, cards in frame.dropna(subset=["group"]).groupby("group", sort=True):
        present = sorted({str(card) for card in cards["card_id"].dropna().tolist()})
        if len(present) > 1:
            out.append((int(group), present))
    return out


def run(
    settings: Settings,
    drop_cross_set_duplicates: bool = False,
    drop_fold_leak_rows: bool = False,
) -> dict[str, Path]:
    """Build the dataset from `measured.parquet` and `scores.parquet`.

    Physical groups, a five-fold `by_card` split, the label records and the (photo, tile)
    manifest are written under `dataset/`; a split that leaks raises instead of writing a
    dishonest manifest. Returns the three output paths keyed `manifest`, `labels`, `splits`.

    `drop_cross_set_duplicates` opts in to excluding the `train_only` side of a physical
    group that also holds a test photo -- the one cross-set leak exclusion can resolve
    without touching the evaluation. Same-photo (`sha256`/`phash_cluster`) leaks and a
    `train_only` row carrying a fold still raise: those are bugs, not duplicates.

    `drop_fold_leak_rows` opts in to excluding the fold-carrying rows of a `group` or
    `phash_cluster` that straddles two frozen folds, because a `by_card` split cannot be
    re-cut. A `train_only` row has no fold and is never dropped by it, and a shared
    `sha256` (the same photo twice) still raises.
    """
    measured = pd.read_parquet(settings.measured_path)
    scores = pd.read_parquet(settings.scores_path)
    test_set_id = str(settings.test_set_id)

    groups = physical_groups(measured, settings.phash_max_hamming)
    folds = _folds_for_test_cards(measured, settings, test_set_id)
    labels = build_labels(measured)
    manifest = build_manifest(
        measured, scores, labels, groups, folds, test_set_id=test_set_id
    )

    cross = find_cross_set_leaks(manifest, test_set_id)
    if not cross.empty and drop_cross_set_duplicates:
        # Only ``group`` leaks are resolvable by exclusion. A shared ``sha256``/``phash_cluster`` means the
        # same photo and a ``train_only`` row carrying a fold is an assignment bug: both must still raise.
        hard = cross[~cross["kind"].eq("group")]
        if hard.empty:
            shared = set(cross.loc[cross["kind"].eq("group"), "key"])
            drop = manifest["train_only"].fillna(False).astype(bool) & manifest["group"].isin(shared)
            print(f"dataset: dropped {int(drop.sum())} train-only photos sharing a group with a test photo")
            manifest = manifest[~drop].reset_index(drop=True)
            cross = find_cross_set_leaks(manifest, test_set_id)
    if not cross.empty:
        raise ValueError(
            "dataset: test and train-only rows share a key:\n"
            + cross.to_string(index=False)
        )

    leaks = find_leaks(manifest)
    if not leaks.empty and drop_fold_leak_rows:
        # A frozen by_card split cannot be re-cut, so a photo whose near-duplicate sits in another fold is
        # excluded from the manifest instead of being scored across folds. A shared ``sha256`` is the same
        # photo twice: that must still raise, it is a data bug rather than a clustering consequence.
        if not (leaks["kind"] == "sha256").any():
            drop = pd.Series(False, index=manifest.index)
            for kind in ("group", "phash_cluster"):
                keys = set(leaks.loc[leaks["kind"] == kind, "key"])
                if keys:
                    drop |= manifest[kind].isin(keys) & manifest["fold"].notna()
            print(f"dataset: dropped {int(drop.sum())} rows whose near-duplicates sit in another fold")
            manifest = manifest[~drop].reset_index(drop=True)
            leaks = find_leaks(manifest)
    if not leaks.empty:
        raise ValueError(f"dataset: split leaks across folds:\n{leaks.to_string(index=False)}")

    for group, cards in _multi_card_groups(measured, groups):
        print(f"dataset: group {group} spans cards {', '.join(cards)}")

    dataset_dir = settings.dataset_dir
    paths = {
        "manifest": settings.guard_write(dataset_dir / "manifest.parquet"),
        "labels": settings.guard_write(dataset_dir / "labels.parquet"),
        "splits": settings.guard_write(dataset_dir / "splits.json"),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    manifest.to_parquet(paths["manifest"], index=False)
    labels.to_parquet(paths["labels"], index=False)
    by_card = {card: folds[card] for card in sorted(folds)}
    paths["splits"].write_text(json.dumps({"by_card": by_card}))
    frozen = settings.guard_write(settings.frozen_splits_path)
    frozen.parent.mkdir(parents=True, exist_ok=True)
    if not frozen.exists():
        frozen.write_text(json.dumps({"by_card": by_card}))
    return paths


def _test_set_cards(measured: pd.DataFrame, test_set_id: str) -> list[str]:
    """The test set's card ids, in first-seen order (all cards when no ``card_set_id``)."""
    if "card_set_id" in measured.columns:
        mine = measured["card_set_id"].fillna(test_set_id).astype(str) == str(test_set_id)
        rows = measured[mine]
    else:
        rows = measured
    return [
        str(card) for card in rows["card_id"].tolist() if _present(card)
    ]


def _folds_for_test_cards(
    measured: pd.DataFrame, settings: Settings, test_set_id: str
) -> dict[str, int]:
    """The frozen fold map, or a fresh ``split_by_card`` written to ``splits_frozen.json``.

    The frozen map wins so re-processing (which reorders rows) cannot silently change the
    sv01 folds. A test-set card the frozen map does not know raises, naming the card.
    """
    cards = list(dict.fromkeys(_test_set_cards(measured, test_set_id)))
    path = settings.frozen_splits_path
    if path.exists():
        by_card = {
            str(card): int(fold)
            for card, fold in json.loads(path.read_text())["by_card"].items()
        }
        missing = [card for card in cards if card not in by_card]
        if missing:
            raise ValueError(
                "dataset: test-set card missing from the frozen split: "
                + ", ".join(missing[:10])
                + (" ..." if len(missing) > 10 else "")
            )
        return by_card
    folds = split_by_card(cards, k=5, seed=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"by_card": {card: folds[card] for card in sorted(folds)}}))
    return folds
