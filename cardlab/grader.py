"""Task 11: the 8 / 9 / 10 grader, its variants, and the keep rule.

One physical-card group is one training row: the slice 1 measurement features
(``scorer.listing_features``) and, for the network variants, the leak-free probe
outputs ``nn_p10`` / ``nn_grade`` taken from the same best-view rows the measurement
features come from. Three variants are compared on held-out cards -- ``measure``
(slice 1 features alone) and ``measure+<encoder>`` for each encoder -- and a network
variant is kept only when its held-out balanced accuracy clears ``measure`` by
``grader_keep_margin``.

The leak rule is ``nested_outputs``: variant ``measure+<m>`` scores fold ``f`` with
``nn[m][f]`` (probe outputs produced by probes that never saw fold ``f``) and the
saved refit with ``nn[m]["final"]``. ``nn[m][k]`` is a frame with the probe columns
(``nn_p8``, ``nn_p9``, ``nn_p10``, ``nn_grade``) aligned to the manifest's rows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cardlab.centering_listing import listing_centering
from cardlab.config import Settings
from cardlab.probe import ProbeSet
from cardlab.regions import REGION_NAMES, SharpnessRefs, build_sharpness_refs
from cardlab.scorer import (
    FEATURE_COLUMNS,
    Prediction,
    _abs_dev,
    _json_safe,
    coverage,
    listing_features,
)

#: the grades the grader distinguishes (verbatim from the spec).
GRADES = (8.0, 9.0, 10.0)

#: the probe columns a network variant consumes, per side and region.
_NN_COLS = ("nn_p10", "nn_grade")
NN_COLUMNS = [
    f"{side}__{region}__{c}"
    for side in ("front", "back")
    for region in REGION_NAMES
    for c in _NN_COLS
]

_HOLDERS = ("none", "sleeve", "toploader", "slab")
_SIDES = ("front", "back")

#: the extra measurement columns ``"align"`` centering mode adds: the back side's deviations.
CENTERING_EXTRA = ["back_centering_lr_dev", "back_centering_tb_dev"]
#: every measurement column a grader row can carry (``"edge"`` mode fills the extra ones with NaN).
MEASURE_COLUMNS = FEATURE_COLUMNS + CENTERING_EXTRA
#: where ``centering_*_dev`` comes from: slice 1's border edge, or artwork alignment.
_CENTERING_MODES = ("edge", "align")


def _check_centering(centering: str) -> None:
    if centering not in _CENTERING_MODES:
        raise ValueError(
            f"cardlab.grader: unknown centering mode {centering!r}; use 'edge' or 'align'"
        )


def _back_centering(tiles: pd.DataFrame, centering: str) -> dict[str, float]:
    """``CENTERING_EXTRA`` for one group: the back side in ``"align"`` mode, NaN otherwise."""
    if centering != "align":
        return {c: float("nan") for c in CENTERING_EXTRA}
    aligned = listing_centering(tiles)
    return {
        "back_centering_lr_dev": _abs_dev(aligned["back_lr"]),
        "back_centering_tb_dev": _abs_dev(aligned["back_tb"]),
    }


def _utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _num(value: object) -> float:
    """A missing value as NaN, anything else as a float."""
    if value is None or pd.isna(value):
        return float("nan")
    return float(value)


def _is_back(tiles: pd.DataFrame) -> pd.Series:
    if "is_back" not in tiles.columns:
        return pd.Series(False, index=tiles.index)
    return tiles["is_back"].fillna(False).astype(bool)


def _gradable(tiles: pd.DataFrame) -> pd.Series:
    if "gradable" not in tiles.columns:
        return pd.Series(True, index=tiles.index)
    return tiles["gradable"].fillna(False).astype(bool)


def _best_view_positions(tiles: pd.DataFrame) -> dict[tuple[str, str], object]:
    """``(side, region)`` -> the row index of the sharpest gradable view (or None).

    The same selection ``listing_features`` makes for the measurement features, so the
    network columns are read from the exact rows that supplied the measurements.
    """
    back = _is_back(tiles)
    gradable = _gradable(tiles)
    names = (
        tiles["tile_name"]
        if "tile_name" in tiles.columns
        else pd.Series([None] * len(tiles), index=tiles.index)
    )
    positions: dict[tuple[str, str], object] = {}
    for side in _SIDES:
        side_mask = back if side == "back" else ~back
        for region in REGION_NAMES:
            subset = tiles.loc[side_mask & (names == region) & gradable]
            positions[(side, region)] = (
                None if subset.empty else subset["sharpness"].idxmax()
            )
    return positions


def grader_features(tiles: pd.DataFrame, with_nn: bool, centering: str = "edge") -> dict[str, float]:
    """One feature vector for one group: ``listing_features`` plus, when asked, ``NN_COLUMNS``.

    ``centering`` is passed through to ``listing_features``; ``"align"`` also fills
    ``CENTERING_EXTRA`` (the back side's deviations) and ``"edge"`` leaves them NaN.
    The network columns come from the same best-view rows that supplied each region's
    measurements (``nan`` where a region has no gradable view or no network value).
    """
    features = listing_features(tiles, centering=centering)
    features.update(_back_centering(tiles, centering))
    if not with_nn:
        return features
    positions = _best_view_positions(tiles)
    for side in _SIDES:
        for region in REGION_NAMES:
            pos = positions[(side, region)]
            for c in _NN_COLS:
                value = (
                    tiles.loc[pos, c] if (pos is not None and c in tiles.columns) else None
                )
                features[f"{side}__{region}__{c}"] = _num(value)
    return features


def exact_metrics(y_true, y_pred) -> dict:
    """Held-out accuracy on a few axes; all-``nan`` and an empty ``confusion`` for empty input.

    * ``exact`` -- share of predictions rounded to the nearest grade that match the truth;
    * ``balanced`` -- the mean recall over the grades present in ``y_true``;
    * ``within_one`` -- share within one grade of the truth;
    * ``ten_vs_not`` -- accuracy of "is it a 10";
    * ``confusion`` -- ``{"<true>→<pred>": count}``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {
            "exact": float("nan"),
            "balanced": float("nan"),
            "within_one": float("nan"),
            "ten_vs_not": float("nan"),
            "confusion": {},
        }
    pred = np.round(y_pred)
    exact = float(np.mean(pred == y_true))
    within_one = float(np.mean(np.abs(pred - y_true) <= 1.0))
    ten_vs_not = float(np.mean((y_true == 10.0) == (pred == 10.0)))
    recalls = [float(np.mean(pred[y_true == grade] == grade)) for grade in np.unique(y_true)]
    balanced = float(np.mean(recalls)) if recalls else float("nan")
    confusion: dict[str, int] = {}
    for t, p in zip(y_true, pred):
        key = f"{int(t)}→{int(p)}"
        confusion[key] = confusion.get(key, 0) + 1
    return {
        "exact": exact,
        "balanced": balanced,
        "within_one": within_one,
        "ten_vs_not": ten_vs_not,
        "confusion": confusion,
    }


def _best_point_label(rows: pd.DataFrame) -> float | None:
    """The group's best-provenance PSA point label in ``GRADES``, or ``None``."""
    sub = rows[rows["label_lo"].notna()]
    if sub.empty:
        return None
    best = sub.sort_values("label_source_rank", kind="stable").iloc[-1]
    lo = _num(best.get("label_lo"))
    hi = _num(best.get("label_hi"))
    if np.isnan(lo) or lo != hi or lo not in GRADES:
        return None
    return lo


def _holder_from_features(features: dict) -> str | None:
    for name in _HOLDERS:
        if features.get(f"holder_{name}") == 1.0:
            return name
    return None


def _mode(values: np.ndarray) -> float:
    return float(pd.Series(values).mode().iloc[0])


def _candidates() -> dict[str, object]:
    return {
        "hgb": lambda: HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.05, class_weight="balanced"
        ),
        "logreg": lambda: make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
    }


def _fit_active(factory, X_train: pd.DataFrame, y_train, X_test: pd.DataFrame):
    """Fit on the columns that have at least one observed value in this training set."""
    active = [c for c in X_train.columns if X_train[c].notna().any()]
    model = factory()
    model.fit(X_train[active], y_train)
    return model.predict(X_test[active]), active


def _by_holder_metrics(y_true, y_pred, holders) -> dict:
    """``exact_metrics`` split by whether the best front photo is in a slab, plus each ``n``."""
    out: dict[str, dict] = {}
    slab = np.array([h == "slab" for h in holders], dtype=bool)
    for bucket, mask in (("slab", slab), ("other", ~slab)):
        metrics = exact_metrics(y_true[mask], y_pred[mask])
        metrics["n"] = int(mask.sum())
        out[bucket] = metrics
    return out


@dataclass
class GraderBundle:
    model: object
    variant: str
    model_name: str
    feature_columns: list[str]
    probes: ProbeSet | None
    embed_model: str | None
    sharpness_refs: SharpnessRefs
    trained_range: tuple[float, float]
    classes: list[float]
    metrics: dict
    version: str
    centering: str = "edge"
    #: the chosen variant's per-group held-out predictions (``group, pred``), filled
    #: by :func:`train_grader` so ``gn_eval.compare_shipped`` can join to them. Not
    #: persisted: ``load`` leaves it ``None`` and the saved bundle is unchanged.
    heldout: pd.DataFrame | None = None

    def predict(self, features: dict) -> Prediction:
        ok, reason = coverage(features)
        if not ok:
            return Prediction(None, None, False, reason)

        row = pd.DataFrame([{c: features.get(c, float("nan")) for c in self.feature_columns}])
        proba = self.model.predict_proba(row)[0]
        classes = np.asarray(self.model.classes_, dtype=float)

        probs: dict[str, float] = {}
        for grade in GRADES:
            key = f"p{int(grade)}"
            index = np.where(classes == grade)[0]
            probs[key] = float(proba[index[0]]) if index.size else 0.0

        lo, hi = self.trained_range
        expected = sum(grade * probs[f"p{int(grade)}"] for grade in GRADES)
        expected = float(min(max(expected, lo), hi))
        score = round(expected, 1)

        order = sorted(GRADES, key=lambda g: probs[f"p{int(g)}"], reverse=True)
        chosen: list[float] = []
        total = 0.0
        for grade in order:
            chosen.append(grade)
            total += probs[f"p{int(grade)}"]
            if total >= 0.8:
                break
        interval = (min(chosen), max(chosen))
        return Prediction(score, interval, True, None, probs)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, directory / "model.joblib")
        if self.probes is not None:
            self.probes.save(directory / "probes")
        refs = {
            "version": self.version,
            "variant": self.variant,
            "model_name": self.model_name,
            "feature_columns": self.feature_columns,
            "embed_model": self.embed_model,
            "trained_range": list(self.trained_range),
            "classes": list(self.classes),
            "sharpness_refs": json.loads(self.sharpness_refs.to_json()),
            "centering": self.centering,
        }
        (directory / "refs.json").write_text(json.dumps(refs))
        (directory / "metrics.json").write_text(json.dumps(_json_safe(self.metrics)))

    @classmethod
    def load(cls, directory: Path) -> "GraderBundle":
        directory = Path(directory)
        model = joblib.load(directory / "model.joblib")
        refs = json.loads((directory / "refs.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        probes = ProbeSet.load(directory / "probes") if (directory / "probes" / "probes.joblib").exists() else None
        return cls(
            model=model,
            variant=refs["variant"],
            model_name=refs["model_name"],
            feature_columns=refs["feature_columns"],
            probes=probes,
            embed_model=refs["embed_model"],
            sharpness_refs=SharpnessRefs.from_json(json.dumps(refs["sharpness_refs"])),
            trained_range=tuple(refs["trained_range"]),
            classes=refs["classes"],
            metrics=metrics,
            version=refs["version"],
            centering=refs.get("centering", "edge"),
        )


def train_grader(
    manifest: pd.DataFrame,
    settings: Settings,
    nn: dict[str, dict] | None = None,
    probes: dict[str, ProbeSet] | None = None,
    centering: str = "edge",
) -> GraderBundle:
    """Train the grader on one row per physical-card group, chosen by held-out balanced accuracy.

    ``nn`` maps an encoder name (``"dinov3"``, ``"siglip"``) to a ``nested_outputs``-style
    dict keyed by fold id and ``"final"``; each frame is aligned to ``manifest``'s rows.
    ``centering`` picks where ``centering_*_dev`` comes from (``"edge"``: slice 1's border
    measurement, ``"align"``: artwork alignment, which also fills ``CENTERING_EXTRA``);
    the choice is carried in ``GraderBundle.centering`` and saved with the bundle.
    """
    _check_centering(centering)
    manifest = manifest.reset_index(drop=True)
    nn = nn or {}

    records: list[dict] = []
    for group, rows in manifest.groupby("group", sort=False, dropna=True):
        label = _best_point_label(rows)
        if label is None:
            continue
        fold_values = rows["fold"].dropna()
        if fold_values.empty:
            continue
        features = listing_features(rows, centering=centering)
        features.update(_back_centering(rows, centering))
        ok, _ = coverage(features)
        if not ok:
            continue
        records.append({
            "group": group,
            "positions": _best_view_positions(rows),
            "features": features,
            "grade": label,
            "fold": int(fold_values.iloc[0]),
            "holder": _holder_from_features(features),
        })

    if not records:
        raise ValueError(
            "grader.train_grader: the manifest has no 8/9/10 point-labelled, gradable rows to train on"
        )

    grades = np.array([r["grade"] for r in records], dtype=float)
    folds = np.array([r["fold"] for r in records], dtype=int)
    holders = [r["holder"] for r in records]

    pre_counts = {g: int((grades == g).sum()) for g in GRADES}
    short_grades = [g for g in GRADES if pre_counts[g] < settings.grader_min_per_grade]
    if short_grades:
        keep = np.isin(grades, (9.0, 10.0))
        records = [r for r, k in zip(records, keep) if k]
        grades = grades[keep]
        folds = folds[keep]
        holders = [h for h, k in zip(holders, keep) if k]
        trained_range = (9.0, 10.0)
    else:
        trained_range = (8.0, 10.0)

    if not records:
        raise ValueError("grader.train_grader: nothing left to train after the 9-vs-10 fallback")
    if len(np.unique(grades)) < 2:
        raise ValueError("grader.train_grader: fewer than two grades remain to train on")

    classes = sorted({float(g) for g in np.unique(grades)})
    n_per_grade = {g: int((grades == g).sum()) for g in GRADES}

    X_measure = pd.DataFrame([r["features"] for r in records], columns=MEASURE_COLUMNS)

    def _nn_matrix(encoder: str, key) -> pd.DataFrame:
        frames = nn[encoder]
        if key not in frames:
            shown = int(key) if isinstance(key, (int, np.integer)) else key
            raise KeyError(
                f"grader.train_grader: nn[{encoder!r}] is missing the {shown!r} frame: "
                f"fold {shown!r} produced no embeddings for encoder {encoder!r}"
            )
        frame = frames[key]
        rows: list[dict] = []
        for r in records:
            row: dict[str, float] = {}
            for side in _SIDES:
                for region in REGION_NAMES:
                    pos = r["positions"][(side, region)]
                    for c in _NN_COLS:
                        row[f"{side}__{region}__{c}"] = (
                            _num(frame[c].iloc[pos]) if pos is not None else float("nan")
                        )
            rows.append(row)
        return pd.DataFrame(rows, columns=NN_COLUMNS)

    def _x_for(variant: str, key) -> pd.DataFrame:
        if variant == "measure":
            return X_measure
        encoder = variant[len("measure+"):]
        return pd.concat([X_measure, _nn_matrix(encoder, key)], axis=1)

    variant_names = ["measure"] + [f"measure+{name}" for name in nn]
    candidates = _candidates()

    def _out_of_fold(variant: str, factory) -> np.ndarray:
        oof = np.full(len(records), np.nan)
        for fold in np.unique(folds):
            train_mask = folds != fold
            test_mask = folds == fold
            key = fold if variant != "measure" else None
            X = _x_for(variant, key)
            pred, _ = _fit_active(
                factory, X.iloc[train_mask], grades[train_mask], X.iloc[test_mask]
            )
            oof[test_mask] = pred
        return oof

    variant_metrics: dict[str, dict] = {}
    final_models: dict[str, object] = {}
    active_columns: dict[str, list[str]] = {}
    variant_oof: dict[str, np.ndarray] = {}

    for variant in variant_names:
        best_name: str | None = None
        best_balanced = -np.inf
        best_oof: np.ndarray | None = None
        for name, factory in candidates.items():
            oof = _out_of_fold(variant, factory)
            balanced = exact_metrics(grades, oof)["balanced"]
            if best_oof is None or balanced > best_balanced:
                best_name, best_balanced, best_oof = name, balanced, oof

        key = "final" if variant != "measure" else None
        X = _x_for(variant, key)
        active = [c for c in X.columns if X[c].notna().any()]
        model = candidates[best_name]()
        model.fit(X[active], grades)
        seen = float(np.mean(np.round(model.predict(X[active])) == grades))

        metrics = exact_metrics(grades, best_oof)
        metrics["seen"] = seen
        metrics["baseline"] = _mode(grades)
        metrics["chosen"] = best_name
        metrics["n_per_grade"] = n_per_grade
        metrics["by_holder"] = _by_holder_metrics(grades, best_oof, holders)
        variant_metrics[variant] = metrics
        final_models[variant] = model
        active_columns[variant] = active
        variant_oof[variant] = best_oof

    network_variants = [v for v in variant_names if v != "measure"]
    chosen = "measure"
    if network_variants:
        best_network = max(network_variants, key=lambda v: variant_metrics[v]["balanced"])
        if (
            variant_metrics[best_network]["balanced"]
            >= variant_metrics["measure"]["balanced"] + settings.grader_keep_margin
        ):
            chosen = best_network

    suffix = chosen[len("measure+"):] if chosen.startswith("measure+") else None
    embed_model = None
    if suffix == "dinov3":
        embed_model = settings.embed_model
    elif suffix == "siglip":
        embed_model = settings.embed_compare_model
    probe_set = probes.get(suffix) if (probes is not None and suffix) else None

    refs_path = settings.sharpness_refs_path
    sharpness_refs = (
        SharpnessRefs.from_json(refs_path.read_text())
        if refs_path.exists()
        else build_sharpness_refs(manifest, _utc_date())
    )

    metrics = {
        "variants": variant_metrics,
        "short_grades": short_grades,
    }

    heldout = pd.DataFrame(
        {"group": [record["group"] for record in records], "pred": variant_oof[chosen]}
    )

    return GraderBundle(
        model=final_models[chosen],
        variant=chosen,
        model_name=variant_metrics[chosen]["chosen"],
        feature_columns=active_columns[chosen],
        probes=probe_set,
        embed_model=embed_model,
        sharpness_refs=sharpness_refs,
        trained_range=trained_range,
        classes=classes,
        metrics=metrics,
        version=_utc_date(),
        centering=centering,
        heldout=heldout,
    )
