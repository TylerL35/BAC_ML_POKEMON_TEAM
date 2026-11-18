"""Stage 7 scorer: listing features, training, and the saved bundle.

One listing has several photos. For each side (front/back) and each of the nine
regions the scorer uses the **best gradable view** across the listing's photos: the
sharpest gradable tile of that region. A region with no gradable view becomes a
missing value, and both candidate models accept missing values.

The target is the PSA 1-10 scale. Point labels (``label_lo == label_hi``) are exact
grades; range labels (raw condition, ``label_lo < label_hi``) are trained with the
two-pass method: first fit on point labels plus range midpoints, then refit with each
range label replaced by the first model's prediction clipped into its range.

Nothing that identifies the card is an input: ``FEATURE_COLUMNS`` contains only
per-region measurements and listing-level quality numbers (``card_id``, rarity and
``identity_score`` never appear).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cardlab.centering_listing import listing_centering
from cardlab.config import Settings
from cardlab.regions import REGION_NAMES, SharpnessRefs, build_sharpness_refs

REGION_FEATURES = [
    "anomaly_border", "anomaly_silhouette", "whitening_frac",
    "outline_dev_mm", "sharpness", "glare_frac",
]

_SIDES = ("front", "back")
#: where ``centering_*_dev`` comes from: slice 1's border edge, or artwork alignment.
_CENTERING_MODES = ("edge", "align")
_CORNERS = ("corner_tl", "corner_tr", "corner_bl", "corner_br")
_EDGES = ("edge_t", "edge_l", "edge_r", "edge_b")
_HOLDERS = ("none", "sleeve", "toploader", "slab")

FEATURE_COLUMNS = [
    f"{side}__{region}__{feat}"
    for side in _SIDES
    for region in REGION_NAMES
    for feat in REGION_FEATURES
] + [
    "centering_lr_dev", "centering_tb_dev", "px_per_mm", "n_gradable",
    "holder_none", "holder_sleeve", "holder_toploader", "holder_slab",
]


def _utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _num(value: object) -> float:
    """A missing value as NaN, anything else as a float."""
    if value is None or pd.isna(value):
        return float("nan")
    return float(value)


def _json_safe(value: object) -> object:
    """Non-finite floats to ``None`` so the saved JSON is valid (NaN is not JSON)."""
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(val) for val in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _is_back_series(tiles: pd.DataFrame) -> pd.Series:
    if "is_back" not in tiles.columns:
        return pd.Series(False, index=tiles.index)
    return tiles["is_back"].fillna(False).astype(bool)


def _gradable_series(tiles: pd.DataFrame) -> pd.Series:
    if "gradable" not in tiles.columns:
        return pd.Series(True, index=tiles.index)
    return tiles["gradable"].fillna(False).astype(bool)


def _measurable_series(tiles: pd.DataFrame) -> pd.Series:
    if "centering_measurable" not in tiles.columns:
        return pd.Series(False, index=tiles.index)
    return tiles["centering_measurable"].fillna(False).astype(bool)


def _holder_str(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _abs_dev(value: object) -> float:
    v = _num(value)
    return abs(v - 0.5) if not np.isnan(v) else float("nan")


def _gradable_regions(features: dict, side: str) -> int:
    """How many of the nine regions are gradable (non-NaN sharpness) on one side."""
    return sum(
        1 for region in REGION_NAMES
        if not np.isnan(features.get(f"{side}__{region}__sharpness", float("nan")))
    )


def listing_features(tiles: pd.DataFrame, centering: str = "edge") -> dict[str, float]:
    """One feature vector for the manifest rows of a single listing.

    Per side and region, the sharpest gradable tile supplies the six region
    features; a region with no gradable view is all-NaN. ``centering_*_dev`` and
    ``px_per_mm`` come from the sharpest front photo with measurable centering
    (NaN when no front photo has measurable centering); ``holder_*`` comes from
    that same photo when it exists, else from the sharpest front photo so the
    holder is never silently dropped.

    ``centering`` picks where the two front centering deviations come from:
    ``"edge"`` (default) is slice 1's border measurement and is byte-for-byte the
    slice 1 output; ``"align"`` uses the photo
    ``centering_listing.listing_centering`` picks (highest alignment confidence).
    Every other feature is identical in both modes, and any other mode raises
    ``ValueError``.
    """
    if centering not in _CENTERING_MODES:
        raise ValueError(
            f"cardlab.scorer.listing_features: unknown centering mode {centering!r}; "
            "use 'edge' or 'align'"
        )
    features: dict[str, float] = {c: float("nan") for c in FEATURE_COLUMNS}

    back = _is_back_series(tiles)
    gradable = _gradable_series(tiles)
    tile_names = tiles["tile_name"] if "tile_name" in tiles.columns else pd.Series([None] * len(tiles), index=tiles.index)

    for side in _SIDES:
        side_mask = back if side == "back" else ~back
        for region in REGION_NAMES:
            selection = side_mask & (tile_names == region) & gradable
            subset = tiles.loc[selection]
            if subset.empty:
                continue
            row = subset.loc[subset["sharpness"].idxmax()]
            for feat in REGION_FEATURES:
                features[f"{side}__{region}__{feat}"] = _num(row.get(feat))

    front = tiles.loc[~back]
    if not front.empty:
        measurable = _measurable_series(front)
        centering_rows = front.loc[measurable]
        use_centering = not centering_rows.empty
        candidates = centering_rows if use_centering else front
        if "photo_id" in candidates.columns:
            sharpest_photo = candidates.groupby("photo_id")["sharpness"].max().idxmax()
            rep = candidates.loc[candidates["photo_id"] == sharpest_photo].iloc[0]
        else:
            rep = candidates.loc[candidates["sharpness"].idxmax()]
        if use_centering:
            features["centering_lr_dev"] = _abs_dev(rep.get("centering_lr"))
            features["centering_tb_dev"] = _abs_dev(rep.get("centering_tb"))
        features["px_per_mm"] = _num(rep.get("px_per_mm"))
        holder = _holder_str(rep.get("holder"))
        for name in _HOLDERS:
            features[f"holder_{name}"] = 1.0 if holder == name else 0.0

    if centering == "align":
        aligned = listing_centering(tiles)
        features["centering_lr_dev"] = _abs_dev(aligned["front_lr"])
        features["centering_tb_dev"] = _abs_dev(aligned["front_tb"])

    features["n_gradable"] = float(max(
        _gradable_regions(features, "front"),
        _gradable_regions(features, "back"),
    ))
    return features


def coverage(features: dict) -> tuple[bool, str | None]:
    """Whether enough of the card is gradable to say a number.

    A region counts as gradable when its ``sharpness`` feature is not NaN; at
    least two corners and two edges must be gradable on one side. Otherwise the
    reason reports the gradable-region count on the better side.
    """
    best = 0
    for side in _SIDES:
        corners = sum(
            1 for region in _CORNERS
            if not np.isnan(features.get(f"{side}__{region}__sharpness", float("nan")))
        )
        edges = sum(
            1 for region in _EDGES
            if not np.isnan(features.get(f"{side}__{region}__sharpness", float("nan")))
        )
        best = max(best, _gradable_regions(features, side))
        if corners >= 2 and edges >= 2:
            return True, None
    return False, f"{best} of 9 regions gradable"


@dataclass
class Prediction:
    score: float | None
    interval: tuple[float, float] | None
    can_tell: bool
    reason: str | None
    probs: dict[str, float] | None = None


def _round_half(value: float) -> float:
    return float(round(value * 2.0) / 2.0)


@dataclass
class ScorerBundle:
    model: object
    model_name: str
    feature_columns: list[str]
    model_features: list[str]
    sharpness_refs: SharpnessRefs
    trained_range: tuple[float, float]
    label_basis: list[int]
    residual_q80: float
    metrics: dict
    version: str

    def predict(self, features: dict) -> Prediction:
        ok, reason = coverage(features)
        if not ok:
            return Prediction(None, None, False, reason)

        row = pd.DataFrame([{c: features.get(c, float("nan")) for c in self.model_features}])
        raw = float(self.model.predict(row)[0])

        lo, hi = self.trained_range
        score = float(min(max(raw, lo), hi))
        score = round(score, 1)
        low = _round_half(min(max(score - self.residual_q80, lo), hi))
        high = _round_half(min(max(score + self.residual_q80, lo), hi))
        return Prediction(score, (low, high), True, None)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, directory / "model.joblib")
        refs = {
            "version": self.version,
            "model_name": self.model_name,
            "feature_columns": self.feature_columns,
            "model_features": self.model_features,
            "trained_range": list(self.trained_range),
            "label_basis": self.label_basis,
            "residual_q80": self.residual_q80,
            "sharpness_refs": json.loads(self.sharpness_refs.to_json()),
        }
        (directory / "refs.json").write_text(json.dumps(refs))
        (directory / "metrics.json").write_text(json.dumps(_json_safe(self.metrics)))

    @classmethod
    def load(cls, directory: Path) -> "ScorerBundle":
        directory = Path(directory)
        model = joblib.load(directory / "model.joblib")
        refs = json.loads((directory / "refs.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        return cls(
            model=model,
            model_name=refs["model_name"],
            feature_columns=refs["feature_columns"],
            model_features=refs["model_features"],
            sharpness_refs=SharpnessRefs.from_json(json.dumps(refs["sharpness_refs"])),
            trained_range=tuple(refs["trained_range"]),
            label_basis=refs["label_basis"],
            residual_q80=refs["residual_q80"],
            metrics=metrics,
            version=refs["version"],
        )


def _best_label(rows: pd.DataFrame) -> tuple[float, float, int] | None:
    """The best-provenance label of a group, or None when it has no label."""
    sub = rows[rows["label_lo"].notna()]
    if sub.empty:
        return None
    best = sub.sort_values("label_source_rank", kind="stable").iloc[-1]
    return float(best["label_lo"]), float(best["label_hi"]), int(best["label_source_rank"])


def _holder_from_features(features: dict) -> str | None:
    for name in _HOLDERS:
        if features.get(f"holder_{name}") == 1.0:
            return name
    return None


def _two_pass_fit(factory, X: pd.DataFrame, y_lo, y_hi, is_range):
    """Fit one candidate with the two-pass range-label method (clarification 7)."""
    t1 = np.where(is_range, (y_lo + y_hi) / 2.0, y_lo)
    model = factory()
    model.fit(X, t1)
    t2 = y_lo.copy()
    if is_range.any():
        predicted = model.predict(X.iloc[is_range])
        t2[is_range] = np.clip(predicted, y_lo[is_range], y_hi[is_range])
    model = factory()
    model.fit(X, t2)
    return model


def _fit_candidate(factory, X: pd.DataFrame, y_lo, y_hi, is_range):
    """Fit on the columns that have at least one observed value in this training set."""
    active = [c for c in X.columns if X[c].notna().any()]
    model = _two_pass_fit(factory, X[active], y_lo, y_hi, is_range)
    return model, active


def _mode(values: np.ndarray) -> float:
    return float(pd.Series(values).mode().iloc[0])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return float("nan")
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def train(manifest: pd.DataFrame, settings: Settings) -> ScorerBundle:
    """Train the scorer: one row per physical-card group, cross-validated by ``fold``.

    The candidate with the lower held-out point-label MAE wins; ``beats_baseline``
    is strict (``mae_heldout < 0.95 * baseline_mae``, so a tie is not a win). The
    saved model is the winning candidate refit on every labelled row.
    """
    refs_path = settings.sharpness_refs_path
    if refs_path.exists():
        sharpness_refs = SharpnessRefs.from_json(refs_path.read_text())
    else:
        sharpness_refs = build_sharpness_refs(manifest, _utc_date())

    records: list[dict] = []
    for _, rows in manifest.groupby("group", sort=False, dropna=True):
        label = _best_label(rows)
        if label is None:
            continue
        fold_values = rows["fold"].dropna()
        if fold_values.empty:
            continue
        label_lo, label_hi, rank = label
        features = listing_features(rows)
        records.append({
            "features": features,
            "label_lo": label_lo,
            "label_hi": label_hi,
            "rank": rank,
            "fold": int(fold_values.iloc[0]),
            "holder": _holder_from_features(features),
        })

    if not records:
        raise ValueError("scorer.train: the manifest has no labelled rows to train on")

    X = pd.DataFrame([r["features"] for r in records], columns=FEATURE_COLUMNS)
    y_lo = np.array([r["label_lo"] for r in records], dtype=float)
    y_hi = np.array([r["label_hi"] for r in records], dtype=float)
    folds = np.array([r["fold"] for r in records])
    holders = [r["holder"] for r in records]

    is_range = y_lo != y_hi
    point_mask = ~is_range

    candidates = {
        "hgb": lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05),
        "ridge": lambda: make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
    }

    # Out-of-fold predictions for every candidate, every row held out exactly once.
    out_of_fold = {name: np.full(len(records), np.nan) for name in candidates}
    for name, factory in candidates.items():
        for fold in np.unique(folds):
            train_mask = folds != fold
            test_mask = folds == fold
            model, active = _fit_candidate(
                factory, X.iloc[train_mask], y_lo[train_mask], y_hi[train_mask],
                is_range[train_mask],
            )
            out_of_fold[name][test_mask] = model.predict(X.iloc[test_mask][active])

    # Baseline: always answer the most common training grade, per fold.
    baseline_residuals: list[float] = []
    for fold in np.unique(folds):
        train_mask = folds != fold
        test_mask = folds == fold
        if not (point_mask & train_mask).any() or not (point_mask & test_mask).any():
            continue
        mode = _mode(y_lo[point_mask & train_mask])
        baseline_residuals.extend(np.abs(y_lo[point_mask & test_mask] - mode).tolist())
    baseline_mae = float(np.mean(baseline_residuals)) if baseline_residuals else float("nan")

    def heldout_mae(predictions: np.ndarray) -> float:
        if not point_mask.any():
            return float("nan")
        return float(np.mean(np.abs(predictions[point_mask] - y_lo[point_mask])))

    model_name = min(candidates, key=lambda name: heldout_mae(out_of_fold[name]))
    predictions = out_of_fold[model_name]
    mae_heldout = heldout_mae(predictions)

    point_residuals = np.abs(predictions[point_mask] - y_lo[point_mask])
    within_one = float(np.mean(point_residuals <= 1.0)) if point_mask.any() else float("nan")
    residual_q80 = float(np.percentile(point_residuals, 80)) if point_residuals.size else 0.0
    beats_baseline = bool(mae_heldout < 0.95 * baseline_mae) if (
        not np.isnan(mae_heldout) and not np.isnan(baseline_mae)
    ) else False

    final_model, active_columns = _fit_candidate(
        candidates[model_name], X, y_lo, y_hi, is_range
    )

    if point_mask.any():
        seen = final_model.predict(X.iloc[point_mask][active_columns])
        mae_seen = float(np.mean(np.abs(seen - y_lo[point_mask])))
    else:
        mae_seen = float("nan")

    if is_range.any():
        spearman = _spearman(predictions[is_range], (y_lo[is_range] + y_hi[is_range]) / 2.0)
    else:
        spearman = float("nan")

    by_holder: dict[str, float] = {}
    for holder in sorted({h for h in holders if h is not None}):
        index = np.array([i for i, h in enumerate(holders) if h == holder and point_mask[i]])
        if index.size:
            by_holder[holder] = float(np.mean(np.abs(predictions[index] - y_lo[index])))
    unknown_index = np.array([i for i, h in enumerate(holders) if h is None and point_mask[i]])
    if unknown_index.size:
        by_holder["unknown"] = float(np.mean(np.abs(predictions[unknown_index] - y_lo[unknown_index])))

    metrics = {
        "n_listings": len(records),
        "n_point_labels": int(point_mask.sum()),
        "n_range_labels": int(is_range.sum()),
        "mae_heldout": mae_heldout,
        "within_one_heldout": within_one,
        "baseline_mae": baseline_mae,
        "beats_baseline": beats_baseline,
        "mae_seen": mae_seen,
        "spearman_raw": spearman,
        "by_holder": by_holder,
        "slab_mae": by_holder.get("slab", float("nan")),
        "raw_spearman": spearman,
        "model_name": model_name,
    }

    return ScorerBundle(
        model=final_model,
        model_name=model_name,
        feature_columns=list(FEATURE_COLUMNS),
        model_features=active_columns,
        sharpness_refs=sharpness_refs,
        trained_range=(float(np.min(y_lo)), float(np.max(y_hi))),
        label_basis=sorted({int(r["rank"]) for r in records}),
        residual_q80=residual_q80,
        metrics=metrics,
        version=_utc_date(),
    )
