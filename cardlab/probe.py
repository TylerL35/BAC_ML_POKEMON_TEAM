"""Task 10: per-region probes for PSA 8 / 9 / 10, and the leak-free ``nn_grade`` signal.

A probe turns one region vector into three class probabilities (one per grade) plus
``nn_grade``, the probability-weighted expected grade. Probes are tiny: a ``PCA`` down
to ``probe_components`` dimensions, a ``StandardScaler`` and a balanced logistic
regression. One probe is fit per
region *kind* (corner / edge / surface), because the four corners (or four edges) of a
card all teach one probe.

The point of this module is ``nested_outputs``: it scores every row several ways, and
each way guarantees the probe that produced a number never saw that row's fold.

* Key ``f`` scores fold ``f``'s rows with probes fit on every other fold, and scores a
  row in another fold ``g`` with probes fit on the folds that are neither ``f`` nor ``g``
  -- so *nothing* in the frame for key ``f`` was ever produced by a probe that saw fold
  ``f``. Key ``"final"`` scores each row with probes fit on the other folds (the plain
  leave-one-fold-out estimate).

Task 11 trains the grader on exactly these frames, so a leak here would inflate every
number after it; the nested rule is what keeps the grader's held-out evaluation honest.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cardlab.config import Settings

#: the grades a probe distinguishes (verbatim from the spec).
GRADES = (8.0, 9.0, 10.0)

#: the region kinds, one probe per kind.
KINDS = ("corner", "edge", "surface")

#: the four columns every probe frame carries, in order.
_COLS = ("nn_p8", "nn_p9", "nn_p10", "nn_grade")


def fit_probe(x: np.ndarray, y: np.ndarray, components: int):
    """A PCA -> scaler -> balanced logistic-regression probe, or ``None``.

    PCA runs first: standardising first gives all features equal variance, so which
    components survive the PCA cut is arbitrary and the discriminative direction is often
    dropped. ``None`` when there are fewer than 10 usable rows or fewer than two grades (a
    probe cannot be fit, and the caller predicts all-NaN instead). Rows whose grade is NaN
    are never usable, so they are dropped before either check.
    """
    x = np.asarray(x)
    y = np.asarray(y, dtype=float)
    valid = ~np.isnan(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 10 or len(np.unique(y)) < 2:
        return None
    components = int(components)
    n_components = min(components, len(x) - 1, int(x.shape[1]))
    if n_components < 1:
        return None
    return make_pipeline(
        PCA(n_components=n_components, random_state=0),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    ).fit(x, y)


def _predict_frame(model, x: np.ndarray) -> pd.DataFrame:
    """The four probe columns for ``x`` under ``model`` (all NaN when ``model`` is None)."""
    x = np.asarray(x)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    n = len(x)
    frame = pd.DataFrame({c: np.full(n, np.nan) for c in _COLS})
    if model is None or n == 0:
        return frame
    proba = model.predict_proba(x)
    classes = np.asarray(model.classes_, dtype=float)
    for grade, col in zip(GRADES, _COLS[:3]):
        index = np.where(classes == grade)[0]
        frame[col] = proba[:, index[0]] if index.size else 0.0
    probs = frame[list(_COLS[:3])].to_numpy(dtype=float)
    frame["nn_grade"] = probs @ np.asarray(GRADES, dtype=float)
    return frame


class ProbeSet:
    """One probe per region kind, plus the encoder model the vectors came from."""

    def __init__(self, models: dict[str, object | None], model_name: str):
        self.models = dict(models)
        self.model_name = model_name

    def predict(self, kind: str, x: np.ndarray) -> pd.DataFrame:
        """The four probe columns for ``x``; all NaN when ``kind`` has no model."""
        return _predict_frame(self.models.get(kind), x)

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "probes.joblib")

    @classmethod
    def load(cls, directory) -> "ProbeSet":
        directory = Path(directory)
        return joblib.load(directory / "probes.joblib")


def training_table(index: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """The embedding index joined to each tile's ``group``, ``fold`` and ``grade``.

    ``grade`` is the PSA point label (``label_lo`` when ``label_lo == label_hi`` and the
    value is one of ``GRADES``), else NaN; range labels and other grades never train a
    probe. Every index row survives the join, so a tile missing from the manifest gets
    null ``group``/``fold``/``grade`` rather than being dropped.
    """
    join_cols = ["photo_id", "tile_name"]
    label_cols = [c for c in ("group", "fold", "label_lo", "label_hi") if c in manifest.columns]
    table = index.merge(manifest[[*join_cols, *label_cols]], on=join_cols, how="left")

    lo = table["label_lo"].to_numpy(dtype=float) if "label_lo" in table.columns else np.full(len(table), np.nan)
    hi = table["label_hi"].to_numpy(dtype=float) if "label_hi" in table.columns else np.full(len(table), np.nan)
    grade = np.where(
        ~np.isnan(lo) & ~np.isnan(hi) & (lo == hi) & np.isin(lo, GRADES),
        lo,
        np.nan,
    )
    table["grade"] = grade
    return table.drop(columns=[c for c in ("label_lo", "label_hi") if c in table.columns])


def _row_vectors(table: pd.DataFrame, vectors: np.ndarray) -> np.ndarray:
    """Vectors for each table row: ``vectors[row]``, or positional when ``row`` is absent."""
    vectors = np.asarray(vectors)
    rows = (
        table["row"].to_numpy(dtype=int)
        if "row" in table.columns
        else np.arange(len(table), dtype=int)
    )
    return vectors[rows]


def nested_outputs(
    table: pd.DataFrame, vectors: np.ndarray, settings: Settings
) -> dict[int | str, pd.DataFrame]:
    """Leak-free probe outputs, keyed by every fold id and ``"final"``.

    Each value is a frame with the four probe columns for every row of ``table``. For a
    row whose fold is ``g``:

    * key ``"final"`` scores it with probes fit on every fold except ``g``;
    * key ``f`` scores it with probes fit on every fold except ``f`` and ``g`` (so a row
      in fold ``f`` itself is scored by probes that never saw ``f``, and a row in another
      fold ``g`` by probes that saw neither ``f`` nor ``g``).
    """
    table = table.reset_index(drop=True)
    x_all = _row_vectors(table, vectors)
    kind = table["kind"].to_numpy()
    fold_vals = table["fold"].to_numpy(dtype=float)
    grade = table["grade"].to_numpy(dtype=float)
    components = settings.probe_components

    folds = sorted({int(f) for f in fold_vals if np.isfinite(f)})

    cache: dict[tuple[str, frozenset], object | None] = {}

    def kind_probe(k: str, excluded) -> object | None:
        excluded = frozenset(excluded)
        key = (k, excluded)
        if key not in cache:
            mask = np.ones(len(table), dtype=bool)
            for fold in excluded:
                mask &= fold_vals != fold
            sel = mask & (kind == k) & ~np.isnan(grade)
            cache[key] = (
                fit_probe(x_all[sel], grade[sel], components) if sel.any() else None
            )
        return cache[key]

    def build(excluded_for) -> pd.DataFrame:
        out = {c: np.full(len(table), np.nan) for c in _COLS}
        for k in KINDS:
            kmask = kind == k
            if not kmask.any():
                continue
            for g in np.unique(fold_vals[kmask]):
                if np.isnan(g):
                    gmask = kmask & np.isnan(fold_vals)
                else:
                    gmask = kmask & (fold_vals == g)
                idx = np.where(gmask)[0]
                predicted = _predict_frame(kind_probe(k, excluded_for(g)), x_all[idx])
                for col in _COLS:
                    out[col][idx] = predicted[col].to_numpy()
        return pd.DataFrame(out)

    result: dict[int | str, pd.DataFrame] = {}
    for f in folds:
        result[f] = build(
            lambda g, f=f: ({f, int(g)} if np.isfinite(g) else {f})
        )
    result["final"] = build(lambda g: ({int(g)} if np.isfinite(g) else set()))
    return result


def fit_all(table: pd.DataFrame, vectors: np.ndarray, settings: Settings) -> ProbeSet:
    """One probe per kind, each fit on every graded row of that kind (no nesting)."""
    table = table.reset_index(drop=True)
    x_all = _row_vectors(table, vectors)
    kind = table["kind"].to_numpy()
    grade = table["grade"].to_numpy(dtype=float)

    models: dict[str, object | None] = {}
    for k in KINDS:
        sel = (kind == k) & ~np.isnan(grade)
        models[k] = fit_probe(x_all[sel], grade[sel], settings.probe_components) if sel.any() else None

    model_name = (
        str(table["model_name"].iloc[0])
        if "model_name" in table.columns and len(table)
        else "unknown"
    )
    return ProbeSet(models, model_name)
