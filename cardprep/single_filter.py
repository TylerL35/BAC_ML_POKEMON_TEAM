"""Train/apply the single-card classifier: SigLIP embedding + title/crop features -> 5 classes -> pass/reject."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cardprep.classes import CLASSES, PASS_CLASSES

log = logging.getLogger(__name__)
PASS_IDX = [CLASSES.index(c) for c in CLASSES if c in PASS_CLASSES]


def p_single(probs: np.ndarray) -> np.ndarray:
    return probs[:, PASS_IDX].sum(axis=1)


def pick_threshold(p_pass: np.ndarray, is_pass: np.ndarray, precision_target: float) -> float:
    """Lowest threshold (= most images kept) whose pass-precision meets the target.

    Falls back to the highest-precision threshold if the target is never reached.
    """
    order = np.argsort(-p_pass)
    p_sorted, y_sorted = p_pass[order], is_pass[order].astype(float)
    precision = np.cumsum(y_sorted) / np.arange(1, len(y_sorted) + 1)
    ok = np.nonzero(precision >= precision_target)[0]
    if len(ok) == 0:
        return float(p_sorted[np.argmax(precision)])
    return float(p_sorted[ok.max()])


def _make_model(c: float):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
    )


@dataclass
class TrainReport:
    n: int
    class_counts: dict[str, int]
    cv_accuracy: float
    zeroshot_accuracy: float | None
    threshold: float
    pass_precision: float
    pass_recall: float
    zeroshot_pass_precision: float | None
    zeroshot_pass_recall: float | None
    confusion: np.ndarray = field(repr=False)

    def __str__(self) -> str:
        width = max(len(c) for c in CLASSES)
        lines = [
            f"labeled images: {self.n}  {self.class_counts}",
            f"5-class CV accuracy: {self.cv_accuracy:.1%}"
            + (f"   (zero-shot baseline {self.zeroshot_accuracy:.1%})" if self.zeroshot_accuracy is not None else ""),
            f"threshold τ = {self.threshold:.3f}",
            f"PASS precision {self.pass_precision:.1%}  recall {self.pass_recall:.1%}"
            + (
                f"   (zero-shot at same τ: precision {self.zeroshot_pass_precision:.1%} recall {self.zeroshot_pass_recall:.1%})"
                if self.zeroshot_pass_precision is not None
                else ""
            ),
            "confusion (rows = true, cols = predicted):",
            " " * (width + 2) + " ".join(f"{c[:10]:>10}" for c in CLASSES),
        ]
        for c, row in zip(CLASSES, self.confusion):
            lines.append(f"{c:>{width}}  " + " ".join(f"{v:>10}" for v in row))
        return "\n".join(lines)


def _pass_metrics(p_pass, is_pass, tau):
    pred = p_pass >= tau
    tp = (pred & is_pass).sum()
    precision = tp / pred.sum() if pred.sum() else 0.0
    recall = tp / is_pass.sum() if is_pass.sum() else 0.0
    return float(precision), float(recall)


def train(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    precision_target: float,
    zeroshot_probs: np.ndarray | None = None,
    c: float = 0.5,
    n_splits: int = 5,
) -> tuple[object, TrainReport]:
    y_idx = np.array([CLASSES.index(v) for v in y])
    counts = np.bincount(y_idx)
    n_splits = min(n_splits, counts[counts > 0].min())
    if n_splits < 2:
        raise ValueError("need at least 2 labeled examples of every class used")

    oof = np.zeros((len(y), len(CLASSES)))
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in cv.split(X, y_idx, groups):
        m = _make_model(c).fit(X[tr], y_idx[tr])
        oof[np.ix_(te, m.classes_)] = m.predict_proba(X[te])

    is_pass = np.isin(y, list(PASS_CLASSES))
    p_pass = p_single(oof)
    tau = pick_threshold(p_pass, is_pass, precision_target)
    precision, recall = _pass_metrics(p_pass, is_pass, tau)

    zs_acc = zs_prec = zs_rec = None
    if zeroshot_probs is not None:
        zs_acc = float((zeroshot_probs.argmax(1) == y_idx).mean())
        zs_prec, zs_rec = _pass_metrics(p_single(zeroshot_probs), is_pass, tau)

    model = _make_model(c).fit(X, y_idx)
    report = TrainReport(
        n=len(y),
        class_counts={cl: int((y == cl).sum()) for cl in CLASSES},
        cv_accuracy=float((oof.argmax(1) == y_idx).mean()),
        zeroshot_accuracy=zs_acc,
        threshold=tau,
        pass_precision=precision,
        pass_recall=recall,
        zeroshot_pass_precision=zs_prec,
        zeroshot_pass_recall=zs_rec,
        confusion=confusion_matrix(y_idx, oof.argmax(1), labels=range(len(CLASSES))),
    )
    return model, report


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    probs = np.zeros((len(X), len(CLASSES)))
    probs[:, model.classes_] = model.predict_proba(X)
    return probs


def save(path: Path, model, threshold: float, feature_names: list[str], embed_model: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "threshold": threshold, "classes": CLASSES, "features": feature_names, "embed_model": embed_model},
        path,
    )


def load(path: Path) -> dict:
    bundle = joblib.load(path)
    if bundle["classes"] != CLASSES:
        raise ValueError(f"model was trained with classes {bundle['classes']}, code has {CLASSES}")
    return bundle
