"""GraderNet step 5: metrics, holder splits, raw-card CV, ablations and adoption.

The evaluation rules are spec §4.4-§4.6: metrics on the sv01 held-out folds (one row
per physical card, the ``split == "test"`` rows of the ``oof.parquet`` Task 4 wrote),
the seen-vs-unseen gap, the always-9 baseline on the same rows, a holder breakdown
(slab / raw / mixed), the raw-card number with its n and 95 % Wilson interval, the
ablation table and the adoption verdict.

Raw cards are scored with only their non-slab tokens (:func:`raw_view`), which
``run_cv`` already did during its scoring pass into ``oof_raw.parquet``. The
other-set raw cross-validation (:func:`other_set_raw_cv`) is reporting only: it is
not part of the team bar.

The team bar (spec §4.6, from the steps 1-2 design §6): exact above always-9 on the
same rows, balanced ≥ 0.3745, and exact above the shipped ``measure+dinov3`` grader
on the same rows. :func:`adopt` turns that into a boolean and the list of failed
rules, and :func:`compare_shipped` joins GraderNet's oof to the shipped grader's
held-out predictions.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from cardlab.dataset import split_by_card
from cardlab.gn_data import Bag, raw_view  # noqa: F401  (re-exported for callers)
from cardlab.gn_train import GRADES, predict_scored, train_one
from cardlab.grader import exact_metrics

__all__ = [
    "ablation_table",
    "adopt",
    "compare_shipped",
    "log_loss3",
    "other_set_raw_cv",
    "raw_view",
    "score",
    "wilson",
]

#: the balance guardrail from the steps 1-2 design §6.
BALANCE_GUARD = 0.3745
#: the ordered classes, index 0..2 (``grader.GRADES``).
_N_GRADES = 3

#: one question per ablation row (spec §4.5), answered by the team's own numbers.
_ABLATION_QUESTIONS = {
    "A": "Full model (baseline)",
    "B": "Does showing the perfect card help?",
    "C": "Do the holder-domain tricks help raw cards?",
    "D": "Do hand-built measurements still add anything?",
    "E": "Does fine-tuning help, or does it overfit?",
    "F": "Does attention matter?",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95 % (default) Wilson score interval for ``k`` of ``n`` successes.

    ``(nan, nan)`` for ``n <= 0``. Unlike the normal approximation it never leaves
    [0, 1], which is what a raw-card exact accuracy needs at small n.
    """
    n = int(n)
    k = float(k)
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = float(z) * float(z)
    denominator = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denominator
    return (centre - half, centre + half)


def log_loss3(y: np.ndarray, probs: np.ndarray) -> float:
    """Mean log loss of the true grade's probability, clipped to [1e-7, 1].

    ``probs`` has one row per grade, three columns for PSA 8/9/10 (the order
    ``corn_probs`` emits); ``y`` is the true grade in {8, 9, 10}. Empty input is NaN.
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64).reshape(len(y), _N_GRADES)
    if len(y) == 0:
        return float("nan")
    clipped = np.clip(probs, 1e-7, 1.0)
    index = np.clip(np.round(y - float(GRADES[0])).astype(int), 0, _N_GRADES - 1)
    picked = clipped[np.arange(len(y)), index]
    return float(-np.mean(np.log(picked)))


def _test_rows(oof: pd.DataFrame) -> pd.DataFrame:
    """The sv01 held-out rows of an oof frame, never ``train_only``.

    ``split == "test"`` is the only sv01 metric population; ``train_only`` bags join
    every training split and are never scored (they are dropped defensively here in
    case a frame carries them with a ``train_only`` flag).
    """
    frame = oof[oof["split"] == "test"].copy()
    if "train_only" in frame.columns:
        frame = frame[~frame["train_only"].fillna(False).astype(bool)]
    return frame


def _always9_exact(grades: np.ndarray) -> float:
    """Exact accuracy of the always-guess-9 baseline on ``grades``."""
    if len(grades) == 0:
        return float("nan")
    return float(np.mean(grades == 9.0))


def _empty_score() -> dict:
    """The score dict for an oof with no test rows (all NaN, empty by-holder)."""
    return {
        "n": 0,
        "exact": float("nan"),
        "balanced": float("nan"),
        "within_one": float("nan"),
        "ten_vs_not": float("nan"),
        "log_loss": float("nan"),
        "confusion": {},
        "always9_exact": float("nan"),
        "seen_exact": float("nan"),
        "gap": float("nan"),
        "by_holder": {
            "slab": {"n": 0, "exact": float("nan")},
            "raw": {"n": 0, "exact": float("nan"), "exact_ci": (float("nan"), float("nan"))},
            "mixed": {"n": 0, "exact": float("nan")},
        },
    }


def score(oof: pd.DataFrame) -> dict:
    """The §4.4 metrics of an oof frame, on ``split == "test"`` rows only.

    Reports ``n``, ``exact``, ``balanced``, ``within_one``, ``ten_vs_not``,
    ``log_loss`` and the ``confusion`` table; ``always9_exact`` on the same rows;
    ``seen_exact`` on the ``train_seen`` rows and ``gap = seen_exact - exact``; and
    ``by_holder`` (slab / raw / mixed), where the raw bucket carries a 95 % Wilson
    interval on its exact accuracy. The raw bucket's rows have no slab tokens, so
    their full-bag prediction is already the raw-view prediction; ``run_cv`` also
    wrote the raw-view re-predictions to ``oof_raw.parquet`` for the report.
    """
    test = _test_rows(oof)
    if test.empty:
        return _empty_score()

    grades = test["grade"].to_numpy(dtype=np.float64)
    preds = test["pred"].to_numpy(dtype=np.float64)
    metrics = exact_metrics(grades, preds)
    result = {
        "n": int(len(test)),
        "exact": metrics["exact"],
        "balanced": metrics["balanced"],
        "within_one": metrics["within_one"],
        "ten_vs_not": metrics["ten_vs_not"],
        "log_loss": log_loss3(grades, test[["p8", "p9", "p10"]].to_numpy(dtype=np.float64)),
        "confusion": metrics["confusion"],
        "always9_exact": _always9_exact(grades),
    }

    seen = oof[oof["split"] == "train_seen"]
    if "train_only" in seen.columns:
        seen = seen[~seen["train_only"].fillna(False).astype(bool)]
    result["seen_exact"] = (
        exact_metrics(
            seen["grade"].to_numpy(dtype=np.float64), seen["pred"].to_numpy(dtype=np.float64)
        )["exact"]
        if not seen.empty
        else float("nan")
    )
    result["gap"] = (
        result["seen_exact"] - result["exact"]
        if np.isfinite(result["seen_exact"]) and np.isfinite(result["exact"])
        else float("nan")
    )

    by_holder: dict[str, dict] = {}
    for mix in ("slab", "raw", "mixed"):
        subset = test[test["holder_mix"] == mix]
        holder = exact_metrics(
            subset["grade"].to_numpy(dtype=np.float64), subset["pred"].to_numpy(dtype=np.float64)
        )
        holder["n"] = int(len(subset))
        if mix == "raw":
            k = int(round(holder["exact"] * len(subset))) if len(subset) else 0
            holder["exact_ci"] = wilson(k, len(subset))
        by_holder[mix] = holder
    result["by_holder"] = by_holder
    return result


def compare_shipped(oof: pd.DataFrame, shipped_oof: pd.DataFrame) -> dict:
    """GraderNet vs the shipped grader, on the groups they share.

    Joins ``oof``'s test rows to ``shipped_oof`` (columns ``group, pred``, the shipped
    grader's held-out predictions) on ``group`` and returns ``n_common``, the network's
    exact on those groups, the shipped grader's exact and the always-9 exact on them.
    """
    test = _test_rows(oof)
    shipped = shipped_oof[["group", "pred"]].drop_duplicates("group")
    merged = test.merge(shipped, on="group", how="inner", suffixes=("", "_shipped"))
    n = int(len(merged))
    if n == 0:
        return {
            "n_common": 0,
            "net_exact": float("nan"),
            "shipped_exact": float("nan"),
            "always9_exact": float("nan"),
        }
    grades = merged["grade"].to_numpy(dtype=np.float64)
    return {
        "n_common": n,
        "net_exact": exact_metrics(grades, merged["pred"].to_numpy(dtype=np.float64))["exact"],
        "shipped_exact": exact_metrics(
            grades, merged["pred_shipped"].to_numpy(dtype=np.float64)
        )["exact"],
        "always9_exact": _always9_exact(grades),
    }


def adopt(s: dict, shipped: dict, guard: float = BALANCE_GUARD) -> tuple[bool, list[str]]:
    """The adoption verdict: True only when every rule holds.

    ``s`` is a ``score`` dict (``exact``, ``always9_exact``, ``balanced``);
    ``shipped`` is a ``compare_shipped`` dict (``net_exact``, ``shipped_exact``).
    Returns ``(adopted, failed_rule_names)``. The rules: exact > always-9 on the same
    rows, balanced ≥ ``guard`` (0.3745), and exact > the shipped grader's exact.
    """
    failed: list[str] = []
    if not (
        s.get("exact") is not None
        and s.get("always9_exact") is not None
        and float(s["exact"]) > float(s["always9_exact"])
    ):
        failed.append("exact_vs_always9")
    if s.get("balanced") is None or not (float(s["balanced"]) >= float(guard)):
        failed.append("balanced_guard")
    if not (
        shipped.get("net_exact") is not None
        and shipped.get("shipped_exact") is not None
        and float(shipped["net_exact"]) > float(shipped["shipped_exact"])
    ):
        failed.append("exact_vs_shipped")
    return (not failed, failed)


def ablation_table(runs: dict[str, dict]) -> pd.DataFrame:
    """One row per run (A-F), columns ``exact, balanced, log_loss, slab_exact,
    raw_exact, raw_ci, gap`` plus the ``question`` that run answers (spec §4.5).

    ``runs`` maps the run letter to its ``score`` dict.
    """
    columns = ["exact", "balanced", "log_loss", "slab_exact", "raw_exact", "raw_ci", "gap", "question"]
    rows: dict[str, dict] = {}
    for name, s in runs.items():
        by_holder = s.get("by_holder", {}) or {}
        slab = by_holder.get("slab", {}) or {}
        raw = by_holder.get("raw", {}) or {}
        rows[name] = {
            "exact": s.get("exact"),
            "balanced": s.get("balanced"),
            "log_loss": s.get("log_loss"),
            "slab_exact": slab.get("exact"),
            "raw_exact": raw.get("exact"),
            "raw_ci": raw.get("exact_ci"),
            "gap": s.get("gap"),
            "question": _ABLATION_QUESTIONS.get(name, ""),
        }
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns)


def other_set_raw_cv(
    bags: list[Bag],
    unlabelled: list[Bag],
    cache,
    cfg,
    backbone_factory: Callable,
    seed: int,
    out_dir: Path,
    **train_kw,
) -> dict:
    """Raw-card cross-validation over the other-set (``train_only``) cards.

    Splits the ``train_only`` cards with ``split_by_card(card ids, 5, 0)``. For each
    other-set fold *g*: trains on every sv01 bag plus the other folds, early-stops on
    sv01 fold 0, and scores fold *g*'s ``raw_view`` bags. Returns ``n``, ``exact``,
    ``exact_ci``, ``balanced`` and ``always9_exact``. Reporting only -- not the team bar.
    """
    sv01 = [bag for bag in bags if not bag.train_only]
    other = [bag for bag in bags if bag.train_only]
    if not sv01 or not other:
        return _empty_raw_result()

    folds = split_by_card([bag.card_id for bag in other], 5, 0)
    val = [bag for bag in sv01 if bag.fold == 0]
    device = train_kw.get("device")

    grades: list[float] = []
    preds: list[float] = []
    for g in range(5):
        other_test = [bag for bag in other if folds.get(bag.card_id) == g]
        raw_test = [view for view in (raw_view(bag) for bag in other_test) if view is not None]
        if not raw_test:
            continue
        other_train = [bag for bag in other if folds.get(bag.card_id) != g]
        result = train_one(
            [*sv01, *other_train], val, unlabelled, cache, cfg, backbone_factory,
            seed=int(seed), **train_kw,
        )
        probs, _, scored = predict_scored(
            result.state_dict, raw_test, cache, cfg, backbone_factory, device
        )
        prob_of = dict(zip(scored, probs))
        for bag in raw_test:
            if bag.group not in prob_of or bag.grade is None:
                continue
            grades.append(float(bag.grade))
            preds.append(float(GRADES[int(np.argmax(prob_of[bag.group]))]))

    grades = np.asarray(grades, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    n = int(len(grades))
    if n == 0:
        return _empty_raw_result()
    metrics = exact_metrics(grades, preds)
    k = int(round(metrics["exact"] * n))
    return {
        "n": n,
        "exact": metrics["exact"],
        "exact_ci": wilson(k, n),
        "balanced": metrics["balanced"],
        "always9_exact": _always9_exact(grades),
    }


def _empty_raw_result() -> dict:
    return {
        "n": 0,
        "exact": float("nan"),
        "exact_ci": (float("nan"), float("nan")),
        "balanced": float("nan"),
        "always9_exact": float("nan"),
    }
