"""Estimate a PSA-grade distribution for a raw card from its measured condition.

Two parts:
  * a transparent rule-based estimate built on PSA's published centering tolerances and
    the wear/surface measurements, and
  * (optional, once data exists) a classifier trained on photos of already-graded slabs,
    blended in when present in the model bundle.

A photo cannot separate a PSA 9 from a 10 reliably (that hinges on print lines and
micro-wear under magnification), so the output is always a distribution, never one number.
"""
from __future__ import annotations

import math

import numpy as np

GRADES = list(range(1, 11))
# Worst-axis front centering (larger side, %) allowed for each grade, per PSA grading standards.
_CENTERING_CAP = [(55, 10), (62, 9), (67, 8), (72, 7), (80, 6), (85, 5), (90, 4)]
CLASS_EDGES = [7, 8, 9, 10]  # learned model classes: <=7, 8, 9, 10


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def heuristic_grade(f: dict) -> tuple[float, float, list[str]]:
    """Return (point estimate, uncertainty sigma, reasons)."""
    reasons: list[str] = []
    point = 9.4  # a clean modern card straight from a pack usually grades 9-10
    worst = max([v for v in (f.get("centering_lr"), f.get("centering_tb")) if not _nan(v)], default=None)
    if worst is not None:
        cap = next((g for limit, g in _CENTERING_CAP if worst <= limit), 3)
        if cap < 10:
            reasons.append(f"centering about {worst:.0f}/{100 - worst:.0f} limits the grade to PSA {cap}")
        point = min(point, cap + 0.4 if cap < 10 else point)
    else:
        reasons.append("centering could not be measured (borderless art or unclear edges)")

    def deduct(value, steps, what):
        nonlocal point
        if _nan(value):
            return
        d = sum(amount for thr, amount in steps if value > thr)
        if d:
            point -= d
            reasons.append(f"{what} detected (-{d:g})")

    deduct(f.get("corner_wear_max"), [(0.05, 0.7), (0.15, 1.0), (0.30, 1.3)], "corner whitening/wear")
    deduct(f.get("edge_wear_max"), [(0.05, 0.6), (0.12, 0.9), (0.25, 1.5)], "edge whitening/chipping")
    deduct(f.get("scratch_lines"), [(10, 0.6), (25, 1.0)], "surface scratches")
    if not _nan(f.get("crease_score")) and f["crease_score"] > 0.5:
        point = min(point, 4.0)
        reasons.append("possible crease across the card (caps the grade around PSA 4)")

    sigma = 0.9
    if not _nan(f.get("px_per_mm")) and f["px_per_mm"] < 6:
        sigma += 0.5
        reasons.append("photo resolution is low, so the condition estimate is less certain")
    if f.get("outline_found") == 0:
        sigma += 0.4
        reasons.append("card outline was not found; condition was measured on the whole photo")
    if not _nan(f.get("glare_frac")) and f["glare_frac"] > 0.08:
        sigma += 0.3
        reasons.append("glare hides part of the surface")
    return float(np.clip(point, 1.0, 10.0)), sigma, reasons


def _discrete_normal(point: float, sigma: float) -> np.ndarray:
    edges = np.array([-np.inf] + [g + 0.5 for g in GRADES[:-1]] + [np.inf])
    cdf = np.array([0.5 * (1 + math.erf((e - point) / (sigma * math.sqrt(2)))) for e in edges])
    p = np.diff(cdf)
    return p / p.sum()


def grade_distribution(f: dict, learned: dict | None = None) -> dict:
    """{grade: probability} over PSA 1..10, plus the reasons behind it."""
    point, sigma, reasons = heuristic_grade(f)
    p = _discrete_normal(point, sigma)
    source = "rules"
    if learned is not None:
        try:
            x = np.array([[f.get(c, np.nan) for c in learned["features"]]], dtype=float)
            pc = learned["model"].predict_proba(x)[0]            # classes: <=7, 8, 9, 10
            low = p[:7] / p[:7].sum() if p[:7].sum() > 0 else np.full(7, 1 / 7)
            learned_p = np.concatenate([pc[0] * low, pc[1:]])
            w = float(learned.get("weight", 0.5))
            p = (1 - w) * p + w * learned_p
            p /= p.sum()
            source = "rules+learned"
        except Exception:
            pass
    return {
        "probabilities": {g: float(round(v, 4)) for g, v in zip(GRADES, p)},
        "expected": float(np.dot(GRADES, p)),
        "most_likely": int(GRADES[int(np.argmax(p))]),
        "reasons": reasons,
        "source": source,
    }


def to_class(grade: float) -> int:
    return 0 if grade <= 7 else 1 if grade < 9 else 2 if grade < 10 else 3
