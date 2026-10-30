"""Non-image features: listing-title keywords and stage-1 crop geometry."""

import math
import re

import numpy as np
import pandas as pd

TITLE_PATTERNS = {
    "lot": r"\blots?\b",
    "bundle": r"\bbundles?\b|\bcollection\b|\bbulk\b",
    "binder": r"\bbinder\b|\bpages?\b",
    "choose": r"\b(choose|pick|select)\b|\byour choice\b|\bcomplete your set\b",
    "count": r"\b\d{2,}\s*(\+\s*)?(cards?|pcs|pieces)\b|\bx\s?\d{2,}\b|\b\d{2,}\s?x\b",
    "sealed": r"\bsealed\b|\bbooster\b|\bpacks?\b|\betb\b|\bbox\b|\btin\b",
    "graded": r"\b(psa|bgs|cgc|beckett|sgc|ace)\s?\d",
    "multi_word": r"\b(set of|complete set|playset|\d\s?cards?)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in TITLE_PATTERNS.items()}
CROP_STATUSES = ["cropped", "full_frame", "fallback"]

FEATURE_NAMES = (
    [f"title_{k}" for k in TITLE_PATTERNS]
    + [f"crop_{s}" for s in CROP_STATUSES]
    + ["crop_area_ratio", "crop_log_aspect"]
)


def title_flags(title: str | None) -> list[float]:
    t = title or ""
    return [float(bool(p.search(t))) for p in _COMPILED.values()]


def crop_features(row) -> list[float]:
    status = row.get("crop_status")
    x0, y0, x1, y1 = row["crop_box"]
    aspect = math.log(max(x1 - x0, 1) / max(y1 - y0, 1))
    return [float(status == s) for s in CROP_STATUSES] + [float(row["crop_area_ratio"]), aspect]


def build_features(manifest: pd.DataFrame) -> np.ndarray:
    return np.array(
        [title_flags(r["title"]) + crop_features(r) for r in manifest.to_dict("records")], dtype=np.float32
    )
