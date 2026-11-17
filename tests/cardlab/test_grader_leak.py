# tests/cardlab/test_grader_leak.py
"""The leak rule, the alignment row-count guard, and the missing-fold guard.

The existing ``test_grader.py`` feeds every fold key the *same* ``nn`` frame, so a
regression where ``_out_of_fold`` used ``nn[encoder]["final"]`` (or any fixed key) for
every fold would still pass. These tests differentiate fold keys and pin the guards.
"""
import numpy as np
import pandas as pd
import pytest

from cardlab.cli import _align_nested
from cardlab.config import Settings
from cardlab.grader import train_grader
from cardlab.regions import REGION_NAMES

S = Settings(_env_file=None, grader_min_per_grade=20)


def _fold_manifest():
    """60 cards -> 20 per grade (no 9-vs-10 fallback), two folds split by ``holder``.

    Fold 0 cards are ``holder="slab"`` and fold 1 cards are ``holder="toploader"`` so
    ``metrics["variants"][...]["by_holder"]`` isolates each fold's held-out rows: the
    ``"slab"`` bucket is exactly fold 0 and ``"other"`` is exactly fold 1.
    """
    rng = np.random.default_rng(0)
    grades = [8.0, 9.0, 10.0]
    rows = []
    for c in range(60):
        g = grades[c % 3]
        fold = c % 2
        holder = "slab" if fold == 0 else "toploader"
        for i in range(12):
            for name in REGION_NAMES:
                rows.append({
                    "photo_id": f"p{c}-{i}", "group": f"g{c}", "card_id": f"sv{c:03d}",
                    "fold": fold, "tile_name": name, "is_back": False, "gradable": True,
                    "holder": holder,
                    "anomaly_border": rng.random(), "anomaly_silhouette": rng.random(),
                    "whitening_frac": rng.random() * 0.1, "outline_dev_mm": rng.random(),
                    "sharpness": 0.001 + 0.001 * rng.random(), "glare_frac": 0.0,
                    "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True,
                    "px_per_mm": 14.0,
                    "label_lo": g, "label_hi": g, "label_source_rank": 1,
                })
    return pd.DataFrame(rows)


def _signal_frame(m):
    """``nn`` frame aligned to the manifest whose ``nn_grade``/``nn_p10`` encode the grade."""
    g = m["label_lo"].astype(float)
    return pd.DataFrame({
        "nn_p8": (g == 8.0).astype(float),
        "nn_p9": (g == 9.0).astype(float),
        "nn_p10": (g == 10.0).astype(float),
        "nn_grade": g,
    })


def _noise_frame(m, seed=1):
    """``nn`` frame aligned to the manifest whose probe columns carry no grade signal."""
    rng = np.random.default_rng(seed)
    n = len(m)
    return pd.DataFrame({
        "nn_p8": rng.random(n),
        "nn_p9": rng.random(n),
        "nn_p10": rng.random(n),
        "nn_grade": 9.0 + rng.normal(0.0, 1.5, n),
    })


def _fold0_heldout_exact(nn):
    b = train_grader(_fold_manifest(), S, nn=nn)
    return b.metrics["variants"]["measure+dinov3"]["by_holder"]["slab"]["exact"]


def test_heldout_fold_reads_its_own_nn_key():
    m = _fold_manifest()
    sig = _signal_frame(m)
    noise = _noise_frame(m)

    base = _fold0_heldout_exact({"dinov3": {0: sig, 1: noise, "final": noise}})
    changed_final = _fold0_heldout_exact({"dinov3": {0: sig, 1: noise, "final": sig}})
    changed_fold0 = _fold0_heldout_exact({"dinov3": {0: noise, 1: noise, "final": noise}})

    # Fold 0's held-out rows are scored from nn["dinov3"][0] (the signal frame).
    assert base == 1.0
    # The saved refit's "final" frame never feeds fold 0's held-out rows.
    assert changed_final == base
    # Fold 0's own key is the one that feeds its held-out rows.
    assert changed_fold0 != base


def test_align_nested_rejects_duplicate_photo_tile_rows():
    table = pd.DataFrame({
        "photo_id": ["p1", "p1", "p2"],
        "tile_name": ["corner_tl", "corner_tl", "corner_tl"],
    })
    manifest = pd.DataFrame({
        "photo_id": ["p1", "p2"],
        "tile_name": ["corner_tl", "corner_tl"],
    })
    frame = pd.DataFrame({"nn_p10": [0.1, 0.2, 0.3], "nn_grade": [8.0, 9.0, 10.0]})
    with pytest.raises(ValueError, match=r"duplicate \(photo_id, tile_name\)"):
        _align_nested({"final": frame}, table, manifest)


def test_missing_fold_key_raises_named_error():
    m = _fold_manifest()
    frame = _signal_frame(m)
    with pytest.raises(KeyError, match=r"fold 1 .*dinov3"):
        train_grader(m, S, nn={"dinov3": {0: frame, "final": frame}})
