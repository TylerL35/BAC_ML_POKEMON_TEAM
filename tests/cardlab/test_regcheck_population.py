"""The registration share's denominator is the single-photo population.

``registration.overall`` must be the share of single photos that register, not a
share of every corpus row.
"""
import pandas as pd
import pytest

from cardlab.regcheck import registration_check


def _df(rows):
    return pd.DataFrame(rows, columns=[
        "photo_id", "ingest_ok", "duplicate_of", "source", "register_quality",
        "is_back", "identity_score", "register_method", "holder", "grader",
        "position", "match_confidence",
    ])


def test_overall_share_uses_the_single_photo_population():
    # Five ebay_browse rows: three single photos (a, b, e) and two outside the
    # single-photo population (c not fetched, d a duplicate).
    rows = [
        ("a", True, None, "ebay_browse", 0.9, False, 0.7, "rules", "none", None, 0, "high"),
        ("b", True, None, "ebay_browse", 0.5, False, 0.5, "rules", "none", None, 0, "high"),
        ("c", False, None, "ebay_browse", 0.9, False, 0.7, "rules", "none", None, 0, "high"),
        ("d", True, "dup", "ebay_browse", 0.9, False, 0.7, "rules", "none", None, 0, "high"),
        ("e", True, None, "ebay_browse", 0.0, False, None, "rules", "unknown", None, 0, "high"),
    ]
    cand = _df(rows)
    base = cand.copy()
    base["register_quality"] = 0.0

    out = registration_check(base, cand)

    # Single photos are {a, b, e}; only a registers, so overall is 1/3, not 1/5.
    assert out["registration"]["overall"] == pytest.approx(1 / 3)
