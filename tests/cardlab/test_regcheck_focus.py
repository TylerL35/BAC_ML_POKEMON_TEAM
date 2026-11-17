"""``registration.focus`` is measured on the focus-photo population.

Focus photos are each listing's main photo (``position == 0``) among the
single-photo population (``ingest_ok`` true, ``duplicate_of`` null), excluding
rows flagged ``match_confidence == "mismatch"``. The focus share is the share of
those rows that register, not a share of every corpus row.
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


def test_focus_share_uses_the_focus_photo_population():
    # Four single photos: only a registers (overall 1/4). Two are main photos
    # (position 0), a and b, so the focus share is 1/2, not 1/4 of all rows.
    rows = [
        ("a", True, None, "ebay_browse", 0.9, False, 0.7, "rules", "none", None, 0, "high"),
        ("b", True, None, "ebay_browse", 0.5, False, 0.5, "rules", "none", None, 0, "high"),
        ("c", True, None, "ebay_browse", 0.5, False, 0.5, "rules", "none", None, 1, "high"),
        ("d", True, None, "ebay_browse", 0.5, False, 0.5, "rules", "none", None, 1, "high"),
    ]
    cand = _df(rows)
    base = cand.copy()
    base["register_quality"] = 0.0

    out = registration_check(base, cand)

    assert out["registration"]["overall"] == pytest.approx(0.25)
    assert out["registration"]["focus"] == pytest.approx(0.5)


def test_focus_share_excludes_mismatch_rows():
    # The mismatch row registers but is not a focus photo, so the focus
    # denominator is {y} only and the focus share is 0/1, not 1/2.
    rows = [
        ("x", True, None, "ebay_browse", 0.9, False, 0.7, "rules", "none", None, 0, "mismatch"),
        ("y", True, None, "ebay_browse", 0.5, False, 0.5, "rules", "none", None, 0, "high"),
    ]
    cand = _df(rows)
    base = cand.copy()
    base["register_quality"] = 0.0

    out = registration_check(base, cand)

    assert out["registration"]["focus"] == pytest.approx(0.0)
