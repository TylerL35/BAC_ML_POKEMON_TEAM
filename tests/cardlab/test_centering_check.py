"""Task 6: the centering validation summary, wrong-card calibration and report."""
import json

import numpy as np
import pandas as pd
import pytest

from cardlab.centering_check import run, suggest_align_min, summarize
from cardlab.config import Settings
from cardlab.recenter import run as recenter_run
from tests.cardlab.centering_fakes import write_tiny_corpus


def _frame() -> pd.DataFrame:
    """The hand-built measured frame from the brief's step 1 table.

    Every row is eligible unless noted; listing A has two front photos.
    """
    rows = [
        # row, listing, grade, side, lr, tb, conf, reason
        ("A1", "A", 10.0, "front", 0.52, 0.50, 0.9, None),
        ("A2", "A", 10.0, "front", 0.53, 0.51, 0.8, None),
        ("B", "B", 10.0, "front", 0.65, 0.50, 0.9, None),
        ("C", "C", 9.0, "front", 0.56, 0.50, None, None),
        ("D", "D", 8.0, "front", 0.62, 0.50, None, None),
        ("E", "E", None, "back", 0.49, 0.52, 0.8, None),
        ("F", "F", None, "front", np.nan, np.nan, None, "low_alignment"),
        ("G", "G", None, "front", np.nan, np.nan, None, None),
        ("H", "H", None, "front", np.nan, np.nan, None, None),
    ]
    out = []
    for photo_id, item_id, grade, side, lr, tb, conf, reason in rows:
        out.append(
            {
                "photo_id": photo_id,
                "item_id": item_id,
                "grade_raw": grade,
                "grader": "PSA" if grade is not None else None,
                "card_id": f"card-{item_id}",
                "ingest_ok": True,
                "duplicate_of": "A1" if photo_id == "H" else None,
                "register_quality": 0.9,
                "match_confidence": "mismatch" if photo_id == "G" else "high",
                "is_back": side == "back",
                "ctr_side": side,
                "ctr_lr": lr,
                "ctr_tb": tb,
                "ctr_confidence": conf,
                "ctr_method": "align" if reason is None and np.isfinite(lr) else None,
                "ctr_reason": reason,
                "ctr_ms": 40.0 if reason is None else np.nan,
                "ctr_rot180": False,
                "ctr_borders_mm": None,
                "ctr_affine": None,
            }
        )
    return pd.DataFrame(out)


def test_summarize_numbers():
    s = summarize(_frame(), Settings(_env_file=None))
    assert s["coverage_front"] == pytest.approx(5 / 6) and s["coverage_back"] == 1.0
    assert s["reasons_front"] == {"low_alignment": 1}
    assert s["psa10_worse_than_60"] == 0.5 and s["n_psa10"] == 2
    assert s["median_off_by_grade"] == {
        8: pytest.approx(0.12),
        9: pytest.approx(0.06),
        10: pytest.approx(0.085),
    }
    assert s["grades_separate"] is False
    assert s["consistency"] == 1.0 and s["n_consistency"] == 1
    assert s["targets"]["coverage_front"]["pass"] is True
    assert s["targets"]["psa10_worse_than_60"]["pass"] is False


def test_auc_10_vs_not_is_none_without_any_psa10(recwarn):
    """A corpus with PSA 8 and 9 listings but no PSA 10 is single-class."""
    frame = _frame()
    frame = frame.loc[frame["grade_raw"].isin([8.0, 9.0])].reset_index(drop=True)
    s = summarize(frame, Settings(_env_file=None))
    assert s["auc_10_vs_not"] is None
    assert [w for w in recwarn if issubclass(w.category, UserWarning)] == []


def test_suggest_align_min():
    assert suggest_align_min(np.full(100, 0.1)) == 0.5
    assert suggest_align_min(np.full(100, 0.734)) == 0.74


def test_run_writes_report(tmp_path):
    s = write_tiny_corpus(tmp_path)
    recenter_run(s, workers=1)
    path, summary = run(s, n=2, seed=0)
    assert path.name == "centering_check.html"
    payload = json.loads((path.parent / "centering_check.json").read_text())
    assert "targets" in payload
    assert "precision_check_align" in payload
    assert "targets" in summary
