import pandas as pd
from cardlab.fetch import _limit_browse, graded_item_ids

GRADES = (8.0, 9.0, 10.0)


def _rows():
    rows = [{"card_id": "sv01-253", "item_id": str(1000 + i), "position": 0, "url": f"u{i}",
             "grader": None, "grade_raw": None, "match_confidence": "high"} for i in range(30)]
    rows += [
        {"card_id": "sv01-253", "item_id": "9001", "position": 0, "url": "g1", "grader": "PSA", "grade_raw": 9.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9001", "position": 1, "url": "g1b", "grader": "PSA", "grade_raw": 9.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9002", "position": 0, "url": "g2", "grader": "PSA", "grade_raw": 7.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9003", "position": 0, "url": "g3", "grader": "PSA", "grade_raw": 10.0, "match_confidence": "mismatch"},
        {"card_id": "sv01-253", "item_id": "9004", "position": 0, "url": "g4", "grader": "CGC", "grade_raw": 10.0, "match_confidence": "high"},
        {"card_id": "sv01-253", "item_id": "9005", "position": 0, "url": "g5", "grader": "PSA", "grade_raw": 8.0, "match_confidence": "no_number"},
    ]
    return pd.DataFrame(rows)


def test_graded_ids_are_psa_8_to_10_on_the_right_card():
    assert graded_item_ids(_rows(), GRADES) == {("sv01-253", "9001"), ("sv01-253", "9005")}


def test_graded_listings_are_kept_outside_the_cap_with_every_photo():
    kept = _limit_browse(_rows(), 25, keep=graded_item_ids(_rows(), GRADES))
    ids = set(kept.item_id)
    assert {"9001", "9005"} <= ids and not ids & {"9002", "9003", "9004"}
    assert len(ids - {"9001", "9005"}) == 25
    assert set(kept[kept.item_id == "9001"].url) == {"g1", "g1b"}


def test_without_keep_the_cap_is_unchanged():
    assert len(set(_limit_browse(_rows(), 25).item_id)) == 25
