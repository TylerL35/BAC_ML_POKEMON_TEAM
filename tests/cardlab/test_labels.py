import pytest
from cardlab.labels import grade_bucket, label_rank, parse_title_grade, target_interval


@pytest.mark.parametrize("title,expected", [
    ("Miraidon ex 253/198 PSA 10 Scarlet & Violet Base Pokemon 2023", ("PSA", 10.0)),
    ("Pokémon Miraidon EX 253/198 Hyper Rare Full Art Holo CGC 9.5 2023", ("CGC", 9.5)),
    ("POKEMON 2023 SVI EN Hyper Rare MIRAIDON EX #253 PSA 9", ("PSA", 9.0)),
    ("Miraidon ex 253/198 NM PSA 10 candidate", None),
    ("Rare Candy 256/198 Gold - PSA 10?", None),
    ("Nest Ball 255/198 pack fresh, not PSA 10", None),
    ("Koraidon ex 254/198 Hyper Rare", None),
    (None, None),
])
def test_parse_title_grade(title, expected):
    assert parse_title_grade(title) == expected


def test_ranks_and_buckets():
    assert [label_rank(s) for s in ["psa_api", "human", "title", "descriptor", "condition", "none"]] == [3, 2, 1, 1, 1, 0]
    assert grade_bucket("PSA", 10.0) == "psa_10" and grade_bucket("PSA", 8.0) == "psa_other"
    assert grade_bucket("CGC", 9.5) == "cgc_other" and grade_bucket(None, None) == "raw"


def test_target_interval():
    assert target_interval("PSA", 9.0, None) == (9.0, 9.0)
    assert target_interval("CGC", 9.5, None) is None                 # other graders are not trained on
    assert target_interval(None, None, "Near Mint or Better") == (7.0, 10.0)
    assert target_interval(None, None, "Lightly Played (Excellent)") == (5.0, 6.0)
    assert target_interval(None, None, "Moderately Played (Very Good)") == (3.0, 4.0)
    assert target_interval(None, None, "Heavily Played (Poor)") == (1.0, 2.0)
    assert target_interval(None, None, None) is None
