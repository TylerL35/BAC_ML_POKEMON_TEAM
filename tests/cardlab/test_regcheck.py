import pandas as pd
from cardlab.regcheck import registration_check


def _t(rows):
    return pd.DataFrame(rows, columns=["photo_id", "register_quality", "is_back", "identity_score", "register_method", "holder", "grader"])


def test_new_successes_that_look_like_the_card_pass():
    base = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [("n1", 0.0, False, None, "rules", "unknown", None)])
    cand = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [("n1", 0.8, False, 0.68, "sam", "slab", "PSA")])
    out = registration_check(base, cand)
    assert (out["n_new"], out["passes"]) == (1, True) and out["by_method"]["sam"]["n_new"] == 1


def test_new_successes_on_the_wrong_shape_fail():
    base = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [(f"n{i}", 0.0, False, None, "rules", "unknown", None) for i in range(10)])
    cand = _t([(f"b{i}", 0.9, False, 0.70, "rules", "none", None) for i in range(20)] + [(f"n{i}", 0.8, False, 0.2, "rules", "none", None) for i in range(10)])
    out = registration_check(base, cand)
    assert out["passes"] is False and out["share_new_below_0_3"] == 1.0
