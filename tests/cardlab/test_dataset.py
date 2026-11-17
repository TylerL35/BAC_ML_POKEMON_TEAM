# tests/cardlab/test_dataset.py
import pandas as pd
import pytest
from cardlab.dataset import build_labels, find_leaks, physical_groups, split_by_card


def _corpus():
    return pd.DataFrame({
        "photo_id": ["a", "b", "c", "d", "e"],
        "item_group": ["1", "1", "2", "3", "4"],                 # a,b: same listing
        "sha256": ["s1", "s2", "s3", "s3", "s5"],                # c,d: same bytes
        "phash": ["0000000000000000", "ffffffffffffffff", "000000000000ff00", "000000000000ff00", "0000000000000003"],
        "psa_cert": [None, None, None, None, None],
        "card_id": ["sv01-253"] * 5})                            # e is within 2 bits of a


def test_groups_join_listing_bytes_and_near_duplicates():
    g = physical_groups(_corpus(), max_hamming=6)
    assert g[0] == g[1] == g[4] and g[2] == g[3] and g[0] != g[2]


def test_same_cert_is_one_card():
    # Ruling 2: five pairwise > 6-bit hashes, so only the psa_cert join on rows 0 and 3 can group.
    c = _corpus(); c["phash"] = ["0000000000000000", "ffffffffffffffff", "00ff00ff00ff00ff", "ff00ff00ff00ff00", "0f0f0f0f0f0f0f0f"]
    c["sha256"] = list("vwxyz"); c["item_group"] = list("12345"); c.loc[[0, 3], "psa_cert"] = "12345678"
    g = physical_groups(c)
    assert g[0] == g[3] and len(set(g)) == 4


def test_split_puts_each_card_in_one_fold():
    folds = split_by_card([f"sv01-{i:03d}" for i in range(30)], k=5, seed=0)
    assert sorted(set(folds.values())) == [0, 1, 2, 3, 4] and all(list(folds.values()).count(f) == 6 for f in range(5))
    with pytest.raises(ValueError):
        split_by_card(["a", "b"], k=5)


def test_leaks_are_reported():
    m = pd.DataFrame({"group": ["g1", "g1", "g2"], "sha256": ["s1", "s2", "s3"], "phash_cluster": [0, 1, 2], "fold": [0, 1, 1]})
    leaks = find_leaks(m)
    assert leaks.kind.tolist() == ["group"] and leaks.key.tolist() == ["g1"]
    assert find_leaks(m.assign(fold=[0, 0, 1])).empty


def test_labels_carry_their_source():
    c = pd.DataFrame({"photo_id": ["a", "b", "c"], "item_group": ["1", "2", "3"], "grader": ["PSA", "CGC", None],
                      "grade_raw": [9.0, 9.5, None], "raw_condition": [None, None, "Lightly Played (Excellent)"],
                      "grade_source": ["title", "title", "descriptor"], "label_source_rank": [1, 1, 1]})
    lab = build_labels(c).set_index("photo_id")
    assert lab.label_type.to_dict() == {"a": "psa_grade", "b": "other_grade", "c": "raw_condition"}
    assert (lab.loc["a", "value_lo"], lab.loc["a", "value_hi"]) == (9.0, 9.0)
    assert (lab.loc["c", "value_lo"], lab.loc["c", "value_hi"]) == (5.0, 6.0) and pd.isna(lab.loc["b", "value_lo"])
