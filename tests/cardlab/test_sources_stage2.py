import pandas as pd
import pytest
from cardlab.collect import _match_confidence
from cardlab.dataset import build_labels
from cardlab.sources import other_set_title


@pytest.mark.parametrize("title", [
    "2023 Pokemon SV1V Japanese Pachirisu Art Rare 084/078 PSA 10",
    "2025 POKEMON DRI EN-DESTINED RIVALS ULTRA RARE #218 ARVEN'S MABOSSTIFF EX PSA 10",
    "2022 POKEMON SWORD & SHIELD BRILLIANT STARS #147 PROFESSOR'S RESEARCH-HOLO PSA 9",
    "GRADED PSA 9 2024 Pokemon PAF EN Kingambit Shiny Rare #187",
    "PSA 10 Pokemon Quaquaval ex CSV2C-154/128 SAR S-Chinese 2025 Holo Gem Mint",
    "Pokemon TCG 2020 SWSH Professor's Research F/A Trainer #201/202 PSA 9 Mint",
])
def test_other_sets_are_flagged(title):
    assert other_set_title(title) is True


@pytest.mark.parametrize("title", [
    "2023 POKEMON SVI EN-SCARLET & VIOLET #248 IRON TREADS EX PSA 10",
    "PSA 10 Gardevoir ex 245/198 Special Illustration Rare Scarlet & Violet Brand New",
    "2023 Pokemon Scarlet & Violet Illustration Rare Fidough #213 PSA 9 Card",
    "Miraidon ex 253/198 Scarlet & Violet Base Set Hyper Rare PSA 8",
    None,
])
def test_sv01_titles_are_not_flagged(title):
    assert other_set_title(title) is False


def test_other_set_title_is_a_mismatch_even_with_the_right_number():
    assert _match_confidence("2023 Pokemon SV1V Japanese Miraidon 253/198 PSA 10", "253") == "mismatch"
    assert _match_confidence("Miraidon ex 253/198 Scarlet & Violet PSA 10", "253") == "high"


def test_mismatch_rows_get_no_label():
    corpus = pd.DataFrame({
        "photo_id": ["a", "b"], "card_id": ["sv01-253"] * 2, "grader": ["PSA", "PSA"],
        "grade_raw": [10.0, 9.0], "grade_source": ["title", "title"], "raw_condition": [None, None],
        "label_source_rank": [3, 3], "match_confidence": ["high", "mismatch"],
    })
    assert build_labels(corpus).photo_id.tolist() == ["a"]
