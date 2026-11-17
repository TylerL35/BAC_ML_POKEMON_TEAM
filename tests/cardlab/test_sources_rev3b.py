import pytest
from cardlab.sources import other_set_title


@pytest.mark.parametrize("title", [
    "2023 POKEMON SVP EN-SV BLACK STAR PROMO #013 MIRAIDON PSA 10",
    "Pokemon Miraidon SVP 013 Sv: Scarlet & Violet Promo Holo PSA 9 English",
    "2025 POKEMON SVE EN-BASIC ENERGIES TINSEL HOLO #020 BASIC LIGHTNING ENERGY PSA 8",
    "2017 POKEMON SUN & MOON SECRET #163 METAL ENERGY PSA 8",
    "2014 Magnezone EX Pokemon XY Flashfire Card Holo #35 PSA 9 Mint",
])
def test_more_other_sets_are_flagged(title):
    assert other_set_title(title) is True


@pytest.mark.parametrize("title", [
    "Revavroom 142/198 Promo Deck Exclusives Pokemon PSA 9",
    "Basic Fighting Energy 258/198 Scarlet & Violet Hyper Rare PSA 10",
])
def test_sv01_titles_stay_unflagged(title):
    assert other_set_title(title) is False
