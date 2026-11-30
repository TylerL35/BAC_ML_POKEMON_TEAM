"""Task 7: the set registry and per-set title matching."""
from cardlab.sets import (
    NON_SV_FOREIGN,
    SETS,
    SetInfo,
    foreign_set_title,
    title_set_ids,
)
from cardlab.sources import other_set_title

REV3B_FLAGGED = [
    "2023 POKEMON SVP EN-SV BLACK STAR PROMO #013 MIRAIDON PSA 10",
    "Pokemon Miraidon SVP 013 Sv: Scarlet & Violet Promo Holo PSA 9 English",
    "2025 POKEMON SVE EN-BASIC ENERGIES TINSEL HOLO #020 BASIC LIGHTNING ENERGY PSA 8",
    "2017 POKEMON SUN & MOON SECRET #163 METAL ENERGY PSA 8",
    "2014 Magnezone EX Pokemon XY Flashfire Card Holo #35 PSA 9 Mint",
]
REV3B_CLEAN = [
    "Revavroom 142/198 Promo Deck Exclusives Pokemon PSA 9",
    "Basic Fighting Energy 258/198 Scarlet & Violet Hyper Rare PSA 10",
]

PAL_ID = next(set_id for set_id, info in SETS.items() if info.code == "PAL")

EXTRA_TITLES = [
    *[f"Iono 001/001 {info.names[0]} PSA 10" for info in SETS.values()],
    *[f"Miraidon {info.code} EN PSA 10" for info in SETS.values()],
    "2023 Pokemon SV1V Japanese Miraidon 253/198 PSA 10",
    "Pokemon SWSH Sword & Shield Charizard PSA 9",
    "Korean Pokemon Miraidon 253/198 PSA 10",
]


def test_sv01_matches_old_rule_on_known_titles():
    for title in REV3B_FLAGGED + REV3B_CLEAN + EXTRA_TITLES:
        assert foreign_set_title(title, "sv01") == other_set_title(title), title


def test_own_set_not_foreign():
    title = "Iono 254/193 Paldea Evolved PSA 10"
    assert foreign_set_title(title, "sv01") is True
    assert foreign_set_title(title, PAL_ID) is False


def test_japanese_foreign_everywhere():
    for set_id in SETS:
        assert foreign_set_title("Iono 254/193 PAL JP PSA 10", set_id) is True


def test_title_set_ids_names_codes_and_foreign_parts():
    assert "sv01" in title_set_ids("Basic Fighting Energy 258/198 Scarlet & Violet")
    assert title_set_ids("Iono 254/193 Paldea Evolved PSA 10") == [PAL_ID]
    assert "sv01" in title_set_ids("Miraidon SVI EN PSA 10")
    assert title_set_ids("Iono 254/193 PSA 10") == []
    assert NON_SV_FOREIGN.search("Pokemon SWSH Charizard") is not None


def test_registry_covers_the_planned_sets():
    codes = {info.code for info in SETS.values()}
    assert {"SVI", "PAL", "OBF", "MEW", "PAR", "PAF", "TEF", "TWM", "SFA", "SCR", "SSP"} <= codes
    assert len(SETS) >= 16
    assert all(isinstance(info, SetInfo) and info.printed_total > 0 for info in SETS.values())
    assert SETS["sv01"].printed_total == 198
