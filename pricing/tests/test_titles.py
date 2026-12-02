import pytest

from pokeprice.titles import number_matches, parse_title


@pytest.mark.parametrize(
    "title,grader,grade",
    [
        ("PSA 10 Charizard ex 199/165 Pokemon 151 SIR GEM MINT", "PSA", 10),
        ("2023 Pokemon 151 Charizard ex #199 PSA GEM MT 10", "PSA", 10),
        ("Umbreon ex 161/131 Prismatic Evolutions BGS 9.5", "BGS", 9.5),
        ("CGC PRISTINE 10 Pikachu ex 238/191 Surging Sparks", "CGC", 10),
        ("Beckett 9 Mew ex 232/091 Paldean Fates", "BGS", 9),
        ("Charizard ex 199/165 151 NM", None, None),
        ("Charizard ex 199/165 PSA 10? Pack fresh", None, None),
        ("Charizard ex 199/165 PSA ready raw", None, None),
        ("Iono 269/193 PSA 9 MINT Paldea Evolved", "PSA", 9),
    ],
)
def test_grade_parsing(title, grader, grade):
    info = parse_title(title)
    assert info.grader == grader
    assert info.grade == grade
    assert info.is_graded == (grader is not None)


def test_number_is_not_read_as_grade():
    info = parse_title("Pikachu PSA 10 010/165")
    assert (info.number, info.total, info.grade) == ("10", "165", 10)
    info = parse_title("Mew ex 151/165 Pokemon 151 Double Rare")
    assert (info.number, info.total, info.is_graded) == ("151", "165", False)


@pytest.mark.parametrize(
    "title,field",
    [
        ("Pokemon 151 lot of 20 cards Charizard ex 199/165", "is_lot"),
        ("x4 Iono 185/193 playset", "is_lot"),
        ("Pokemon 151 Booster Box sealed", "is_sealed"),
        ("Charizard ex 199/165 custom proxy card", "is_fake"),
        ("Charizard ex 201/165 Japanese sv2a", "is_foreign"),
        ("Charizard ex 199/165 MISCUT error", "is_error"),
        ("Eevee 074/131 Master Ball reverse holo Prismatic", "master_ball"),
        ("Eevee 074/131 Poke Ball pattern Prismatic", "poke_ball"),
        ("Pikachu 173/165 prerelease stamped promo", "stamped"),
    ],
)
def test_flags(title, field):
    assert getattr(parse_title(title), field)


def test_clean_single_card_has_no_flags():
    info = parse_title("Charizard ex 199/165 Special Illustration Rare 151 Near Mint")
    assert info.is_single_english_card and not info.is_error
    assert info.raw_condition == 5


def test_raw_condition_worst_wins():
    assert parse_title("Charizard ex 199/165 creased, otherwise mint").raw_condition == 1
    assert parse_title("Charizard ex 199/165 LP").raw_condition == 4


def test_number_matches():
    assert number_matches(parse_title("Charizard ex 199/165"), "199", 165) is True
    assert number_matches(parse_title("Charizard ex 183/165"), "199", 165) is False
    assert number_matches(parse_title("Charizard ex 199/197"), "199", 165) is False
    assert number_matches(parse_title("Charizard ex SIR 151"), "199", 165) is None
    assert number_matches(parse_title("Pineco 001/198"), "1", 198) is True
    assert number_matches(parse_title("Pikachu SVP 027 promo"), "27", 102, "svp") is True
