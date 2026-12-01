"""Cardlab input format: every rule in cardlab.py is checked here."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from .conftest import has_data

pytestmark = pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")
EXAMPLE = Path(__file__).parent.parent / "docs" / "cardlab_example.json"


@pytest.fixture(scope="module")
def cat():
    from pokeprice.catalog import load_catalog

    return load_catalog()


@pytest.fixture
def ex():
    return json.loads(EXAMPLE.read_text())


def parse(obj, cat):
    from pokeprice.cardlab import parse_record

    return parse_record(obj, cat)


def test_example_file_is_valid(ex, cat):
    r = parse(ex, cat)
    assert r.card_id == "sv1-199" and r.source_card_id == "sv01-199"
    assert r.grade_probs == {8: 0.18, 9: 0.52, 10: 0.30}
    assert r.only_top_grades and r.expected_grade == pytest.approx(9.12)
    assert set(r.regions["front"]) == {
        "corner_tl", "corner_tr", "corner_bl", "corner_br", "edge_top", "edge_bottom", "edge_left", "edge_right",
        "surface_art"}
    assert r.regions["back"]["corner_bl"] == {"gradable": False, "whitening": None, "attention": None}
    assert r.centering == {"front": {"lr": 53.5, "tb": 56.0}, "back": {"lr": 51.0, "tb": None}}


@pytest.mark.parametrize("given,want", [
    ("sv01-001", "sv1-1"), ("sv01-199", "sv1-199"), ("sv03.5-006", "sv3pt5-6"), ("sv04.5-232", "sv4pt5-232"),
    ("sv06.5-001", "sv6pt5-1"), ("sv08.5-161", "sv8pt5-161"), ("sv10.5b-001", "zsv10pt5-1"),
    ("sv10.5w-001", "rsv10pt5-1"), ("svp-001", "svp-1"), ("sve-001", "sve-1"), ("SV01-199", "sv1-199"),
    ("sv1-199", "sv1-199"), ("sv3pt5-6", "sv3pt5-6"),
])
def test_card_id_mapping(given, want, cat):
    from pokeprice.cardlab import resolve_card_id

    assert resolve_card_id(given, cat) == want


def test_every_tcgdex_set_maps_to_a_catalog_set(cat):
    from pokeprice.cardlab import TCGDEX_TO_CATALOG

    assert set(TCGDEX_TO_CATALOG.values()) == set(cat.set_id)


@pytest.mark.parametrize("bad", ["sv01-999", "sv99-001", "swsh1-001", "199", 199, None])
def test_bad_card_ids_rejected(bad, cat):
    from pokeprice.cardlab import CardlabFormatError, resolve_card_id

    with pytest.raises(CardlabFormatError):
        resolve_card_id(bad, cat)


def _set(obj, path, value):
    d = obj
    for k in path[:-1]:
        d = d[k]
    if value is KeyError:
        del d[path[-1]]
    else:
        d[path[-1]] = value


@pytest.mark.parametrize("path,value,msg", [
    (["schema_version"], 2, "schema_version"),
    (["card_id"], KeyError, "card_id"),
    (["card_name"], "Charizard ex", "card_name"),
    (["typo_field"], 1, "unknown field"),
    (["grade_probabilities"], KeyError, "grade_probabilities"),
    (["grade_probabilities"], {}, "grade_probabilities"),
    (["grade_probabilities", "10"], 0.5, "sum to"),
    (["grade_probabilities", "9.5"], 0.0, "whole grade"),
    (["grade_probabilities", "11"], 0.0, "whole grade"),
    (["grade_probabilities", "9"], -0.1, "outside"),
    (["grade_probabilities", "9"], "0.52", "expected a number"),
    (["grade_probabilities", "9"], True, "expected a number"),
    (["predicted_grade"], 9.5, "predicted_grade"),
    (["predicted_grade"], True, "predicted_grade"),
    (["centering", "front", "lr"], 45.0, "outside"),
    (["centering", "front", "lr"], 101.0, "outside"),
    (["centering", "side"], {"lr": 50}, "centering"),
    (["centering", "front", "xy"], 50.0, "centering.front"),
    (["regions", "front", "corner_xx"], {"gradable": True}, "unknown region"),
    (["regions", "middle"], {}, "regions"),
    (["regions", "front", "corner_tl", "whitening"], 1.5, "outside"),
    (["regions", "front", "corner_tl", "gradable"], "yes", "gradable"),
    (["regions", "front", "corner_tl", "blur"], 0.1, "fields"),
    (["regions", "front", "surface_art", "whitening"], 0.1, "surface_art"),
    (["regions", "back", "corner_bl", "attention"], 0.0, "non-gradable"),
    (["regions", "front", "corner_tl", "attention"], 0.9, "attention shares"),
    (["listing_item_id"], "", "listing_item_id"),
])
def test_invalid_input_names_the_field(ex, cat, path, value, msg):
    from pokeprice.cardlab import CardlabFormatError

    obj = copy.deepcopy(ex)
    _set(obj, path, value)
    with pytest.raises(CardlabFormatError, match=msg):
        parse(obj, cat)


def test_probabilities_are_normalised_within_tolerance(ex, cat):
    ex["grade_probabilities"] = {"8": 0.2, "9": 0.5, "10": 0.305}
    r = parse(ex, cat)
    assert sum(r.grade_probs.values()) == pytest.approx(1.0)
    assert r.grade_probs[10] == pytest.approx(0.305 / 1.005)


def test_full_grade_range_is_accepted(ex, cat):
    ex["grade_probabilities"] = {str(g): 0.1 for g in range(1, 11)}
    r = parse(ex, cat)
    assert not r.only_top_grades and r.expected_grade == pytest.approx(5.5)


def test_minimal_record(cat):
    r = parse({"schema_version": 1, "card_id": "sv01-199", "grade_probabilities": {"10": 1.0}}, cat)
    assert r.regions == {} and r.centering == {} and r.grade_probs == {10: 1.0}


def test_features(ex, cat):
    from pokeprice.cardlab import FEATURE_COLUMNS, to_features

    f = to_features(parse(ex, cat))
    assert list(f) == FEATURE_COLUMNS and len(FEATURE_COLUMNS) == 48
    assert f["cl_p_le8"] == pytest.approx(0.18) and f["cl_p10"] == pytest.approx(0.30)
    assert f["cl_center_front_lr"] == 53.5 and np.isnan(f["cl_center_back_tb"])
    assert f["cl_front_corner_bl_whitening"] == 0.04 and f["cl_front_corner_bl_attention"] == 0.21
    assert np.isnan(f["cl_back_corner_bl_whitening"]) and np.isnan(f["cl_back_corner_bl_attention"])
    assert f["cl_front_surface_art_attention"] == 0.12 and "cl_front_surface_art_whitening" not in f
    assert f["cl_back_gradable_regions"] == 8.0 and f["cl_front_corner_whitening_max"] == 0.04
    # P(<=8) collects every grade at or below 8 when Cardlab gives them.
    ex["grade_probabilities"] = {"6": 0.1, "7": 0.1, "8": 0.1, "9": 0.3, "10": 0.4}
    assert to_features(parse(ex, cat))["cl_p_le8"] == pytest.approx(0.3)


def test_file_formats(ex, cat, tmp_path):
    from pokeprice.cardlab import CardlabFormatError, import_for_training, load_one, read_objects

    a = dict(ex, listing_item_id="v1|1|0")
    b = dict(ex, listing_item_id="v1|2|0", card_id="sv03.5-006", card_name="Charizard ex")
    (tmp_path / "one.json").write_text(json.dumps(a))
    (tmp_path / "many.json").write_text(json.dumps([a, b]))
    (tmp_path / "lines.jsonl").write_text(json.dumps(a) + "\n\n" + json.dumps(b) + "\n")
    (tmp_path / "notes.txt").write_text("ignored")
    assert load_one(tmp_path / "one.json", cat).card_id == "sv1-199"
    with pytest.raises(CardlabFormatError, match="exactly one"):
        load_one(tmp_path / "many.json", cat)
    assert len(read_objects(tmp_path)) == 5
    df, problems = import_for_training(tmp_path, cat)
    assert sorted(df.item_id) == ["v1|1|0", "v1|2|0"]
    assert any("more than once" in p for p in problems)
    assert dict(zip(df.item_id, df.cl_card_id)) == {"v1|1|0": "sv1-199", "v1|2|0": "sv3pt5-6"}
    (tmp_path / "broken.json").write_text("{not json")
    with pytest.raises(CardlabFormatError, match="not valid JSON"):
        read_objects(tmp_path / "broken.json")


def test_import_requires_item_id(ex, cat, tmp_path):
    from pokeprice.cardlab import import_for_training

    (tmp_path / "x.json").write_text(json.dumps(ex))
    df, problems = import_for_training(tmp_path / "x.json", cat)
    assert df.empty and "listing_item_id is required" in problems[0]


def test_card_name_check_ignores_accents_and_quotes(ex, cat):
    from pokeprice.cardlab import _norm_name

    assert _norm_name("Pok\u00e9mon  Center\u2019s") == _norm_name("pokemon center's")
    ex["card_name"] = "  TAROUNTULA "
    assert parse(ex, cat).card_id == "sv1-199"
