import cv2
import numpy as np
import pytest

from pokeprice import config
from pokeprice.grade import grade_distribution
from pokeprice.vision import ocr
from pokeprice.vision.condition import condition_features, reference_profile
from pokeprice.vision.rectify import rectify

from .conftest import make_photo, make_slab


@pytest.mark.parametrize("angle", [4, -12, 25, 93])
def test_rectify_finds_card(charizard, angle):
    r = rectify(make_photo(charizard, angle))
    assert r.found and r.kind == "card"
    assert r.card.shape[:2] == (config.CARD_H, config.CARD_W)
    assert 0.3 < r.area_frac < 0.7
    assert 9 < r.px_per_mm < 13
    # The recovered card should look like the scan (in one of the two portrait orientations).
    ref = cv2.resize(charizard, (config.CARD_W, config.CARD_H)).astype(np.float32)
    err = min(np.abs(c.astype(np.float32) - ref).mean() for c in (r.card, cv2.rotate(r.card, cv2.ROTATE_180)))
    assert err < 25


def test_tight_crop_falls_back_to_whole_image(charizard):
    r = rectify(charizard)
    assert r.kind == "card" and r.card.shape[:2] == (config.CARD_H, config.CARD_W)


def test_clean_scan_measures_clean(pineco):
    f = condition_features(pineco, ref=reference_profile(pineco))
    assert f["corner_wear_max"] < 0.01 and f["edge_wear_max"] < 0.01
    assert f["centering_found"] == 1.0 and f["centering_lr"] < 52 and f["centering_tb"] < 52
    assert f["is_back"] == 0.0


def test_off_centre_card_is_measured(pineco):
    card = cv2.resize(pineco, (config.CARD_W, config.CARD_H))
    ref = reference_profile(card)
    base = condition_features(card, ref=ref)
    # Shift the print 8 px right and 6 px down inside the same outline.
    shifted = np.full_like(card, card[400, 12].tolist())
    shifted[6:, 8:] = card[:-6, :-8]
    f = condition_features(shifted, ref=ref)
    assert f["centering_lr"] > base["centering_lr"] + 12
    assert f["centering_tb"] > base["centering_tb"] + 8
    g = grade_distribution(f)
    assert g["expected"] < grade_distribution(base)["expected"]
    assert any("centering" in r for r in g["reasons"])


def test_whitening_raises_wear_and_lowers_grade(pineco):
    card = cv2.resize(pineco, (config.CARD_W, config.CARD_H))
    clean = condition_features(card)
    worn = card.copy()
    cv2.circle(worn, (14, 14), 9, (250, 250, 250), -1)               # whitened corner
    cv2.line(worn, (200, 4), (430, 4), (250, 250, 250), 2)            # whitening along the top edge
    f = condition_features(worn)
    assert f["corner_wear_max"] > clean["corner_wear_max"] + 0.05
    assert f["edge_wear_max"] > clean["edge_wear_max"] + 0.02
    assert grade_distribution(f)["expected"] < grade_distribution(clean)["expected"] - 1


def test_crease_caps_grade(pineco):
    card = cv2.resize(pineco, (config.CARD_W, config.CARD_H))
    creased = card.copy()
    cv2.line(creased, (90, 250), (540, 600), (245, 245, 245), 2)
    f = condition_features(creased)
    assert f["crease_score"] > 0.5
    assert grade_distribution(f)["expected"] < 5.5


def test_ocr_reads_collector_number(charizard):
    r = rectify(make_photo(charizard, 5), scale=2)
    texts = [t for t, _ in ocr.read_text(r.card)]
    assert ("6", "165") in ocr.parse_card_number(texts)


def test_slab_is_detected_and_label_read(charizard):
    r = rectify(make_photo(make_slab(charizard), 3, bg=(30, 30, 30)), scale=2)
    assert r.kind == "slab" and r.label is not None
    info = ocr.parse_slab_label([t for t, _ in ocr.read_text(r.label)])
    assert info["grader"] == "PSA" and info["grade"] == 10.0 and info["cert"] == "81234567"


@pytest.mark.parametrize(
    "texts,grader,grade",
    [
        (["2023 POKEMON 151", "CHARIZARD EX", "MINT 9", "PSA", "12345678"], "PSA", 9.0),
        (["NM-MT 8", "PSA", "98765432"], "PSA", 8.0),
        (["GEM MT", "10", "PSA"], "PSA", 10.0),
        (["CGC", "PRISTINE 10", "Charizard ex"], "CGC", 10.0),
        (["BECKETT", "9.5", "GEM MINT"], "BGS", 9.5),
    ],
)
def test_label_parsing(texts, grader, grade):
    info = ocr.parse_slab_label(texts)
    assert (info["grader"], info["grade"]) == (grader, grade)
