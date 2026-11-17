import cv2
from cardlab.phash import from_hex, hamming, phash64, to_hex
from tests.cardlab.synth import render_card


def test_resized_and_recompressed_copies_stay_close():
    card = render_card(art_seed=1)
    small = cv2.resize(card, None, fx=0.3125, fy=0.3125, interpolation=cv2.INTER_AREA)   # s-l1600 -> s-l500
    ok, buf = cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert hamming(phash64(card), phash64(small)) <= 6
    assert hamming(phash64(card), phash64(cv2.imdecode(buf, cv2.IMREAD_COLOR))) <= 6


def test_different_art_is_far_and_hex_round_trips():
    a, b = phash64(render_card(art_seed=1)), phash64(render_card(art_seed=2))
    assert hamming(a, b) >= 16 and from_hex(to_hex(a)) == a and len(to_hex(a)) == 16
