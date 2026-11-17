import subprocess, sys
import numpy as np
from cardlab.config import Settings
from cardlab.pristine import from_image
from cardlab.register import register_photo
from cardlab.segment import card_from_masks
from cardlab.synth import place_camera, place_in_slab, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeSegmenter, card_mask

V2 = Settings(_env_file=None, registration_rules="v2")
CARD = render_card(art_seed=3)
REF = from_image(to_asset(CARD))


def test_tilted_card_mask_gives_the_card_corners():
    scene = place_camera(CARD, pitch_deg=30)
    bg = np.ones(scene.image.shape[:2], bool)
    quad, holder, reason = card_from_masks([bg, card_mask(scene.image.shape, scene.quad)], scene.image.shape, V2)
    assert reason is None and holder == "none" and np.abs(quad - scene.quad).max() <= 3.0


def test_nested_masks_give_the_innermost_card_and_the_holder():
    scene = place_in_slab(CARD)
    masks = [card_mask(scene.image.shape, scene.holder_quad, radius_frac=0.02), card_mask(scene.image.shape, scene.quad)]
    quad, holder, reason = card_from_masks(masks, scene.image.shape, V2)
    assert reason is None and holder == "slab" and np.abs(quad - scene.quad).max() <= 3.0


def test_two_cards_side_by_side_are_a_lot():
    a = np.array([[100, 100], [600, 100], [600, 798], [100, 798]], np.float32)
    shape = (1000, 1400, 3)
    _, _, reason = card_from_masks([card_mask(shape, a), card_mask(shape, a + [700, 0])], shape, V2)
    assert reason == "multi_card"


def test_segmenter_only_runs_when_the_rules_fail():
    scene = place_camera(CARD, pitch_deg=5)
    seg = FakeSegmenter([card_mask(scene.image.shape, scene.quad)])
    r = register_photo(scene.image, REF, "unknown", V2, segmenter=seg)
    assert r.register_method == "rules" and seg.calls == 0


def test_segmenter_rescues_a_photo_the_rules_reject(monkeypatch):
    import cardlab.register as reg
    scene = place_camera(CARD, pitch_deg=20)
    monkeypatch.setattr(reg, "find_outer_quad", lambda img, s: (None, 0.0, 0.0, "aspect", "card"))
    seg = FakeSegmenter([card_mask(scene.image.shape, scene.quad)])
    r = register_photo(scene.image, REF, "unknown", V2, segmenter=seg)
    assert r.register_reason is None and r.register_method == "sam" and seg.calls == 1
    assert np.abs(r.quad - scene.quad).max() <= 3.0


def test_importing_segment_does_not_load_torch():
    code = "import sys, cardlab.segment, cardlab.register; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_slab_found_directly_reports_register_method_direct():
    r = register_photo(place_in_slab(CARD).image, REF, "slab", V2, grader_hint="PSA")
    assert r.register_method == "direct"
