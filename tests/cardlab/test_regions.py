import cv2
import numpy as np
from cardlab.config import Settings
from cardlab.measure import measure_photo
from cardlab.pristine import from_image
from cardlab.regions import REGION_NAMES, SharpnessRefs, cut_regions, region_gradable, tile_row
from cardlab.register import register_photo
from tests.cardlab.synth import add_glare, place, render_card, to_asset, whiten_edge

S = Settings(_env_file=None)
REF = from_image(to_asset(render_card()))
REFS = SharpnessRefs("t", {}, {n: 1e-6 for n in REGION_NAMES})          # blur test always passes unless a test raises it


def _rows(image):
    reg = register_photo(image, REF, "unknown", S)
    meas = measure_photo(image, reg, REF, S)
    return reg, meas, {t.name: (t, tile_row(t, meas)) for t in cut_regions(image, reg, S)}


def test_nine_regions_at_native_size_with_masks():
    reg, _, rows = _rows(place(render_card(height_px=1232)).image)
    assert list(rows) == REGION_NAMES
    corner, _ = rows["corner_tl"]
    assert abs(corner.px - 172) <= 2 and corner.image.shape[:2] == corner.mask.shape
    assert 0.2 < corner.mask.mean() < 0.35                     # about a quarter of a corner tile is card
    edge, _ = rows["edge_t"]
    assert abs(edge.px - 74) <= 2 and abs(edge.image.shape[1] - 882) <= 2


def test_region_measurements_follow_the_defect():
    _, _, rows = _rows(place(whiten_edge(render_card(), "l", 0.3)).image)
    assert rows["edge_l"][1]["whitening_frac"] >= 0.2 and rows["edge_r"][1]["whitening_frac"] <= 0.05
    assert rows["surface_art"][1]["whitening_frac"] is None


def test_gradability_reasons():
    reg, meas, rows = _rows(place(render_card(height_px=1232)).image)
    ok = lambda name, **kw: region_gradable(rows[name][1], kw.get("q", reg.register_quality), kw.get("ppm", meas.px_per_mm), "sv01-253", REFS, S)
    assert ok("corner_tl") == (True, None)
    assert ok("corner_tl", q=0.5) == (False, "register")
    assert ok("corner_tl", ppm=6.0) == (False, "resolution")


def test_small_card_loses_its_edges_first():
    scene = place(render_card(height_px=720), canvas=(1200, 1200))             # 8.2 px/mm; edge band 43 px
    reg, meas, rows = _rows(scene.image)
    assert region_gradable(rows["edge_t"][1], reg.register_quality, meas.px_per_mm, None, REFS, S) == (False, "region_px")
    assert region_gradable(rows["corner_tl"][1], reg.register_quality, meas.px_per_mm, None, REFS, S)[0] is True


def test_glare_and_blur_are_per_region():
    scene = place(render_card())
    x0, y0 = scene.quad[0].astype(int)
    glared = add_glare(scene.image, (x0 + 180, y0 + 250, x0 + 700, y0 + 1000))    # covers most of surface_art
    reg, meas, rows = _rows(glared)
    g, reason = region_gradable(rows["surface_art"][1], reg.register_quality, meas.px_per_mm, None, REFS, S)
    assert g is False and reason.startswith("glare ")
    assert region_gradable(rows["corner_tl"][1], reg.register_quality, meas.px_per_mm, None, REFS, S)[0] is True
    reg, meas, rows = _rows(cv2.GaussianBlur(scene.image, (0, 0), 4))
    sharp_refs = SharpnessRefs("t", {}, {n: 10_000.0 for n in REGION_NAMES})
    assert region_gradable(rows["corner_tl"][1], reg.register_quality, meas.px_per_mm, None, sharp_refs, S) == (False, "blur")
