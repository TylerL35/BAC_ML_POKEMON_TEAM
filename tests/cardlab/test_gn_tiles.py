"""GraderNet Task 2: reference-paired token images, the ring mask, augmentation, cache.

Everything here is offline: the photos are ``synth.place`` scenes whose ground-truth
quad gives the registration, and the "pristine" canon is the same fixture art in the
1024 x 1430 canon frame. The alignment test pins which way ``ctr_affine`` is applied
(the reference-canon -> photo-canon map ``cardlab recenter`` stores is applied
directly, not inverted).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.centering import align_to_reference, canon_warp
from typer.testing import CliRunner

from cardlab.config import Settings
from cardlab.embed import prepare_tile
from cardlab.geometry import native_size
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_tiles import (
    INPUT_PX,
    RING_MM,
    TokenCache,
    build_cache,
    holder_augment,
    reference_canon,
    ring_px,
    to_square,
    token_images,
)
from cardlab.regions import RegionTile, cut_regions
from cardlab.register import from_row
from cardlab.synth import place, place_in_slab, render_card, to_asset

#: the card is 88 mm tall; ``canonical_box`` fractions are fractions of that.
CARD_H_MM = 88.0
#: the reference's own frame position, in mm (``render_card`` draws 3 mm borders).
FRAME_MM = (3.0, 3.0, 3.0, 3.0)
#: px of the fixture card's face that a shift is applied by, in the alignment test.
SHIFT_PX = 20
#: the ``ctr_affine`` of a photo whose artwork needs no correction (2 x 3, flat).
IDENTITY_AFFINE = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def structured_card() -> np.ndarray:
    """``synth.render_card`` plus a few high-contrast marks in the art window.

    ``render_card``'s art is blurred noise: fine for pixels, but ECC cannot recover a
    translation from noise alone (any affine fits it), so the alignment test needs
    real edges and corners to lock onto.
    """
    card = render_card(art_seed=3, height_px=1232).copy()
    h, w = card.shape[:2]
    cv2.circle(card, (int(0.30 * w), int(0.42 * h)), int(0.11 * h), (255, 255, 255), -1)
    cv2.rectangle(
        card,
        (int(0.58 * w), int(0.60 * h)),
        (int(0.78 * w), int(0.74 * h)),
        (20, 20, 20),
        -1,
    )
    cv2.line(
        card,
        (int(0.22 * w), int(0.66 * h)),
        (int(0.50 * w), int(0.52 * h)),
        (0, 0, 0),
        9,
    )
    return card


CARD = render_card(art_seed=3, height_px=1232)
SCENE = place(CARD, seed=0)
SLAB_SCENE = place_in_slab(CARD, glare=False)
#: the fixture art in the pristine canon frame: the "perfect copy" of the clean scene.
ART_CANON = canon_warp(SCENE.image, SCENE.quad)
#: the structured card only for the alignment test, where ECC needs real edges.
ALIGN_CARD = structured_card()
ALIGN_SCENE = place(ALIGN_CARD, seed=0)
ALIGN_CANON = canon_warp(ALIGN_SCENE.image, ALIGN_SCENE.quad)


# ---------------------------------------------------------------- helpers
def settings(root=None) -> Settings:
    """A Settings whose data root is ``root`` (a read-only throwaway by default)."""
    data_root = Path(root) if root is not None else Path("/nonexistent/cardlab-gn-tiles")
    return Settings(_env_file=None, data_root=data_root)


def reg_row(scene, **extra) -> dict:
    """A registration row from a scene's ground-truth quad (the columns ``from_row`` needs)."""
    width, height = native_size(scene.quad)
    row = {
        "photo_id": "p1",
        "quad_xy": [float(v) for v in np.asarray(scene.quad, np.float64).reshape(-1)],
        "native_w": width,
        "native_h": height,
        "is_back": False,
    }
    row.update(extra)
    return row


def token(
    tile_name: str,
    side: str = "front",
    local_path: str = "/offline/photos/p1.png",
    holder: str = "none",
) -> TokenRef:
    return TokenRef(
        photo_id="p1",
        sha256="sha_p1",
        local_path=local_path,
        tile_name=tile_name,
        side=side,
        holder=holder,
        quality=(1.0, 0.0, 14.0),
    )


def photo_tile(scene, name: str = "corner_tl") -> RegionTile:
    """The named region tile cut from ``scene``'s photo at native resolution."""
    tiles = cut_regions(scene.image, from_row(reg_row(scene)), settings())
    return {tile.name: tile for tile in tiles}[name]


def tile_height_mm(tile: RegionTile) -> float:
    """The tile box's height in mm: its canonical box is a fraction of the 88 mm card."""
    return (tile.canonical_box[3] - tile.canonical_box[1]) * CARD_H_MM


def far_outside_pixels(img: np.ndarray) -> np.ndarray:
    """An 8 x 8 corner of a prepared ``corner_tl`` square, ~6 mm outside the card."""
    return img[:8, :8]


def edge_position(img: np.ndarray) -> int:
    """The x column carrying the strongest vertical edge (the card's left border)."""
    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 3.0)
    profile = np.abs(np.diff(grey.astype(np.float64), axis=1)).mean(axis=0)
    return int(np.argmax(profile))


def best_shift_x(reference: np.ndarray, photo: np.ndarray, radius: int = 80) -> int:
    """The integer x shift of ``reference`` that best matches ``photo``.

    Both images are blurred before the comparison so the match surface is smooth:
    the fixture art is high-frequency, and unblurred per-pixel differences have many
    local minima a pixel apart. A small inset avoids the warp border.
    """
    ref = cv2.GaussianBlur(
        cv2.cvtColor(np.asarray(reference), cv2.COLOR_BGR2GRAY), (0, 0), 3.0
    ).astype(np.float64)
    pic = cv2.GaussianBlur(
        cv2.cvtColor(np.asarray(photo), cv2.COLOR_BGR2GRAY), (0, 0), 3.0
    ).astype(np.float64)
    height, width = ref.shape
    x0, x1 = radius, width - radius
    y0, y1 = radius, height - radius
    scores = [
        float(np.mean(np.abs(ref[y0:y1, x0 + s:x1 + s] - pic[y0:y1, x0:x1])))
        for s in range(-radius, radius + 1)
    ]
    return int(np.argmin(scores)) - radius


def shifted_card(card: np.ndarray, dx_px: int) -> np.ndarray:
    """``card`` with its printed content moved ``dx_px`` right inside the same outline."""
    pad = abs(dx_px) + 10
    padded = cv2.copyMakeBorder(card, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(205, 205, 205))
    height, width = card.shape[:2]
    return padded[pad:pad + height, pad - dx_px:pad - dx_px + width].copy()


def shifted_scene_and_affine(dx: int = SHIFT_PX):
    """A miscut scene plus the ``align_to_reference`` affine for it (ref -> photo)."""
    scene = place(shifted_card(ALIGN_CARD, dx), seed=0)
    alignment = align_to_reference(canon_warp(scene.image, scene.quad), ALIGN_CANON, FRAME_MM)
    return scene, alignment.affine


def bag_with(tokens: list[TokenRef]) -> Bag:
    return Bag(
        group=1,
        card_id="sv01-001",
        card_set_id="sv01",
        grade=9.0,
        fold=0,
        train_only=False,
        tokens=tokens,
        measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )


def bag_with_missing_file() -> Bag:
    return bag_with([token("corner_tl", local_path="/offline/photos/gone.png")])


# ---------------------------------------------------------------- reference pairing
def test_reference_tile_matches_photo_tile_on_clean_scene():
    ti = token_images(token("corner_tl", "front"), SCENE.image, reg_row(SCENE), ART_CANON, None, settings())
    assert ti.ref_available and np.mean(np.abs(ti.photo[0].astype(int) - ti.ref[0].astype(int))) < 12


def test_alignment_direction():
    # art shifted 20 px right inside the card; the affine from align_to_reference
    shifted_photo, affine = shifted_scene_and_affine(dx=SHIFT_PX)
    ref = reference_canon(ALIGN_CANON, affine)
    assert best_shift_x(ref, canon_warp(shifted_photo.image, shifted_photo.quad)) == 0


def test_edge_tokens_have_matching_chunk_lists():
    ti = token_images(token("edge_t", "front"), SCENE.image, reg_row(SCENE), ART_CANON, None, settings())
    assert len(ti.photo) == len(ti.ref) > 1 and ti.photo[0].shape == (INPUT_PX, INPUT_PX, 3)


def test_missing_reference_is_flagged_not_fatal():
    ti = token_images(token("corner_tl", "front"), SCENE.image, reg_row(SCENE), None, None, settings())
    assert not ti.ref_available and (ti.ref[0] == 128).all()


def test_back_token_uses_the_back_canon_and_is_never_aligned():
    row = reg_row(SCENE, ctr_method="align", ctr_affine=IDENTITY_AFFINE)
    ti = token_images(token("corner_tl", "back"), SCENE.image, row, None, ART_CANON, settings())
    assert ti.ref_available and not ti.ref_aligned


def test_aligned_front_is_flagged():
    ti = token_images(
        token("corner_tl", "front"),
        SCENE.image,
        reg_row(SCENE, ctr_method="align", ctr_affine=IDENTITY_AFFINE),
        ART_CANON,
        None,
        settings(),
    )
    assert ti.ref_aligned and ti.ref_available


# ---------------------------------------------------------------- ring mask
def test_ring_keeps_half_mm_outside():
    t = photo_tile(SCENE)
    r = ring_px(t, 0.5)
    assert r == round(0.5 * t.px / tile_height_mm(t)) and r >= 1


def test_ring_keeps_half_mm_outside_on_every_region():
    """Every region's ring is >= 1 px and is the mm-true width on its height axis.

    ``native_box`` height is the pixel axis that ``tile_height_mm`` measures, so this
    holds for the full-height ``edge_l``/``edge_r`` strips and the wide ``surface_art``
    too, not just the square corners.
    """
    tiles = {
        tile.name: tile
        for tile in cut_regions(SCENE.image, from_row(reg_row(SCENE)), settings())
    }
    assert set(tiles) == {
        "corner_tl", "corner_tr", "corner_bl", "corner_br",
        "edge_t", "edge_b", "edge_l", "edge_r", "surface_art",
    }
    for name, tile in tiles.items():
        px_per_mm = (tile.native_box[3] - tile.native_box[1]) / tile_height_mm(tile)
        r = ring_px(tile, RING_MM)
        assert r >= 1, name
        assert abs(r - RING_MM * px_per_mm) <= 0.5, name
        assert r == max(1, round(RING_MM * px_per_mm)), name


def test_outside_ring_is_grey():
    ti = token_images(token("corner_tl", "front"), SLAB_SCENE.image, reg_row(SLAB_SCENE), ART_CANON, None, settings())
    assert (far_outside_pixels(ti.photo[0]) == 128).all()   # slab plastic beyond the ring is gone


def test_ring_keeps_photo_pixels_that_prepare_tile_would_grey():
    """The ring dilates the card mask, so pixels just outside it survive as photo pixels."""
    without = token_images(token("corner_tl", "front"), SCENE.image, reg_row(SCENE), ART_CANON, None, settings(), ring_mm=0.0)
    with_ring = token_images(token("corner_tl", "front"), SCENE.image, reg_row(SCENE), ART_CANON, None, settings(), ring_mm=RING_MM)
    grey_without = np.all(without.photo[0] == 128, axis=2)
    grey_with_ring = np.all(with_ring.photo[0] == 128, axis=2)
    assert grey_with_ring.sum() < grey_without.sum()


# ---------------------------------------------------------------- squares
def test_to_square_pads_centred_with_grey_then_resizes():
    strip = np.full((40, 100, 3), 10, np.uint8)
    out = to_square(strip, 64)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert (out[0, :8] == 128).all() and (out[-1, -1] == 128).all()


# ---------------------------------------------------------------- holder augmentation
def test_holder_augment_keeps_shape_and_geometry():
    tile_img = prepare_tile(photo_tile(SCENE))
    out = holder_augment(tile_img, False, np.random.default_rng(1))
    assert out.shape == tile_img.shape and edge_position(out) == edge_position(tile_img)


def test_holder_augment_fires_at_the_documented_rates_without_moving_geometry():
    tile_img = prepare_tile(photo_tile(SCENE))
    edge = edge_position(tile_img)
    for is_slab, low, high in ((False, 0.15, 0.45), (True, 0.05, 0.35)):
        changed = 0
        for seed in range(200):
            out = holder_augment(tile_img, is_slab, np.random.default_rng(seed))
            assert out.shape == tile_img.shape and out.dtype == np.uint8
            assert edge_position(out) == edge
            changed += not np.array_equal(out, tile_img)
        assert low < changed / 200 < high


# ---------------------------------------------------------------- cache
def test_missing_photo_yields_no_tokens(tmp_path):
    counts = build_cache([bag_with_missing_file()], settings(tmp_path), tmp_path / "c")
    assert counts["missing_photo"] == 1 and counts["tokens"] == 0


def test_cache_roundtrip(tmp_path):
    ti = token_images(token("corner_tl", "front"), SCENE.image, reg_row(SCENE), ART_CANON, None, settings())
    c = TokenCache(tmp_path)
    c.put("p1", "corner_tl", ti)
    got = c.get("p1", "corner_tl")
    assert got.ref_aligned == ti.ref_aligned and np.abs(got.photo[0].astype(int) - ti.photo[0]).max() <= 8


def test_cache_returns_none_for_an_unknown_tile(tmp_path):
    ti = token_images(token("corner_tl", "front"), SCENE.image, reg_row(SCENE), ART_CANON, None, settings())
    c = TokenCache(tmp_path)
    c.put("p1", "corner_tl", ti)
    assert c.get("p2", "corner_tl") is None and c.get("p1", "edge_t") is None


def test_build_cache_writes_every_token_of_one_photo(tmp_path):
    st = settings(tmp_path)
    photo = st.photos_dir / "p1.png"
    photo.parent.mkdir(parents=True)
    cv2.imwrite(str(photo), SCENE.image)
    (st.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(st.pristine_dir / "sv01" / "001.webp"), to_asset(CARD))
    st.dataset_dir.mkdir(parents=True)
    row = reg_row(
        SCENE,
        ctr_side="front",
        ctr_method="align",
        ctr_affine=IDENTITY_AFFINE,
        local_path=str(photo),
    )
    pd.DataFrame([row]).to_parquet(st.measured_path, index=False)

    bag = bag_with([token("corner_tl", local_path=str(photo)),
                    token("surface_art", local_path=str(photo))])
    counts = build_cache([bag], st, tmp_path / "c")

    assert counts == {"photos": 1, "tokens": 2, "missing_photo": 0, "uncuttable": 0, "no_reference": 0}
    got = TokenCache(tmp_path / "c").get("p1", "surface_art")
    assert got is not None and got.ref_available and got.ref_aligned


# ---------------------------------------------------------------- cli
def test_gn_cache_cli_without_a_manifest_exits_cleanly(tmp_path, monkeypatch):
    from cardlab import cli

    monkeypatch.setattr(cli, "get_settings", lambda: settings(tmp_path))
    result = CliRunner().invoke(cli.app, ["gn-cache"])
    assert result.exit_code == 1 and "run `cardlab dataset` first" in result.output


def test_gn_cache_cli_caches_the_manifest_bags(tmp_path, monkeypatch):
    from cardlab import cli

    st = settings(tmp_path)
    photo = st.photos_dir / "p1.png"
    photo.parent.mkdir(parents=True)
    cv2.imwrite(str(photo), SCENE.image)
    (st.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(st.pristine_dir / "sv01" / "001.webp"), to_asset(CARD))
    row = reg_row(
        SCENE,
        photo_id="p1",
        sha256="sha_p1",
        local_path=str(photo),
        tile_name="corner_tl",
        is_back=False,
        gradable=True,
        holder="slab",
        sharpness=0.01,
        glare_frac=0.0,
        px_per_mm=14.0,
        card_id="sv01-001",
        card_set_id="sv01",
        group=1,
        fold=0,
        train_only=False,
        label_lo=9.0,
        label_hi=9.0,
        label_source_rank=1,
        ctr_side="front",
        ctr_method="align",
        ctr_affine=IDENTITY_AFFINE,
    )
    st.dataset_dir.mkdir(parents=True)
    pd.DataFrame([row]).to_parquet(st.dataset_dir / "manifest.parquet", index=False)

    monkeypatch.setattr(cli, "get_settings", lambda: st)
    result = CliRunner().invoke(cli.app, ["gn-cache", "--workers", "1"])

    assert result.exit_code == 0, result.output
    assert "tokens: 1" in result.output and "missing_photo: 0" in result.output
    # the brief's cache location: ``cardlab_dir / "gn_cache"``, not ``dataset/gn_cache``
    assert f"cache: {st.cardlab_dir / 'gn_cache'}" in result.output
    assert TokenCache(st.cardlab_dir / "gn_cache").get("p1", "corner_tl") is not None
