# tests/cardlab/test_embed.py
import subprocess, sys
import cv2, numpy as np, pandas as pd, pytest
from cardlab.config import Settings
from cardlab.embed import KIND, DinoV3Encoder, ModelAccessError, edge_chunks, embed_photos, prepare_tile, region_vector
from cardlab.pipeline import photo_columns, process_photo
from cardlab.register import from_row
from cardlab.regions import REGION_NAMES, RegionTile
from cardlab.synth import place, render_card, two_cards
from tests.cardlab.fakes_stage2 import FakeEncoder


def _tile(name, h, w, card):
    mask = np.zeros((h, w), bool); mask[card] = True
    return RegionTile(name, (0, 0, 1, 1), (0, 0, w, h), min(h, w), np.full((h, w, 3), 200, np.uint8), mask)


def _area(p):
    return np.any(p != 128, axis=2)


def test_kinds_cover_every_region():
    assert set(KIND) == set(REGION_NAMES) and set(KIND.values()) == {"corner", "edge", "surface"}


def test_corners_and_edges_turn_to_one_orientation():
    H, L = slice(50, 100), slice(0, 50)
    for name, where in {"corner_tl": (H, H), "corner_tr": (H, L), "corner_bl": (L, H), "corner_br": (L, L)}.items():
        a = _area(prepare_tile(_tile(name, 100, 100, where)))
        assert a[50:, 50:].all() and not a[:50, :].any() and not a[:, :50].any(), name
    for name, shape, where in [("edge_t", (40, 300), (slice(20, 40), slice(None))), ("edge_b", (40, 300), (slice(0, 20), slice(None))),
                               ("edge_l", (300, 40), (slice(None), slice(20, 40))), ("edge_r", (300, 40), (slice(None), slice(0, 20)))]:
        a = _area(prepare_tile(_tile(name, *shape, where)))
        assert a.shape == (40, 300) and a[20:, :].all() and not a[:20, :].any(), name


def test_edges_are_cut_into_squares():
    strip = (np.arange(74 * 882 * 3) % 251).astype(np.uint8).reshape(74, 882, 3)
    chunks = edge_chunks(strip)
    assert len(chunks) == 12 and all(c.shape == (74, 74, 3) for c in chunks)
    assert np.array_equal(chunks[0], strip[:, :74]) and np.array_equal(chunks[-1], strip[:, -74:])


def test_region_vectors_are_unit_length():
    enc = FakeEncoder()
    assert abs(np.linalg.norm(region_vector(_tile("edge_t", 40, 300, (slice(20, 40), slice(None))), enc)) - 1) < 1e-5 and enc.n_images == 8


def test_embed_photos_caches_and_skips_what_cannot_be_graded(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path); s.photos_dir.mkdir(parents=True)
    rows, tiles = [], []
    for pid, img in {"good": place(render_card()).image, "lot": two_cards()}.items():
        path = s.photos_dir / f"{pid}.png"; cv2.imwrite(str(path), img)
        res = process_photo(img, None, "unknown", s)
        rows.append({"photo_id": pid, "sha256": pid, "local_path": str(path), **photo_columns(res)})
        tiles += [{"photo_id": pid, "tile_name": t["tile_name"], "gradable": True} for t in res.tiles]
    photos, tiles = pd.DataFrame(rows), pd.DataFrame(tiles, columns=["photo_id", "tile_name", "gradable"])
    assert from_row(photos.iloc[0]).native_h == rows[0]["native_h"]
    enc = FakeEncoder()
    index = embed_photos(photos, tiles, enc, s)
    assert sorted(index.tile_name) == sorted(REGION_NAMES) and set(index.photo_id) == {"good"}
    before = enc.n_images
    assert len(embed_photos(photos, tiles, enc, s)) == 9 and enc.n_images == before


def test_gated_model_gives_a_clear_stop(monkeypatch):
    import transformers
    def refuse(*a, **k):
        raise OSError("401 Client Error: gated repo")
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", refuse)
    with pytest.raises(ModelAccessError, match="huggingface-cli login"):
        DinoV3Encoder("facebook/dinov3-convnext-tiny-pretrain-lvd1689m").embed([np.zeros((64, 64, 3), np.uint8)])


def test_importing_cardlab_does_not_load_torch():
    code = "import sys, cardlab.embed, cardlab.scorer, cardlab.score_listing; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
