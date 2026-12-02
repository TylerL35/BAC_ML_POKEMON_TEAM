"""``TokenCache.get`` reads and decodes only the one tile it returns.

The old ``get`` loaded every array of the photo's npz and JPEG-decoded every tile
of that photo, so a step asking for the tokens of one photo decoded each photo
once per tile. These tests pin the two properties that matter: the bytes returned
are the same as the whole-file path's, and only the asked-for tile is decoded.
"""
from __future__ import annotations

import numpy as np
import pytest

from cardlab import gn_tiles
from cardlab.gn_tiles import INPUT_PX, TokenCache, TokenImages


def _square(seed: int, channel_shift: int = 0) -> np.ndarray:
    """A deterministic ``INPUT_PX`` BGR square that survives a JPEG round trip."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(INPUT_PX, INPUT_PX, 3), dtype=np.uint8)
    image[0, 0] = (channel_shift, 0, 0)
    return image


def _images(name: str, count: int, seed: int) -> TokenImages:
    """``count`` distinct photo/ref pairs, so a mix-up between tiles shows up."""
    return TokenImages(
        photo=[_square(seed + 2 * j) for j in range(count)],
        ref=[_square(seed + 2 * j + 1) for j in range(count)],
        ref_available=count > 0,
        ref_aligned=count > 1,
    )


def _cached(cache: TokenCache, photo_id: str) -> dict[str, TokenImages]:
    """Three tiles of differing chunk counts, written through ``put``."""
    tiles = {"corner_tl": _images("corner_tl", 1, 11), "edge_t": _images("edge_t", 2, 21)}
    tiles["surface_art"] = _images("surface_art", 3, 31)
    for name, images in tiles.items():
        cache.put(photo_id, name, images)
    return tiles


def _by_hand(path) -> dict[str, TokenImages]:
    """Rebuild every tile's images from the npz, reading the buffers directly."""
    with np.load(path, allow_pickle=False) as data:
        names = [str(name) for name in data["names"]]
        counts = data["counts"]
        available = data["ref_available"]
        aligned = data["ref_aligned"]
        tiles: dict[str, TokenImages] = {}
        for index, name in enumerate(names):
            count = int(counts[index])

            def decode(prefix: str) -> np.ndarray:
                planes = [
                    gn_tiles._decode(data[f"{prefix}_{channel}"])
                    for channel in range(gn_tiles._CHANNELS)
                ]
                return np.dstack(planes)

            tiles[name] = TokenImages(
                photo=[decode(f"p_{index}_{j}") for j in range(count)],
                ref=[decode(f"r_{index}_{j}") for j in range(count)],
                ref_available=bool(available[index]),
                ref_aligned=bool(aligned[index]),
            )
    return tiles


def test_get_matches_the_whole_file_read_for_every_tile(tmp_path):
    cache = TokenCache(tmp_path)
    tiles = _cached(cache, "photo:1:0")
    expected = _by_hand(cache._path("photo:1:0"))
    assert sorted(expected) == sorted(tiles)

    for name in tiles:
        got = cache.get("photo:1:0", name)
        assert got is not None, name
        assert got.ref_available == expected[name].ref_available
        assert got.ref_aligned == expected[name].ref_aligned
        assert len(got.photo) == len(expected[name].photo) == len(tiles[name].photo)
        assert len(got.ref) == len(expected[name].ref)
        for mine, theirs in zip(got.photo, expected[name].photo, strict=True):
            assert np.array_equal(mine, theirs)
        for mine, theirs in zip(got.ref, expected[name].ref, strict=True):
            assert np.array_equal(mine, theirs)


def test_get_decodes_only_the_tile_it_returns(tmp_path, monkeypatch):
    cache = TokenCache(tmp_path)
    tiles = _cached(cache, "photo:1:0")
    with np.load(cache._path("photo:1:0"), allow_pickle=False) as data:
        names = [str(name) for name in data["names"]]
        counts = data["counts"]
    index = names.index("edge_t")
    count = int(counts[index])

    decoded: list[str] = []
    real_decode_image = gn_tiles._decode_image

    def counting_decode_image(arrays, prefix):
        decoded.append(prefix)
        return real_decode_image(arrays, prefix)

    monkeypatch.setattr(gn_tiles, "_decode_image", counting_decode_image)
    got = cache.get("photo:1:0", "edge_t")

    assert got is not None and len(got.photo) == len(got.ref) == count
    expected_prefixes = [
        f"{kind}_{index}_{j}" for kind in ("p", "r") for j in range(count)
    ]
    assert sorted(decoded) == sorted(expected_prefixes)
    assert len(decoded) == 2 * count < sum(2 * int(c) for c in counts)


def test_get_is_none_when_absent_unknown_or_truncated(tmp_path):
    cache = TokenCache(tmp_path)
    _cached(cache, "photo:1:0")

    assert cache.get("photo:2:0", "corner_tl") is None
    assert cache.get("photo:1:0", "no_such_tile") is None

    path = cache._path("photo:1:0")
    truncated = path.with_name("truncated.npz")
    raw = path.read_bytes()
    truncated.write_bytes(raw[: len(raw) // 2])
    broken = TokenCache(tmp_path / "truncated-root")
    broken.root.mkdir()
    (broken.root / path.name).write_bytes(truncated.read_bytes())

    for name in ("corner_tl", "edge_t", "surface_art"):
        assert broken.get("photo:1:0", name) is None

    # A file that opens but lacks the buffers of one tile reads as "not cached" for
    # that tile only.
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays.pop("p_1_0_0")
    stripped = TokenCache(tmp_path / "stripped-root")
    stripped.root.mkdir()
    np.savez(stripped.root / path.name, **arrays)
    assert stripped.get("photo:1:0", "edge_t") is None
    assert stripped.get("photo:1:0", "corner_tl") is not None


def test_put_still_merges_after_the_get_change(tmp_path):
    cache = TokenCache(tmp_path)
    cache.put("photo:1:0", "corner_tl", _images("corner_tl", 1, 11))
    cache.put("photo:1:0", "edge_t", _images("edge_t", 2, 21))

    with np.load(cache._path("photo:1:0"), allow_pickle=False) as data:
        assert sorted(str(name) for name in data["names"]) == ["corner_tl", "edge_t"]

    for name, count in (("corner_tl", 1), ("edge_t", 2)):
        got = cache.get("photo:1:0", name)
        assert got is not None and len(got.photo) == len(got.ref) == count

    # Re-putting a tile keeps the other tile in the merged file.
    cache.put("photo:1:0", "corner_tl", _images("corner_tl", 2, 41))
    edge = cache.get("photo:1:0", "edge_t")
    corner = cache.get("photo:1:0", "corner_tl")
    assert edge is not None and len(edge.photo) == 2
    assert corner is not None and len(corner.photo) == 2
    assert np.array_equal(corner.photo[1], _by_hand(cache._path("photo:1:0"))["corner_tl"].photo[1])
