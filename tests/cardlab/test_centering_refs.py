import cv2, numpy as np
import pandas as pd
from cardlab import cli
from cardlab.centering import align_to_reference, borders_from_alignment, canon_warp
from cardlab.centering_refs import (CenteringRefs, build_back_reference, load_centering_refs,
                                    nominal_frame, save_centering_refs, strongest_step_mm)
from cardlab.config import Settings
from cardlab.geometry import warp_matrix
from cardlab.pristine import CANON_H, CANON_W
from cardlab.synth import place, render_card, render_miscut

def _canon(card): return cv2.resize(card, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)

def test_strongest_step_finds_synthetic_border():
    c = _canon(render_card())
    for side in "lrtb":
        assert abs(strongest_step_mm(c, side, (1.5, 3.5))[0] - 3.0) <= 0.1

def test_nominal_frame_is_median_and_symmetric():
    canons = [_canon(render_card(art_seed=i)) for i in range(3)] + [_canon(render_card(borders_mm=(2.6, 3.4, 3, 3)))]
    raw, sym, per = nominal_frame(canons)
    assert len(per) == 4 and all(abs(v - 3.0) <= 0.1 for v in raw)
    assert sym[0] == sym[1] and sym[2] == sym[3]

def test_back_reference_from_shifted_and_flipped_backs():
    rng = np.random.default_rng(0); canons = []
    for i in range(25):
        scene = place(render_miscut(tuple(rng.uniform(-0.6, 0.6, 2)), back=True), angle_deg=float(rng.uniform(-8, 8)))
        c = canon_warp(scene.image, scene.quad)
        canons.append(cv2.rotate(c, cv2.ROTATE_180) if i % 2 else c)
    back, sym, raw = build_back_reference(canons)
    assert back.shape == (CANON_H, CANON_W, 3) and all(abs(v - 4.0) <= 0.15 for v in raw)
    scene = place(render_miscut((0.8, -0.6), back=True))
    b = borders_from_alignment(align_to_reference(canon_warp(scene.image, scene.quad), back, sym), sym)
    t = scene.borders_mm
    assert abs(b[0] / (b[0] + b[1]) - t[0] / (t[0] + t[1])) <= 0.015

def test_save_load_roundtrip(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    assert load_centering_refs(s) is None
    refs = CenteringRefs((3.0,) * 4, (3.0,) * 4, _canon(render_card(back=True)), (4.0,) * 4, (4.0,) * 4, {"n_backs": 25})
    save_centering_refs(refs, s); got = load_centering_refs(s)
    assert got.front_frame_mm == (3.0,) * 4 and got.back_canon.shape == (CANON_H, CANON_W, 3) and got.report["n_backs"] == 25


def _floats(values) -> list[float]:
    """A quad (4x2) or warp (3x3) as the flat float list ``photo_columns`` writes."""
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def _back_scene(art_seed: int):
    """A synthetic back card and its placed scene (4 mm blue border)."""
    card = render_miscut((0.0, 0.0), back=True, art_seed=art_seed)
    return card, place(card)


def _write_back_photo(settings: Settings, photo_id: int, scene):
    """Write ``scene.image`` under the synthetic photos tree and return its path."""
    photo_dir = settings.cardlab_dir / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    path = photo_dir / f"back_{photo_id}.jpg"
    ok, buffer = cv2.imencode(".jpg", scene.image)
    assert ok
    path.write_bytes(buffer.tobytes())
    return path


def _measured_row(photo_id: int, local_path, px_per_mm: float = 14.0) -> dict:
    """One ``measured.parquet`` row passing every ``_back_canons`` filter."""
    return {
        "photo_id": str(photo_id),
        "local_path": str(local_path),
        "is_back": True,
        "ingest_ok": True,
        "duplicate_of": None,
        "register_quality": 1.0,
        "px_per_mm": px_per_mm,
        "match_confidence": "match",
    }


def _registered_row(photo_id: int, scene, card) -> dict:
    """One ``registered.parquet`` row carrying the geometry ``from_row`` needs."""
    quad = scene.quad.astype(np.float32)
    h, w = card.shape[:2]
    return {
        "photo_id": str(photo_id),
        "quad_xy": _floats(quad),
        "warp_matrix": _floats(warp_matrix(quad, (w, h))),
        "native_w": w,
        "native_h": h,
        "orientation": None,
        "aspect_error": 0.0,
    }


def test_back_canons_joins_registered_geometry(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.cardlab_dir.mkdir(parents=True, exist_ok=True)
    cards, scenes, paths = [], [], []
    for photo_id in range(2):
        card, scene = _back_scene(art_seed=photo_id)
        cards.append(card)
        scenes.append(scene)
        paths.append(_write_back_photo(settings, photo_id, scene))
    pd.DataFrame([_measured_row(i, paths[i]) for i in range(2)]).to_parquet(
        settings.measured_path, index=False
    )
    pd.DataFrame([_registered_row(i, scenes[i], cards[i]) for i in range(2)]).to_parquet(
        settings.registered_path, index=False
    )

    _, canons = cli._back_canons(settings, 10)
    assert len(canons) == 2
    for canon in canons:
        assert canon.shape == (CANON_H, CANON_W, 3)


def test_back_canons_skips_missing_photo_files(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.cardlab_dir.mkdir(parents=True, exist_ok=True)
    cards, scenes = [], []
    for photo_id in range(3):
        card, scene = _back_scene(art_seed=photo_id)
        cards.append(card)
        scenes.append(scene)
    present = [_write_back_photo(settings, i, scenes[i]) for i in range(2)]
    missing = settings.cardlab_dir / "photos" / "back_2.jpg"  # never written
    local_paths = [present[0], present[1], missing]
    pd.DataFrame([_measured_row(i, local_paths[i]) for i in range(3)]).to_parquet(
        settings.measured_path, index=False
    )
    pd.DataFrame([_registered_row(i, scenes[i], cards[i]) for i in range(3)]).to_parquet(
        settings.registered_path, index=False
    )

    stats: dict = {}
    _, canons = cli._back_canons(settings, 10, stats=stats)
    assert len(canons) == 2
    for canon in canons:
        assert canon.shape == (CANON_H, CANON_W, 3)
    assert stats["n_backs_missing_files"] == 1
