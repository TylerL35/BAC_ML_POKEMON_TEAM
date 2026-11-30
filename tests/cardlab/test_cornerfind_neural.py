"""Task 5: inference, the rules gates and the registration hook."""
import cv2
import numpy as np
import pandas as pd
import pytest

from cardlab import register
from cardlab.config import Settings
from cardlab.cornerfind import CornerPrediction, quad_gate_reason
from cardlab.pipeline import run
from cardlab.register import register_photo
from cardlab.synth import place, render_card


def settings_off() -> Settings:
    return Settings(_env_file=None, corner_net="off")


def settings_mode(mode: str) -> Settings:
    return Settings(_env_file=None, corner_net=mode)


class FakeFinder:
    name = "fake"
    checkpoint = "fake"

    def __init__(self, quad, n_cards=1, in_frame=(True, True, True, True), holder="none"):
        self.quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        self.n_cards = n_cards
        self.in_frame = np.asarray(in_frame, dtype=bool)
        self.holder = holder
        self.calls = 0

    def predict(self, img):
        self.calls += 1
        return CornerPrediction(self.quad.copy(), self.holder, self.n_cards, self.in_frame, 1.0)


@pytest.fixture(scope="module")
def scene():
    return place(render_card(art_seed=1), canvas=(1800, 1800))


def gt(s):
    return s.quad


def registration_equal(a, b) -> bool:
    if a.quad is None or b.quad is None:
        return a.quad is None and b.quad is None and a.register_reason == b.register_reason
    return (
        np.allclose(a.quad, b.quad)
        and a.holder == b.holder
        and a.register_method == b.register_method
        and a.register_reason == b.register_reason
    )


def max_corner_px(a, b) -> float:
    return float(np.max(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1)))


def test_off_is_unchanged(scene):
    a = register_photo(scene.image, None, "unknown", settings_off())
    b = register_photo(
        scene.image, None, "unknown", settings_off(), corner_finder=FakeFinder(gt(scene))
    )
    assert registration_equal(a, b)


def test_fallback_rescues_rules_failure(monkeypatch, scene):
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("aspect", "unknown"))
    r = register_photo(
        scene.image, None, "unknown", settings_mode("fallback"), corner_finder=FakeFinder(gt(scene))
    )
    assert r.register_method == "net" and r.register_reason is None
    assert max_corner_px(r.quad, scene.quad) < 1.5


def test_fallback_skips_hard_reasons(monkeypatch, scene):
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("cut_off", "unknown"))
    finder = FakeFinder(gt(scene))
    register_photo(
        scene.image, None, "unknown", settings_mode("fallback"), corner_finder=finder
    )
    assert finder.calls == 0


def test_net_reports_multi_card(scene):
    r = register_photo(
        scene.image, None, "unknown", settings_mode("first"),
        corner_finder=FakeFinder(gt(scene), n_cards=2),
    )
    assert r.register_reason == "multi_card" and r.quad is None


def test_net_reports_cut_off(monkeypatch, scene):
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("cut_off", "unknown"))
    r = register_photo(
        scene.image, None, "unknown", settings_mode("first"),
        corner_finder=FakeFinder(gt(scene), in_frame=[True, False, True, True]),
    )
    assert r.register_reason == "cut_off" and r.quad is None


def test_net_quad_failing_gate_keeps_rules_result(monkeypatch):
    bad = np.array([[300.0, 300.0], [900.0, 300.0], [900.0, 780.0], [300.0, 780.0]])
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("area", "unknown"))
    image = np.full((1200, 1200, 3), 90, np.uint8)
    r = register_photo(
        image, None, "unknown", settings_mode("fallback"), corner_finder=FakeFinder(bad)
    )
    assert r.register_reason == "area" and r.quad is None


def test_quad_gate_reason_matches_rules_thresholds():
    convex = np.array([[590, 470], [1210, 470], [1210, 1330], [590, 1330]], np.float32)
    touching = np.array([[0, 500], [600, 500], [600, 1300], [0, 1300]], np.float32)
    assert quad_gate_reason(convex, (1800, 1800), Settings(_env_file=None)) is None
    assert quad_gate_reason(touching, (1800, 1800), Settings(_env_file=None)) == "cut_off"


def _tiny_corpus(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path, corner_net="fallback")
    settings.photos_dir.mkdir(parents=True)
    rows = []
    for i in range(2):
        path = settings.photos_dir / f"p{i}.png"
        cv2.imwrite(str(path), np.full((1200, 1200, 3), 90 + 10 * i, np.uint8))
        rows.append(
            {
                "photo_id": f"x:{i}:0",
                "sha256": f"sha{i}",
                "local_path": str(path),
                "card_id": "sv01-253",
                "card_set_id": "sv01",
                "holder_seed": "unknown",
                "grader": None,
                "ingest_ok": True,
                "duplicate_of": None,
            }
        )
    pd.DataFrame(rows).to_parquet(settings.corpus_path, index=False)
    return settings


def test_pipeline_corner_cache_hits(tmp_path, monkeypatch):
    settings = _tiny_corpus(tmp_path)
    monkeypatch.setattr(register, "_register_rules_v2", lambda *a, **k: register._failed("aspect", "unknown"))
    finder = FakeFinder([[300, 200], [900, 200], [900, 1000], [300, 1000]])
    run(settings, workers=0, corner_finder=finder)
    assert finder.calls == 2
    run(settings, workers=0, corner_finder=finder)
    assert finder.calls == 2
    measured = pd.read_parquet(settings.measured_path)
    assert set(measured["register_method"]) == {"net"}
    assert settings.guard_write(settings.cardlab_dir / "corner_cache.jsonl").exists()
