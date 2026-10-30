import numpy as np
import pandas as pd
import pytest

from cardprep import single_filter
from cardprep.classes import CLASSES
from cardprep.embed import embed_manifest, load_embeddings
from cardprep.features import FEATURE_NAMES, build_features, title_flags
from cardprep.labeling import order_for_labeling


def test_title_flags():
    names = [n.removeprefix("title_") for n in FEATURE_NAMES if n.startswith("title_")]
    flags = lambda t: {n for n, v in zip(names, title_flags(t)) if v}
    assert flags("Charizard 4/102 Base Set Holo Rare") == set()
    assert {"lot", "count"} <= flags("Pokemon Card Lot 100 Cards Bulk")
    assert "choose" in flags("Base Set - Choose Your Card!")
    assert "graded" in flags("Charizard PSA 10 Gem Mint")
    assert "sealed" in flags("Prismatic Evolutions Booster Pack Sealed")


def test_build_features_shape():
    df = pd.DataFrame([{"title": "x", "crop_status": "cropped", "crop_box": [0, 0, 63, 88], "crop_area_ratio": 0.4}])
    X = build_features(df)
    assert X.shape == (1, len(FEATURE_NAMES))
    assert X[0, FEATURE_NAMES.index("crop_cropped")] == 1.0


def test_pick_threshold_meets_precision():
    rng = np.random.default_rng(0)
    is_pass = rng.random(2000) < 0.5
    p = np.clip(np.where(is_pass, 0.7, 0.3) + rng.normal(0, 0.2, 2000), 0, 1)
    tau = single_filter.pick_threshold(p, is_pass, 0.97)
    kept = p >= tau
    assert is_pass[kept].mean() >= 0.97
    assert 0 < kept.sum() < len(p)


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def images(self, paths):
        self.calls += len(paths)
        v = np.random.default_rng(len(paths)).normal(size=(len(paths), 8)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_embed_cache_and_duplicates(tmp_path):
    df = pd.DataFrame(
        {"itemId": ["a", "b", "c"], "processed_path": ["a.png", "b.png", "c.png"], "sha256": ["s1", "s2", "s1"]}
    )
    cache = tmp_path / "e.npz"
    fake = FakeEmbedder()
    embs = embed_manifest(df, cache, fake)
    assert fake.calls == 2  # c is a duplicate photo of a
    np.testing.assert_array_equal(embs["a"], embs["c"])
    embed_manifest(df, cache, fake)
    assert fake.calls == 2  # all cached
    assert set(load_embeddings(cache)) == {"a", "b", "c"}


def test_train_predict_roundtrip():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(len(CLASSES), 16)) * 3
    y_idx = np.repeat(np.arange(len(CLASSES)), 30)
    X = centers[y_idx] + rng.normal(size=(len(y_idx), 16))
    y = np.array(CLASSES)[y_idx]
    model, report = single_filter.train(X, y, groups=np.arange(len(y)), precision_target=0.97)
    assert report.cv_accuracy > 0.9
    assert report.pass_precision >= 0.97
    probs = single_filter.predict_proba(model, X)
    assert probs.shape == (len(y), len(CLASSES))
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)


def test_train_needs_two_per_class():
    X = np.zeros((3, 4)); y = np.array(["single_raw", "single_raw", "multi_card"])
    with pytest.raises(ValueError):
        single_filter.train(X, y, groups=np.arange(3), precision_target=0.97)


def test_label_order_interleaves_runs_uncertain_first():
    probs = np.array([[0.96, .01, .01, .01, .01], [.2] * 5, [0.96, .01, .01, .01, .01], [.2] * 5])
    order = order_for_labeling(["r1", "r1", "r2", "r2"], probs)
    assert order.tolist() == [1, 3, 0, 2]
