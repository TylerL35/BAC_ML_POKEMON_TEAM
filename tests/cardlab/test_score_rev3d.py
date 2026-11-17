# tests/cardlab/test_score_rev3d.py
"""Task 12 rev 3: per-region ``regions`` dict and other-set title handling.

A grader whose saved variant uses the network reports ``nn_grade`` on every region
(``None`` where a kind's probe has no model, never NaN), and an other-set title
warns by default and refuses only under ``strict_set``.
"""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from cardlab.config import Settings
from cardlab.grader import train_grader
from cardlab.probe import ProbeSet
from cardlab.regions import REGION_NAMES
from cardlab.score_listing import score_photos
from cardlab.synth import place, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeEncoder
from tests.cardlab.test_grader import _manifest, _nn

CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})

OTHER_TITLE = "2023 Pokemon SV1V Japanese Miraidon 253/198 PSA 10"
SV01_TITLE = "Miraidon ex 253/198 Scarlet & Violet PSA 10"

_SIDE_REGION_KEYS = {f"{side}:{region}" for side in ("front", "back") for region in REGION_NAMES}


class _FakeProbe:
    """A probe model that always predicts the three grades evenly (``nn_grade`` 9.0)."""

    def __init__(self):
        self.classes_ = np.array([8.0, 9.0, 10.0])

    def predict_proba(self, x):
        return np.full((len(x), 3), 1.0 / 3.0)


def _network_bundle(s):
    """A network grader (``measure+dinov3``) with fake probes for corner and edge."""
    m = _manifest()
    probes = ProbeSet(
        {"corner": _FakeProbe(), "edge": _FakeProbe(), "surface": None}, "fake"
    )
    return train_grader(m, s, nn=_nn(m), probes={"dinov3": probes})


@pytest.fixture
def settings(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    return s


@pytest.fixture
def env(settings):
    """A measurement-only grader (no network), fast enough for the title tests."""
    return settings, train_grader(_manifest(), settings)


def test_network_grader_regions_shape(settings):
    s = settings
    bundle = _network_bundle(s)
    assert bundle.probes is not None and bundle.embed_model is not None
    out = score_photos([place(render_card()).image], SV01_TITLE, bundle, s, CARDS, encoder=FakeEncoder())

    regions = out["regions"]
    assert set(regions) == _SIDE_REGION_KEYS
    for key, entry in regions.items():
        for field in ("gradable", "reason", "photo", "anomaly_border", "anomaly_silhouette", "nn_grade"):
            assert field in entry, key

    gradable_front = [k for k in regions if k.startswith("front:") and regions[k]["gradable"]]
    assert gradable_front, "no gradable front region"
    corners = [k for k in gradable_front if "corner" in k]
    assert corners, "no gradable front corner"
    for k in corners:
        assert isinstance(regions[k]["nn_grade"], float) and np.isfinite(regions[k]["nn_grade"]), k
    # surface has no probe model, so its nn_grade is None (not a missing key, not NaN)
    assert regions["front:surface_art"]["nn_grade"] is None

    # no NaN may leak into the JSON answer
    assert "NaN" not in json.dumps(out)


def test_non_gradable_region_carries_a_reason(settings):
    s = settings
    bundle = _network_bundle(s)
    small = score_photos(
        [place(render_card(height_px=500), canvas=(900, 900)).image],
        SV01_TITLE, bundle, s, CARDS, encoder=FakeEncoder(),
    )
    regions = small["regions"]
    assert set(regions) == _SIDE_REGION_KEYS
    entry = regions["front:corner_tl"]
    assert entry["gradable"] is False and "resolution" in (entry["reason"] or "")
    assert entry["nn_grade"] is None


def test_other_set_title_scores_by_default_with_a_warning(env):
    s, bundle = env
    photo = place(render_card()).image
    plain = score_photos([photo], SV01_TITLE, bundle, s, CARDS)
    other = score_photos([photo], OTHER_TITLE, bundle, s, CARDS)
    assert other["title_other_set"] is True
    assert other["can_tell"] == plain["can_tell"]
    assert other["warnings"] and all(isinstance(w, str) for w in other["warnings"])
    assert plain["title_other_set"] is False and plain["warnings"] == []


def test_other_set_title_strict_refuses(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], OTHER_TITLE, bundle, s, CARDS, strict_set=True)
    assert out["can_tell"] is False
    assert out["score"] is None and out["interval"] is None
    assert out["p8"] is None and out["p9"] is None and out["p10"] is None
    assert out["reason"].startswith("other set")
    assert out["title_other_set"] is True and out["warnings"]
