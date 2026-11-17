# tests/cardlab/test_score_listing_stage2.py
import cv2, numpy as np, pandas as pd, pytest
from cardlab.config import Settings
from cardlab.grader import train_grader
from cardlab.score_listing import score_photos
from cardlab.synth import place, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeEncoder
from tests.cardlab.test_grader import _manifest

CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


@pytest.fixture
def env(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    return s, train_grader(_manifest(), s)


def test_grader_output_has_probabilities_and_methods(env):
    s, bundle = env
    out = score_photos([place(render_card()).image], "Miraidon ex 253/198", bundle, s, CARDS)
    assert out["can_tell"] and abs(out["p8"] + out["p9"] + out["p10"] - 1) < 1e-6
    assert out["register_methods"] == ["rules"] and out["trained_range"] == (8.0, 10.0)


def test_measurement_only_grader_never_touches_the_encoder(env):
    s, bundle = env
    assert bundle.variant == "measure"
    enc = FakeEncoder()
    score_photos([place(render_card()).image], "Miraidon ex 253/198", bundle, s, CARDS, encoder=enc)
    assert enc.n_images == 0
