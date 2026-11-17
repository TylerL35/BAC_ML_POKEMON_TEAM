import cv2
import pandas as pd
from cardlab.config import Settings
from cardlab.pipeline import run
from cardlab.synth import place_camera, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeSegmenter, card_mask


def test_second_pass_only_touches_failures_and_is_cached(tmp_path, monkeypatch):
    s = Settings(_env_file=None, data_root=tmp_path, registration_rules="v2")
    s.photos_dir.mkdir(parents=True); (s.pristine_dir / "sv01").mkdir(parents=True)
    ok, hard = place_camera(render_card(), pitch_deg=5), place_camera(render_card(), pitch_deg=20)
    cv2.imwrite(str(s.photos_dir / "a.png"), ok.image); cv2.imwrite(str(s.photos_dir / "b.png"), hard.image)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    pd.DataFrame({"photo_id": ["x:1:0", "x:2:0"], "card_id": ["sv01-253"] * 2, "card_set_id": ["sv01"] * 2,
                  "card_local_id": ["253"] * 2, "holder_seed": ["unknown"] * 2, "grader": [None, None],
                  "sha256": ["a", "b"], "local_path": [str(s.photos_dir / "a.png"), str(s.photos_dir / "b.png")],
                  "ingest_ok": [True, True]}).to_parquet(s.corpus_path)
    import cardlab.register as reg
    real = reg.find_outer_quad
    hard_rot = reg._rot90_cw(hard.image)

    def _rules_fail(img, st):
        # Reject the hard photo on every call, including rules v2's 90-deg retry,
        # so it genuinely reaches the segmentation fallback (assertions unchanged).
        if (img.shape == hard.image.shape and (img == hard.image).all()) or (
            img.shape == hard_rot.shape and (img == hard_rot).all()
        ):
            return (None, 0.0, 0.0, "aspect", "card")
        return real(img, st)

    monkeypatch.setattr(reg, "find_outer_quad", _rules_fail)
    seg = FakeSegmenter([card_mask(hard.image.shape, hard.quad)])
    measured = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])
    assert measured.register_method.tolist() == ["rules", "sam"] and seg.calls == 1
    run(s, segmenter=seg, workers=0)
    assert seg.calls == 1
