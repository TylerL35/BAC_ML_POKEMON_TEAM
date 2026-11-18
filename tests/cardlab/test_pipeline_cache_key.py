"""Second-pass cache-key safety and image-read isolation.

A photo without a usable ``sha256`` must never be segmented: two unhashed photos
would otherwise share the ``("", checkpoint)`` cache key and the second could be
registered from the first's cached quad. And a photo whose file exists but raises
``OSError`` on read must not abort the whole second pass; it is flagged
``register_reason == "error"`` and the run continues.
"""
import json

import cv2
import pandas as pd

from cardlab.config import Settings
from cardlab.pipeline import run
from cardlab.synth import place_camera, render_card, to_asset
from tests.cardlab.fakes_stage2 import FakeSegmenter


def _sam_cache_entries(s):
    path = s.cardlab_dir / "sam_cache.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _unhashed_corpus(tmp_path, monkeypatch):
    s = Settings(_env_file=None, data_root=tmp_path, registration_rules="v2")
    s.photos_dir.mkdir(parents=True)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    hard_a = place_camera(render_card(art_seed=1), pitch_deg=20)
    hard_b = place_camera(render_card(art_seed=2), pitch_deg=20)
    cv2.imwrite(str(s.photos_dir / "a.png"), hard_a.image)
    cv2.imwrite(str(s.photos_dir / "b.png"), hard_b.image)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    pd.DataFrame({
        "photo_id": ["x:1:0", "x:2:0"],
        "card_id": ["sv01-253"] * 2,
        "card_set_id": ["sv01"] * 2,
        "card_local_id": ["253"] * 2,
        "holder_seed": ["unknown"] * 2,
        "grader": [None, None],
        "sha256": [None, None],
        "local_path": [str(s.photos_dir / "a.png"), str(s.photos_dir / "b.png")],
        "ingest_ok": [True, True],
    }).to_parquet(s.corpus_path)

    import cardlab.register as reg

    # Both photos fail the rules on every attempt (including the 90-deg retry) so
    # they genuinely carry a rescuable first-pass failure into the second pass.
    monkeypatch.setattr(
        reg, "find_outer_quad", lambda img, st: (None, 0.0, 0.0, "aspect", "card")
    )
    return s


def test_unhashed_photos_are_never_segmented_or_cached(tmp_path, monkeypatch):
    s = _unhashed_corpus(tmp_path, monkeypatch)
    first = pd.read_parquet(run(s, workers=0)["measured"])
    assert first.register_reason.tolist() == ["aspect", "aspect"]

    seg = FakeSegmenter([])
    second = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])

    # No usable sha256 -> the segmenter is never called and the first-pass failure
    # rows are kept untouched.
    assert seg.calls == 0
    assert second.register_reason.tolist() == first.register_reason.tolist()

    # Nothing is cached under an empty sha key.
    assert not any(entry.get("sha256") == "" for entry in _sam_cache_entries(s))


def test_read_error_in_second_pass_is_isolated(tmp_path, monkeypatch):
    s = Settings(_env_file=None, data_root=tmp_path, registration_rules="v2")
    s.photos_dir.mkdir(parents=True)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    ok = place_camera(render_card(), pitch_deg=5)
    hard = place_camera(render_card(), pitch_deg=20)
    cv2.imwrite(str(s.photos_dir / "a.png"), ok.image)
    cv2.imwrite(str(s.photos_dir / "b.png"), hard.image)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    b_path = str(s.photos_dir / "b.png")
    pd.DataFrame({
        "photo_id": ["x:1:0", "x:2:0"],
        "card_id": ["sv01-253"] * 2,
        "card_set_id": ["sv01"] * 2,
        "card_local_id": ["253"] * 2,
        "holder_seed": ["unknown"] * 2,
        "grader": [None, None],
        "sha256": ["a", "b"],
        "local_path": [str(s.photos_dir / "a.png"), b_path],
        "ingest_ok": [True, True],
    }).to_parquet(s.corpus_path)

    import cardlab.register as reg

    real = reg.find_outer_quad
    hard_rot = reg._rot90_cw(hard.image)

    def _rules_fail(img, st):
        # Reject the hard photo on every call, including rules v2's 90-deg retry,
        # so it genuinely reaches the segmentation fallback.
        if (img.shape == hard.image.shape and (img == hard.image).all()) or (
            img.shape == hard_rot.shape and (img == hard_rot).all()
        ):
            return (None, 0.0, 0.0, "aspect", "card")
        return real(img, st)

    monkeypatch.setattr(reg, "find_outer_quad", _rules_fail)

    import cardlab.pipeline as pipeline

    real_read = pipeline._read_image
    reads = {"n": 0}

    def _read(path):
        # The first pass reads the file fine (so the rules reject it and it reaches
        # the second pass); the second-pass read raises OSError.
        if path == b_path:
            reads["n"] += 1
            if reads["n"] >= 2:
                raise OSError("read failed")
        return real_read(path)

    monkeypatch.setattr(pipeline, "_read_image", _read)

    seg = FakeSegmenter([])
    measured = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])

    # The read failure is contained: the run finishes, the photo is flagged and the
    # good photo is still registered.
    assert measured.photo_id.tolist() == ["x:1:0", "x:2:0"]
    reasons = measured.register_reason.tolist()
    assert pd.isna(reasons[0]) and reasons[1] == "error"
    assert measured.register_method.tolist() == ["rules", "rules"]
    assert seg.calls == 0
