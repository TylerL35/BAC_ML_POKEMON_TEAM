"""Second-pass isolation: a crashing photo must never abort the run.

The second pass (segmenter fallback) must contain per-photo failures exactly like
the first pass does: a bad photo is flagged ``register_reason == "error"`` and the
run continues to the next photo, with the first pass preserved. Deterministic
crashes are cached as negative entries so a re-run never retries them; transient
failures (memory/network) are retried on the next run.
"""
import cv2
import pandas as pd

from cardlab.config import Settings
from cardlab.pipeline import run
from cardlab.synth import place_camera, render_card, to_asset
from tests.cardlab.fakes_stage2 import card_mask


def _corpus(tmp_path, monkeypatch):
    s = Settings(_env_file=None, data_root=tmp_path, registration_rules="v2")
    s.photos_dir.mkdir(parents=True)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    ok, hard = place_camera(render_card(), pitch_deg=5), place_camera(render_card(), pitch_deg=20)
    cv2.imwrite(str(s.photos_dir / "a.png"), ok.image)
    cv2.imwrite(str(s.photos_dir / "b.png"), hard.image)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    pd.DataFrame({
        "photo_id": ["x:1:0", "x:2:0"],
        "card_id": ["sv01-253"] * 2,
        "card_set_id": ["sv01"] * 2,
        "card_local_id": ["253"] * 2,
        "holder_seed": ["unknown"] * 2,
        "grader": [None, None],
        "sha256": ["a", "b"],
        "local_path": [str(s.photos_dir / "a.png"), str(s.photos_dir / "b.png")],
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
    return s, hard


class _CrashSegmenter:
    name = "crash"

    def __init__(self):
        self.calls = 0

    def masks(self, img):
        self.calls += 1
        raise RuntimeError("deterministic segmenter crash")


class _TransientSegmenter:
    name = "flaky"

    def __init__(self, mask):
        self._mask = mask
        self.calls = 0

    def masks(self, img):
        self.calls += 1
        if self.calls == 1:
            raise MemoryError("temporary memory exhaustion")
        return [self._mask]


def test_second_pass_isolates_a_crashing_photo(tmp_path, monkeypatch):
    s, _ = _corpus(tmp_path, monkeypatch)
    seg = _CrashSegmenter()
    measured = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])

    # Every photo is kept; the good one is untouched, the crash is flagged.
    assert measured.photo_id.tolist() == ["x:1:0", "x:2:0"]
    reasons = measured.register_reason.tolist()
    assert pd.isna(reasons[0]) and reasons[1] == "error"
    assert measured.register_method.tolist() == ["rules", "rules"]
    assert seg.calls == 1

    # A deterministic crash is cached negatively, so a re-run never retries it.
    run(s, segmenter=seg, workers=0)
    assert seg.calls == 1


def test_transient_second_pass_failure_is_retried(tmp_path, monkeypatch):
    s, hard = _corpus(tmp_path, monkeypatch)
    seg = _TransientSegmenter(card_mask(hard.image.shape, hard.quad))

    first = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])
    first_reasons = first.register_reason.tolist()
    assert pd.isna(first_reasons[0]) and first_reasons[1] == "error"
    assert seg.calls == 1

    # A transient failure is not a permanent negative entry: the re-run retries.
    second = pd.read_parquet(run(s, segmenter=seg, workers=0)["measured"])
    assert all(pd.isna(r) for r in second.register_reason.tolist())
    assert second.register_method.tolist() == ["rules", "sam"]
    assert seg.calls == 2
