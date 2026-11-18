"""Task 4: ``ctr_*`` in ``process_photo`` / ``measured.parquet`` and the ``recenter`` refill."""
import pandas as pd

from cardlab.centering import CTR_COLUMNS
from cardlab.config import Settings
from cardlab.pipeline import photo_columns, process_photo
from cardlab.recenter import recenter_frame, run
from cardlab.synth import place, render_miscut
from tests.cardlab.centering_fakes import FRONT_REF, REFS_SYN, write_tiny_corpus

S = Settings(_env_file=None, registration_rules="v2")


def test_process_photo_fills_ctr_columns():
    scene = place(render_miscut((1.0, -0.5)), angle_deg=4.0)
    cols = photo_columns(process_photo(scene.image, FRONT_REF, "unknown", S, centering_refs=REFS_SYN))
    t = scene.borders_mm
    assert set(CTR_COLUMNS) <= set(cols) and abs(cols["ctr_lr"] - t[0] / (t[0] + t[1])) <= 0.01


def test_process_photo_without_refs_says_why():
    scene = place(render_miscut((0.0, 0.0)))
    assert photo_columns(process_photo(scene.image, FRONT_REF, "unknown", S))["ctr_reason"] == "no_reference"


def test_recenter_frame_reasons_and_untouched_columns(tmp_path):
    s = write_tiny_corpus(tmp_path); measured = pd.read_parquet(s.measured_path)
    out = recenter_frame(measured, s, REFS_SYN, {"sv01-001": FRONT_REF}, workers=1)
    assert out["ctr_reason"].tolist()[:1] == [None]
    assert out["ctr_reason"].tolist()[1:] == ["not_registered", "image_missing"]
    pd.testing.assert_frame_equal(out[measured.columns], measured)


def test_recenter_run_writes_measured(tmp_path):
    s = write_tiny_corpus(tmp_path); run(s, workers=1)
    got = pd.read_parquet(s.measured_path)
    assert set(CTR_COLUMNS) <= set(got.columns) and got["keep_me"].tolist() == [1, 2, 3]
