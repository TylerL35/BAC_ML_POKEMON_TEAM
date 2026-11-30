"""Task 4 fix: guard the edge fallback, report centering by holder, per-holder thresholds.

The edge fallback used to return any line-search result: a negative border, a ratio
outside [0, 1], or a back photo registered as a front. It now reuses the align path's
plausibility checks and refuses a photo that the back reference explains better than
the front one. ``centering_by_holder`` reports coverage and PSA 10 outliers per holder,
and ``centering-check --calibrate --by-holder`` suggests one threshold per holder.
"""
import json
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import cardlab.centering as C
from cardlab import cli, measure
from cardlab.centering import Alignment, measure_centering
from cardlab.centering_check import run as check_run
from cardlab.centering_holders import centering_by_holder, suggest_align_min_by_holder
from cardlab.centering_refs import CenteringRefs
from cardlab.config import Settings
from cardlab.synth import place, render_card, render_miscut
from tests.cardlab.centering_fakes import (
    FRONT_REF,
    REFS_SYN,
    reg_from_scene,
    write_tiny_corpus,
)


def settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def rows_fixture() -> pd.DataFrame:
    """Four slab fronts (two measured) and a toploader front + back, all eligible rows."""
    rows = [
        # photo_id, holder, side, lr, tb, method, reason
        ("s1", "slab", "front", 0.65, 0.50, "align", None),
        ("s2", "slab", "front", 0.52, 0.50, "edge", None),
        ("s3", "slab", "front", np.nan, np.nan, None, "low_alignment"),
        ("s4", "slab", "front", np.nan, np.nan, None, "implausible_edge"),
        ("t1", "toploader", "front", 0.49, 0.51, "align", None),
        ("t2", "toploader", "back", 0.50, 0.50, "align", None),
        ("t3", "toploader", "front", np.nan, np.nan, None, "low_alignment"),
    ]
    return pd.DataFrame(
        [
            {
                "photo_id": photo_id,
                "holder": holder,
                "ctr_side": side,
                "ctr_lr": lr,
                "ctr_tb": tb,
                "ctr_method": method,
                "ctr_reason": reason,
            }
            for photo_id, holder, side, lr, tb, method, reason in rows
        ]
    )


def labels_fixture() -> pd.DataFrame:
    """PSA grades per photo: two measured slab PSA 10s (one off-centre) and one toploader."""
    return pd.DataFrame(
        {
            "photo_id": ["s1", "s2", "s3", "s4", "t1", "t2"],
            "grader": ["PSA", "PSA", "PSA", "PSA", "PSA", "PSA"],
            "grade_raw": [10.0, 10.0, 9.0, 10.0, 10.0, 9.0],
        }
    )


@pytest.fixture
def front_photo_failing_align():
    """A front registration whose canon is unreadable, so alignment cannot reach 0.5."""
    scene = place(render_miscut((0.8, 0.4)))
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=scene.image.shape, dtype=np.uint8)
    return img, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, settings()


@pytest.fixture
def back_photo_labelled_front():
    """A card back whose registration says ``is_back=False``: the fallback's worst case."""
    scene = place(render_card(back=True))
    return scene.image, reg_from_scene(scene, False), FRONT_REF, REFS_SYN, settings()


@pytest.fixture
def front_photo_conf_045_slab(monkeypatch):
    """A slab-holder front whose alignment confidence is 0.45, between 0.44 and 0.50."""
    scene = place(render_miscut((0.6, -0.3)))
    reg = reg_from_scene(scene, None)
    reg.holder = "slab"
    monkeypatch.setattr(
        C, "align_to_reference", lambda *a, **k: Alignment(np.eye(2, 3, dtype=float), 0.45, 1.0)
    )
    return scene.image, reg, FRONT_REF, REFS_SYN


# ---------------------------------------------------------------------------
# The edge fallback guard
# ---------------------------------------------------------------------------

def test_edge_negative_border_rejected(monkeypatch, front_photo_failing_align):
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([-0.4, 2.4, 2.3, 2.3], None, 0.9))
    r = measure_centering(*front_photo_failing_align)
    assert r.method is None and r.reason == "implausible_edge"


def test_edge_ratio_out_of_range_rejected(monkeypatch, front_photo_failing_align):
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([9.0, 0.05, 2.3, 2.3], None, 0.9))
    assert measure_centering(*front_photo_failing_align).reason == "implausible_edge"


def test_edge_rejected_when_photo_is_really_a_back(back_photo_labelled_front):
    r = measure_centering(*back_photo_labelled_front)
    assert r.method != "edge" and r.reason == "implausible_edge"


def test_plausible_edge_still_measures(monkeypatch, front_photo_failing_align):
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([2.6, 2.1, 2.4, 2.3], None, 0.9))
    r = measure_centering(*front_photo_failing_align)
    assert r.method == "edge" and 0 < r.lr < 1


def test_edge_rejected_when_back_is_upside_down(back_photo_labelled_front):
    """The guard tries both back orientations, as the back path does."""
    img, reg, card_ref, refs, s = back_photo_labelled_front
    upside_down = replace(
        refs, back_canon=cv2.rotate(refs.back_canon, cv2.ROTATE_180)
    )
    r = measure_centering(img, reg, card_ref, upside_down, s)
    assert r.method != "edge" and r.reason == "implausible_edge"


def test_plausible_edge_still_measures_without_a_back_reference(monkeypatch, front_photo_failing_align):
    """No back reference means no way to tell it is a back, so a plausible edge stands."""
    img, reg, card_ref, refs, s = front_photo_failing_align
    no_back = CenteringRefs(refs.front_frame_mm, refs.front_frame_raw_mm, None, None, None, {})
    monkeypatch.setattr(measure, "centering_edge_detail", lambda *a: ([2.6, 2.1, 2.4, 2.3], None, 0.9))
    assert measure_centering(img, reg, card_ref, no_back, s).method == "edge"


# ---------------------------------------------------------------------------
# Per-holder thresholds
# ---------------------------------------------------------------------------

def test_holder_threshold_used(front_photo_conf_045_slab):
    s = settings(centering_align_min_by_holder={"slab": 0.44})
    assert measure_centering(*front_photo_conf_045_slab, settings=s).method == "align"
    assert measure_centering(*front_photo_conf_045_slab, settings=settings()).reason == "low_alignment"


def test_holder_threshold_defaults_to_empty():
    assert settings().centering_align_min_by_holder == {}


# ---------------------------------------------------------------------------
# The per-holder report and calibration suggestion
# ---------------------------------------------------------------------------

def test_centering_by_holder_table():
    t = centering_by_holder(rows_fixture(), labels_fixture())
    slab = t.set_index("holder").loc["slab"]
    assert slab.eligible_fronts == 4 and slab.coverage_front == 0.5 and slab.psa10_n == 2
    assert slab.psa10_worse_than_60 == 0.5 and slab.n_align == 1 and slab.n_edge == 1
    top = t.set_index("holder").loc["toploader"]
    assert top.eligible_backs == 1 and top.coverage_back == 1.0 and top.n_align == 2


def test_centering_by_holder_uses_label_type_schema():
    """The dataset's own labels frame (``label_type``/``value``) works too."""
    labels = pd.DataFrame(
        {
            "photo_id": ["s1", "s2", "s3"],
            "label_type": ["psa_10", "psa_10", "psa_other"],
            "value": [10.0, 10.0, 9.0],
        }
    )
    slab = centering_by_holder(rows_fixture(), labels).set_index("holder").loc["slab"]
    assert slab.psa10_n == 2 and slab.psa10_worse_than_60 == 0.5


def test_suggest_threshold_by_holder():
    """0.355 would suggest 0.39, so the clamp lifts it to the 0.40 floor."""
    assert suggest_align_min_by_holder({"slab": 0.355, "sleeve": 0.49}) == {"slab": 0.40, "sleeve": 0.50}


def test_suggest_threshold_by_holder_clamp_does_not_bind():
    assert suggest_align_min_by_holder({"slab": 0.40}) == {"slab": 0.43}


def test_suggest_threshold_by_holder_takes_samples():
    """A holder's samples get the brief's arithmetic: ceil(100 * p99) / 100 + 0.03."""
    wrong = {"slab": np.full(100, 0.22), "sleeve": np.asarray([])}
    assert suggest_align_min_by_holder(wrong) == {"slab": 0.40, "sleeve": 0.50}


# ---------------------------------------------------------------------------
# The report writes the holder table; the CLI prints per-holder suggestions
# ---------------------------------------------------------------------------

def test_run_writes_holder_table(tmp_path):
    s = write_tiny_corpus(tmp_path)
    path, _ = check_run(s, n=1, seed=0)
    holder_json = path.parent / "centering_by_holder.json"
    assert holder_json.exists() and "By holder" in path.read_text()
    records = json.loads(holder_json.read_text())
    assert [record["holder"] for record in records] == ["unknown"]
    assert set(records[0]) == {
        "holder",
        "eligible_fronts",
        "coverage_front",
        "eligible_backs",
        "coverage_back",
        "n_align",
        "n_edge",
        "psa10_n",
        "psa10_worse_than_60",
    }


def test_calibrate_by_holder_prints_a_suggestion_per_holder(tmp_path, monkeypatch):
    s = write_tiny_corpus(tmp_path)
    measured = pd.read_parquet(s.measured_path)
    measured["holder"] = "slab"
    measured.to_parquet(s.measured_path, index=False)
    monkeypatch.setattr(cli, "get_settings", lambda: s)

    result = CliRunner().invoke(cli.app, ["centering-check", "--calibrate", "--by-holder"])
    assert result.exit_code == 0, result.output
    assert "[slab] wrong-card:" in result.output
    assert "suggest_align_min[slab]: 0.50" in result.output
