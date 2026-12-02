"""A GraderNet grade reports no accuracy: ``model_accuracy`` is ``{null, null}``.

The figures in ``bundle.metrics`` are the old GBM's held-out numbers. Attaching them to a
GraderNet result would put a stale figure for a different model on the page (and on any
page built from an example document), so a GraderNet grade reports both fields as ``null``.
The field itself stays, with both keys present, because schema 1.1 requires it and a
consumer must never see a missing key. The old grader's path is untouched: a job from a
bundle without GraderNet still reports the bundle's own measured figures.

Offline only: a one-epoch tiny GraderNet bundle and the synthetic runtime from
``service_fakes``; no network, no GPU, no real data root, no ``.env``.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import jsonschema
import numpy as np
import pytest

from cardlab import gn_train
from cardlab.cornernet import TinyBackbone
from cardlab.gn_bundle import export_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.service.jobs import JobStore
from cardlab.service.result import grade_block
from cardlab.service.runner import run_job
from cardlab.service.runtime import export_runtime, load_runtime
from tests.cardlab.service_fakes import (
    CARD_ID,
    FakeSegmenter,
    synthetic_photo,
    write_fake_data_root,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "docs" / "api" / "result-v1.schema.json").read_text())
TOKEN_PX = 32

#: the GBM bundle's own held-out figures, as ``metrics.json`` records them.
METRICS = {"variants": {"measure+dinov3": {"balanced": 0.3745, "exact": 0.4456}}}


def _bundle() -> SimpleNamespace:
    """The bits of a ``GraderBundle`` that ``grade_block`` reads."""
    return SimpleNamespace(metrics=METRICS, variant="measure+dinov3", version="2026-11-18")


def _grade(**overrides) -> dict:
    block = {
        "score": 9.3,
        "interval": (9.0, 10.0),
        "p8": 0.13,
        "p9": 0.48,
        "p10": 0.39,
        "can_tell": True,
        "reason": None,
        "grade": 9,
        "model_kind": "gradernet",
        "attention": [],
        "attention_image": None,
    }
    block.update(overrides)
    return block


# ---------------------------------------------------------------- the block itself


def test_a_gradernet_grade_reports_no_accuracy():
    block = grade_block(_grade(), _bundle())

    assert block["model_kind"] == "gradernet"
    assert block["model_accuracy"] == {"balanced": None, "exact": None}


def test_the_old_grader_still_reports_the_bundles_figures():
    """The GBM path is unchanged: its metrics really do describe the model that spoke."""
    block = grade_block(_grade(model_kind="gbm", grade=None), _bundle())

    assert block["model_kind"] == "gbm"
    assert block["model_accuracy"] == {"balanced": 0.3745, "exact": 0.4456}


def test_a_gradernet_block_keeps_both_keys_for_the_schema():
    block = grade_block(_grade(), _bundle())

    assert set(block["model_accuracy"]) == {"balanced", "exact"}
    jsonschema.validate(block["model_accuracy"], SCHEMA["$defs"]["modelAccuracy"])


def test_no_gradernet_metrics_leak_through_a_bundle_without_them():
    blank = SimpleNamespace(metrics={}, variant="measure", version="2026-11-18")

    assert grade_block(_grade(), blank)["model_accuracy"] == {"balanced": None, "exact": None}
    assert grade_block(_grade(model_kind="gbm"), blank)["model_accuracy"] == {
        "balanced": None,
        "exact": None,
    }


# ---------------------------------------------------------------- through the runner


def _images(seed: int) -> TokenImages:
    gen = np.random.default_rng(seed)
    return TokenImages(
        photo=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
        ref=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
        ref_available=True,
        ref_aligned=False,
    )


@pytest.fixture(scope="module")
def gradernet_bundle(tmp_path_factory) -> Path:
    """A one-epoch tiny GraderNet, exported as a bundle (what ``--gradernet-dir`` takes)."""
    root = tmp_path_factory.mktemp("accuracy-null")
    cache = TokenCache(root / "cache")
    bags: list[Bag] = []
    for group, grade in enumerate((8.0, 9.0, 10.0), start=1):
        bag = Bag(
            group=group,
            card_id=f"sv01-{group:03d}",
            card_set_id="sv01",
            grade=grade,
            fold=(group - 1) % 3,
            train_only=False,
            tokens=[
                TokenRef(
                    photo_id=f"p{group}_{index}",
                    sha256=f"sha{group}{index}",
                    local_path=f"/offline/{group}_{index}.png",
                    tile_name=region,
                    side="front",
                    holder="slab",
                    quality=(0.9, 0.0, 14.0),
                )
                for index, region in enumerate(("corner_tl", "surface_art"))
            ],
            measure=np.zeros(len(MEASURE_KEEP), np.float32),
        )
        bags.append(bag)
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, _images(100 * group + index))
    run_dir = gn_train.refit_final(
        bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, root / "run",
        backbone_name="tiny",
    )
    return export_gradernet(run_dir, root / "bundle", refit=True)


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _job(tmp_path, ctx, name: str = "runtime") -> dict:
    store = JobStore(tmp_path / f"jobs-{name}")
    job_id = store.create(
        "photos", CARD_ID, None, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )
    run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))
    return store.read(job_id)


def _runtime(tmp_path, *, gradernet: Path | None, name: str):
    settings = write_fake_data_root(tmp_path / f"owner-{name}")
    runtime_dir = export_runtime(
        settings, tmp_path / name, gradernet_dir=gradernet, include_sam=False
    )
    return load_runtime(runtime_dir)


def test_a_gradernet_job_reports_null_accuracy_end_to_end(tmp_path, gradernet_bundle):
    ctx = _runtime(tmp_path, gradernet=gradernet_bundle, name="gradernet-runtime")
    assert ctx.gradernet is not None

    result = _job(tmp_path, ctx, "gradernet")
    grade = result["grade"]

    assert result["job"]["status"] == "done"
    assert grade["model_kind"] == "gradernet"
    assert grade["can_tell"] is True
    assert grade["model_accuracy"] == {"balanced": None, "exact": None}
    jsonschema.validate(result, SCHEMA)


def test_an_old_grader_job_still_reports_the_bundles_figures(tmp_path):
    ctx = _runtime(tmp_path, gradernet=None, name="gbm-runtime")
    assert ctx.gradernet is None

    result = _job(tmp_path, ctx, "gbm")

    assert result["grade"]["model_kind"] == "gbm"
    assert result["grade"]["model_accuracy"] == {
        "balanced": ctx.bundle.metrics["variants"][ctx.bundle.variant]["balanced"],
        "exact": ctx.bundle.metrics["variants"][ctx.bundle.variant]["exact"],
    }
    jsonschema.validate(result, SCHEMA)
