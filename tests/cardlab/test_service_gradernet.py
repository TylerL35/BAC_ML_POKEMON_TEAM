"""Task 4: the service serves GraderNet when the runtime bundle carries one.

A runtime bundle made by ``export-runtime --gradernet DIR`` holds the GraderNet bundle
next to the old grader; ``load_runtime`` loads it and the runner grades with it. A bundle
without one behaves exactly as before (the old gradient-boosting grader, ``model_kind:
"gbm"``), which is what the pre-1.1 service tests already pin.

Offline only: the synthetic runtime from ``service_fakes``, a one-epoch tiny GraderNet
bundle under ``tmp_path``. No network, no GPU, no real data root, no ``.env``.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest
from typer.testing import CliRunner

from cardlab import cli, gn_train
from cardlab.config import Settings
from cardlab.cornernet import TinyBackbone
from cardlab.gn_bundle import export_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_infer import GraderNetPredictor
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.service.jobs import JobStore
from cardlab.service.result import MAX_ATTENTION
from cardlab.service.runtime import export_runtime, load_runtime
from cardlab.service.runner import run_job
from tests.cardlab.service_fakes import (
    CARD_ID,
    FakeSegmenter,
    synthetic_photo,
    write_fake_data_root,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((ROOT / "docs" / "api" / "result-v1.schema.json").read_text())
TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)


# ---------------------------------------------------------------- fixtures


def _images(seed: int) -> TokenImages:
    gen = np.random.default_rng(seed)
    return TokenImages(
        photo=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
        ref=[gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)],
        ref_available=True,
        ref_aligned=False,
    )


def _tiny_bags() -> list[Bag]:
    out: list[Bag] = []
    for group, grade in enumerate(GRADES, start=1):
        out.append(
            Bag(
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
        )
    return out


@pytest.fixture(scope="module")
def gradernet_bundle(tmp_path_factory) -> Path:
    """A one-epoch tiny GraderNet, exported as a bundle (what ``--gradernet`` takes)."""
    root = tmp_path_factory.mktemp("service-gradernet")
    bag_list = _tiny_bags()
    cache = TokenCache(root / "cache")
    for position, bag in enumerate(bag_list):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, _images(1000 * position + index))
    run_dir = gn_train.refit_final(
        bag_list, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, root / "run",
        backbone_name="tiny",
    )
    return export_gradernet(run_dir, root / "bundle", refit=True)


def _export(tmp_path, *, gradernet: Path | None, name: str = "runtime"):
    settings = write_fake_data_root(tmp_path / "owner")
    return export_runtime(
        settings,
        tmp_path / name,
        gradernet_dir=gradernet,
        include_sam=False,
    )


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _run(tmp_path, ctx, photos):
    store = JobStore(tmp_path / "jobs")
    job_id = store.create("photos", CARD_ID, None, photos)
    run_job(job_id, store, ctx, segmenter=FakeSegmenter([]))
    return store.read(job_id), store, job_id


# ---------------------------------------------------------------- runtime


def test_runtime_without_gradernet_has_none(tmp_path):
    ctx = load_runtime(_export(tmp_path, gradernet=None))

    assert ctx.gradernet is None
    result, _, _ = _run(tmp_path, ctx, [("front.jpg", _jpg_bytes(synthetic_photo()))])

    jsonschema.validate(result, SCHEMA)
    assert result["grade"]["model_kind"] == "gbm"
    assert result["grade"]["attention"] == []
    assert result["grade"]["attention_image"] is None


def test_export_records_the_gradernet_bundle(tmp_path, gradernet_bundle):
    runtime = _export(tmp_path, gradernet=gradernet_bundle)

    manifest = json.loads((runtime / "manifest.json").read_text())
    assert manifest["gradernet"] == "gradernet"
    assert (runtime / "gradernet" / "config.json").is_file()
    assert (runtime / "gradernet" / "model.pt").is_file()
    assert (runtime / "gradernet" / "LICENSE-DINOv3").is_file()
    paths = {entry["path"] for entry in manifest["files"]}
    assert {"gradernet/config.json", "gradernet/model.pt", "gradernet/LICENSE-DINOv3"} <= paths

    ctx = load_runtime(runtime)
    assert isinstance(ctx.gradernet, GraderNetPredictor)
    assert ctx.gradernet.beta.tolist() == [0.0, 0.0, 0.0]


def test_newest_grader_skips_a_gradernet_shipment(tmp_path):
    """A ``models/grader-net-*`` directory is not the old grader, however it sorts."""
    settings = write_fake_data_root(tmp_path / "owner")
    shipment = settings.models_dir / "grader-net-A-ship-1130"
    shipment.mkdir()
    (shipment / "final.pt").write_bytes(b"weights")

    runtime = export_runtime(settings, tmp_path / "runtime", include_sam=False)

    manifest = json.loads((runtime / "manifest.json").read_text())
    assert not manifest["grader"].startswith("grader-net")
    assert (runtime / "cardlab" / "models" / manifest["grader"] / "refs.json").is_file()


def test_manifest_without_gradernet_key_records_null(tmp_path):
    runtime = _export(tmp_path, gradernet=None)

    manifest = json.loads((runtime / "manifest.json").read_text())

    assert manifest["gradernet"] is None


def test_export_refuses_a_directory_that_is_not_a_bundle(tmp_path):
    not_a_bundle = tmp_path / "nope"
    not_a_bundle.mkdir()
    (not_a_bundle / "final.pt").write_bytes(b"weights")

    with pytest.raises(RuntimeError) as caught:
        _export(tmp_path, gradernet=not_a_bundle)
    assert "config.json" in str(caught.value)


def test_export_copies_the_refit_layout_too(tmp_path, gradernet_bundle):
    """``refit_final``'s own run dir (``final.pt`` + ``config.json``) is accepted as-is."""
    run_dir = tmp_path / "ship"
    run_dir.mkdir()
    (run_dir / "config.json").write_bytes((gradernet_bundle / "config.json").read_bytes())
    (run_dir / "final.pt").write_bytes((gradernet_bundle / "model.pt").read_bytes())

    ctx = load_runtime(_export(tmp_path, gradernet=run_dir))

    assert isinstance(ctx.gradernet, GraderNetPredictor)


def test_cli_export_runtime_passes_the_gradernet(tmp_path, gradernet_bundle, monkeypatch):
    settings = write_fake_data_root(tmp_path / "owner")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    out = tmp_path / "runtime"

    result = CliRunner().invoke(
        cli.app,
        ["export-runtime", "--out", str(out), "--no-sam", "--gradernet", str(gradernet_bundle)],
    )

    assert result.exit_code == 0, result.output
    assert "gradernet" in result.output
    assert json.loads((out / "manifest.json").read_text())["gradernet"] == "gradernet"


# ---------------------------------------------------------------- grading


def test_job_grades_with_gradernet(tmp_path, gradernet_bundle, monkeypatch):
    # No pricing package here: a name that is definitely not importable, so the block is
    # ``null`` rather than depending on what happens to sit on the path.
    monkeypatch.setenv("CARDLAB_PRICING_MODULE", "cardlab_no_such_pricing_package")
    ctx = load_runtime(_export(tmp_path, gradernet=gradernet_bundle))

    result, store, job_id = _run(
        tmp_path, ctx, [("front.jpg", _jpg_bytes(synthetic_photo()))]
    )

    jsonschema.validate(result, SCHEMA)
    assert result["job"]["status"] == "done"
    grade = result["grade"]
    # The attention picture is written with the result and named by the document.
    assert grade["attention_image"] == "p0_attention.jpg"
    picture = store.files_dir(job_id) / grade["attention_image"]
    assert picture.is_file()
    assert cv2.imread(str(picture)) is not None
    assert grade["model_kind"] == "gradernet"
    assert grade["can_tell"] is True
    assert grade["grade"] in (8, 9, 10)
    assert grade["p8"] + grade["p9"] + grade["p10"] == pytest.approx(1.0, abs=1e-5)
    assert grade["experimental"] is True
    assert 0 < len(grade["attention"]) <= MAX_ATTENTION
    weights = [entry["weight"] for entry in grade["attention"]]
    assert weights == sorted(weights, reverse=True)
    assert sum(weights) <= 1.0 + 1e-6
    for entry in grade["attention"]:
        assert set(entry) == {"photo_index", "side", "region", "weight"}
        assert entry["photo_index"] == 0
        assert entry["region"] in {
            region["name"] for region in result["photos"][0]["regions"]
        }
    # v1 fields are untouched by the new model.
    assert result["schema_version"] == "1.1"
    assert grade["model"] == ctx.bundle.version
    assert grade["score"] is not None
    assert result["price"] is None


def test_gradernet_cannot_tell_is_still_a_done_job(tmp_path, gradernet_bundle):
    """A photo with no gradable tile: ``can_tell`` false, ``grade`` null, no exception."""
    ctx = load_runtime(_export(tmp_path, gradernet=gradernet_bundle))
    blank = np.full((640, 480, 3), 255, dtype=np.uint8)

    result, _, _ = _run(tmp_path, ctx, [("blank.jpg", _jpg_bytes(blank))])

    jsonschema.validate(result, SCHEMA)
    assert result["job"]["status"] == "done"
    assert result["grade"]["can_tell"] is False
    assert result["grade"]["grade"] is None
    assert result["grade"]["attention"] == []
    assert result["grade"]["reason"]


def test_two_jobs_give_the_same_probabilities(tmp_path, gradernet_bundle):
    """Determinism on CPU: the same photo graded twice gives the same numbers."""
    ctx = load_runtime(_export(tmp_path, gradernet=gradernet_bundle))
    photo = ("front.jpg", _jpg_bytes(synthetic_photo()))

    first, _, _ = _run(tmp_path, ctx, [photo])
    second, _, _ = _run(tmp_path, ctx, [photo])

    for key in ("p8", "p9", "p10", "grade", "score"):
        assert first["grade"][key] == second["grade"][key]
    assert first["grade"]["attention"] == second["grade"]["attention"]


def test_pricing_still_runs_after_a_gradernet_grade(tmp_path, gradernet_bundle, monkeypatch):
    """The pricing hook sees GraderNet's probabilities and a pricing failure still ends done."""
    import sys
    import types

    calls = []
    fake = types.ModuleType("pricing")

    def price(card_id, p8, p9, p10):
        calls.append((card_id, p8, p9, p10))
        raise ValueError("pricing is down")

    fake.price = price
    monkeypatch.setitem(sys.modules, "pricing", fake)
    ctx = load_runtime(_export(tmp_path, gradernet=gradernet_bundle))

    result, _, _ = _run(tmp_path, ctx, [("front.jpg", _jpg_bytes(synthetic_photo()))])

    assert result["job"]["status"] == "done"
    assert result["price"] == {"error": "ValueError"}
    assert len(calls) == 1
    assert calls[0][0] == CARD_ID
    assert calls[0][1] + calls[0][2] + calls[0][3] == pytest.approx(1.0, abs=1e-5)
