"""Task 2: export a trained GraderNet to an offline bundle, and load it back for serving.

The bundle is the only thing the service ever sees of the model: ``model.pt`` (the full
state dict, encoder weights included), ``config.json`` (variant + config + β + what it was
trained on), ``encoder/`` (the Hugging Face config only -- the architecture builds offline
and the weights come from ``model.pt``) and ``LICENSE-DINOv3``.

Offline only: ``TinyBackbone`` / ``tests/cardlab/tiny_hf.py``, synthetic 32 px token
squares under ``tmp_path``, at most one training epoch. No network, no GPU, no downloads,
no real data root. The ship layout ``grader-net-*/final.pt`` + ``config.json`` (what
``refit_final`` writes) is served straight from the run directory, so ``load_gradernet``
accepts it as well as an exported bundle.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from cardlab import cli, gn_data, gn_train, regions
from cardlab.config import Settings
from cardlab.cornernet import HfBackbone, TinyBackbone
from cardlab.gn_bundle import export_gradernet, load_gradernet
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS, GraderNet, corn_probs
from cardlab.gn_tiles import TokenCache, TokenImages
from tests.cardlab.tiny_hf import tiny_convnext

TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)


# ---------------------------------------------------------------- fixtures


def token(photo_id: str, tile_name: str, holder: str = "slab", side: str = "front") -> TokenRef:
    return TokenRef(
        photo_id=photo_id,
        sha256=f"sha_{photo_id}",
        local_path=f"/offline/photos/{photo_id}.png",
        tile_name=tile_name,
        side=side,
        holder=holder,
        quality=(0.9, 0.0, 14.0),
    )


def images(seed: int) -> TokenImages:
    gen = np.random.default_rng(seed)
    photo = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)]
    ref = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8)]
    return TokenImages(photo=photo, ref=ref, ref_available=True, ref_aligned=False)


def bags() -> list[Bag]:
    """Six labelled bags over three folds, each with two tokens (slab and raw)."""
    out: list[Bag] = []
    group = 1
    for fold in range(3):
        for grade in GRADES:
            out.append(
                Bag(
                    group=group,
                    card_id=f"sv01-{group:03d}",
                    card_set_id="sv01",
                    grade=grade,
                    fold=fold,
                    train_only=False,
                    tokens=[
                        token(f"p{group}_0", "corner_tl", holder="slab"),
                        token(f"p{group}_1", "surface_art", holder="raw"),
                    ],
                    measure=np.zeros(len(MEASURE_KEEP), np.float32),
                )
            )
            group += 1
    return out


def filled_cache(root: Path, bag_list: list[Bag]) -> TokenCache:
    cache = TokenCache(root)
    for position, bag in enumerate(bag_list):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    return cache


def refit(run_dir: Path, bag_list: list[Bag], cache: TokenCache, factory=None, cfg=None) -> Path:
    """One-epoch ``refit_final`` on the tiny bags: the layout the pods ship."""
    return gn_train.refit_final(
        bag_list,
        [],
        cache,
        cfg or VARIANTS["A"],
        factory or TinyBackbone,
        1,
        0,
        run_dir,
        backbone_name="tiny" if factory is None else "tiny-hf",
    )


def batch_of(bag_list: list[Bag], cache: TokenCache, cfg=None) -> dict:
    """The evaluation batch ``collate`` builds: every token, no augmentation."""
    return gn_train.collate(bag_list, cache, cfg or VARIANTS["A"], None)


def logits(net: GraderNet, batch: dict) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return corn_probs(net(batch)["logits"]).numpy()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Settings rooted at ``tmp_path`` with the tiny bags patched into the CLI."""
    settings = Settings(_env_file=None, data_root=tmp_path)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(gn_train, "select_device", lambda: "cpu")
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"photo_id": ["a"]}).to_parquet(settings.dataset_dir / "manifest.parquet")
    bag_list = bags()
    cache = filled_cache(settings.cardlab_dir / "gn_cache", bag_list)
    monkeypatch.setattr(gn_data, "build_bags", lambda manifest, refs: (bag_list, {}))
    monkeypatch.setattr(gn_data, "unlabelled_raw_bags", lambda manifest, refs, set_id: [])
    monkeypatch.setattr(regions, "build_sharpness_refs", lambda frame, name: None)
    return settings, bag_list, cache


# ---------------------------------------------------------------- export


def test_export_refit_writes_the_spec_bundle(env, tmp_path):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)

    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)

    assert bundle == tmp_path / "bundle"
    assert (bundle / "model.pt").is_file()
    config = json.loads((bundle / "config.json").read_text())
    # spec §3.2: variant, cfg, n_measure + the column list, input px, ring mm, β, training
    # provenance, metrics, created date, licence.
    assert config["variant"] == "A"
    assert config["cfg"] == json.loads((run_dir / "config.json").read_text())["cfg"]
    assert config["n_measure"] == len(MEASURE_KEEP)
    assert config["measure_columns"] == list(MEASURE_KEEP)
    assert config["input_px"] == 224
    assert config["ring_mm"] == 0.5
    assert config["beta"] == [0.0, 0.0, 0.0]
    assert config["backbone"] == "tiny"
    assert config["source"]["kind"] == "refit"
    assert config["source"]["run_dir"] == str(run_dir)
    assert config["trained_on"]["epochs"] == 1
    assert config["trained_on"]["seeds"] == [0]
    assert config["metrics"] is None
    assert config["created_at"]
    assert (bundle / "LICENSE-DINOv3").is_file()
    assert not (bundle / "encoder").exists()  # TinyBackbone needs no HF config

    weights = torch.load(bundle / "model.pt", map_location="cpu", weights_only=True)
    run_weights = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)
    assert set(weights) == set(run_weights)
    for key, value in run_weights.items():
        assert torch.equal(weights[key], value), key


def test_refit_bundle_loads_and_reproduces_the_run(env, tmp_path):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)
    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)

    reference = TinyBackbone()
    reference_net = GraderNet(reference, VARIANTS["A"], len(MEASURE_KEEP))
    reference_net.load_state_dict(
        torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)
    )

    net, config = load_gradernet(bundle)
    batch = batch_of(bag_list, cache)
    assert np.array_equal(logits(net, batch), logits(reference_net, batch))
    assert not net.training
    assert all(not p.requires_grad for p in net.parameters())
    assert config["beta"] == [0.0, 0.0, 0.0]


def test_load_accepts_the_refit_final_pt_layout(env, tmp_path):
    """``refit_final``'s own directory is a bundle: ``final.pt`` + ``config.json``."""
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)

    from_run, _ = load_gradernet(run_dir)
    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)
    from_bundle, _ = load_gradernet(bundle)

    batch = batch_of(bag_list, cache)
    assert np.array_equal(logits(from_run, batch), logits(from_bundle, batch))


def test_load_never_downloads_weights(env, tmp_path, monkeypatch):
    """A Hugging Face encoder is built from ``encoder/config.json`` alone, offline."""
    _, bag_list, cache = env
    run_dir = refit(
        tmp_path / "run", bag_list, cache, factory=lambda: HfBackbone(tiny_convnext())
    )
    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)
    assert (bundle / "encoder" / "config.json").is_file()
    assert not (bundle / "encoder" / "model.safetensors").exists()

    def forbidden(*args, **kwargs):
        raise AssertionError("load_gradernet must not download or read pretrained weights")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("transformers.AutoModel.from_pretrained", forbidden)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", forbidden)
    monkeypatch.setattr("huggingface_hub.snapshot_download", forbidden)

    net, _ = load_gradernet(bundle)
    batch = batch_of(bag_list, cache)
    reference = GraderNet(
        HfBackbone(tiny_convnext()), VARIANTS["A"], len(MEASURE_KEEP)
    )
    reference.load_state_dict(
        torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)
    )
    assert np.allclose(logits(net, batch), logits(reference, batch), atol=1e-6)


def test_hf_encoder_is_rebuilt_from_the_weights_without_encoder_dir(env, tmp_path):
    """A bundle with no ``encoder/`` (the pods' ship layout) still builds the encoder."""
    _, bag_list, cache = env
    run_dir = refit(
        tmp_path / "run", bag_list, cache, factory=lambda: HfBackbone(tiny_convnext())
    )
    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)
    for path in sorted((bundle / "encoder").iterdir()):
        path.unlink()
    (bundle / "encoder").rmdir()

    net, _ = load_gradernet(bundle)
    reference = GraderNet(HfBackbone(tiny_convnext()), VARIANTS["A"], len(MEASURE_KEEP))
    reference.load_state_dict(
        torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)
    )
    batch = batch_of(bag_list, cache)
    assert np.allclose(logits(net, batch), logits(reference, batch), atol=1e-6)


@pytest.mark.parametrize("missing", ["config.json", "model.pt"])
def test_missing_bundle_file_raises_a_clear_error(env, tmp_path, missing):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)
    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)
    (bundle / missing).unlink()

    with pytest.raises(RuntimeError) as caught:
        load_gradernet(bundle)
    assert missing in str(caught.value)


def test_export_refuses_a_non_empty_target(env, tmp_path):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)
    target = tmp_path / "bundle"
    target.mkdir()
    (target / "stale.txt").write_text("old")

    with pytest.raises(RuntimeError):
        export_gradernet(run_dir, target, refit=True)


def test_export_takes_the_refit_beta_from_the_cv_history(env, tmp_path):
    """A run dir without a ``beta`` field takes the mean of the folds' β, as refit does."""
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)
    config = json.loads((run_dir / "config.json").read_text())
    config.pop("beta")
    (run_dir / "config.json").write_text(json.dumps(config))
    (run_dir / "cv").mkdir()
    (run_dir / "cv" / "history.json").write_text(
        json.dumps({"betas": {"f0": [0.2, 0.0, 0.4], "f1": [0.4, 0.0, 0.6]}})
    )

    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True)

    assert json.loads((bundle / "config.json").read_text())["beta"] == pytest.approx(
        [0.3, 0.0, 0.5]
    )


def test_export_fold_bundle_uses_that_fold_seed_and_beta(env, tmp_path):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)
    source = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)
    cv = tmp_path / "cv-run"
    (cv / "folds").mkdir(parents=True)
    torch.save(
        {key: (value + 1.0 if value.is_floating_point() else value) for key, value in source.items()},
        cv / "folds" / "f0_s1.pt",
    )
    (cv / "history.json").write_text(
        json.dumps({"betas": {"f0": [0.1, 0.0, 0.25]}})
    )

    bundle = export_gradernet(
        cv, tmp_path / "bundle", refit=False, fold=0, seed=1, variant="A", backbone="tiny"
    )

    config = json.loads((bundle / "config.json").read_text())
    assert config["source"]["kind"] == "fold"
    assert config["source"]["fold"] == 0
    assert config["source"]["seed"] == 1
    assert config["beta"] == pytest.approx([0.1, 0.0, 0.25])
    weights = torch.load(bundle / "model.pt", map_location="cpu", weights_only=True)
    assert torch.equal(weights["head.1.bias"], source["head.1.bias"] + 1.0)
    load_gradernet(bundle)


def test_export_fold_needs_its_checkpoint(env, tmp_path):
    _, bag_list, cache = env
    cv = tmp_path / "cv-run"
    (cv / "folds").mkdir(parents=True)

    with pytest.raises(RuntimeError) as caught:
        export_gradernet(cv, tmp_path / "bundle", refit=False, fold=0, seed=0, variant="A")
    assert "f0_s0" in str(caught.value)


def test_export_records_the_cv_report_metrics(env, tmp_path):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)
    report = tmp_path / "report.json"
    heldout = {"exact": 0.61, "balanced": 0.44, "always_9_exact": 0.38, "n": 812}
    report.write_text(json.dumps({"heldout": heldout}))

    bundle = export_gradernet(run_dir, tmp_path / "bundle", refit=True, report=report)

    assert json.loads((bundle / "config.json").read_text())["metrics"] == {"heldout": heldout}


def test_export_refuses_a_missing_report(env, tmp_path):
    _, bag_list, cache = env
    run_dir = refit(tmp_path / "run", bag_list, cache)

    with pytest.raises(RuntimeError):
        export_gradernet(
            run_dir, tmp_path / "bundle", refit=True, report=tmp_path / "absent.json"
        )


# ---------------------------------------------------------------- CLI


def test_cli_gn_export_refit(env, tmp_path):
    settings, bag_list, cache = env
    result = CliRunner().invoke(
        cli.app, ["train-grader-net", "--refit-only", "--epochs", "1", "--tiny", "--seed", "0"]
    )
    assert result.exit_code == 0, result.output
    run_dir = sorted(settings.models_dir.iterdir())[0]

    out = tmp_path / "bundle"
    exported = CliRunner().invoke(
        cli.app, ["gn-export", "--run-dir", str(run_dir), "--refit", "--out", str(out)]
    )

    assert exported.exit_code == 0, exported.output
    assert "beta" in exported.output
    assert json.loads((out / "config.json").read_text())["source"]["kind"] == "refit"


def test_cli_gn_export_needs_a_source(env, tmp_path):
    settings, _, _ = env
    settings.models_dir.mkdir(parents=True, exist_ok=True)

    result = CliRunner().invoke(
        cli.app,
        ["gn-export", "--run-dir", str(tmp_path / "run"), "--out", str(tmp_path / "b")],
    )

    assert result.exit_code != 0
    assert "--refit" in result.output
