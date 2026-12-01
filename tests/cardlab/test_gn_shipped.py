"""The live report compares against the SHIPPED grader (whole-branch review #2).

``grader-net-report`` used to re-train the shipped grader with ``train_grader``'s
default ``centering="edge"``, so ``shipped_exact`` described a mistuned model while the
adoption rule ``net_exact > shipped_exact`` claimed to be about the shipped bundle
(``grader-2026-11-18-b-align-dino``, whose ``refs.json`` says ``"centering": "align"``).

The rules pinned here:

* a shipped bundle that carries per-group held-out predictions is used directly
  (``shipped_source == "bundle"``) and is never re-trained;
* a bundle without them (the 2026-11-18 bundles) is re-trained with **its own**
  ``refs.json`` centering, and the report says so (``shipped_source == "retrained"``);
* `--shipped-model`` wins over the default, and the default is the newest
  ``models/grader-*`` that is a plain bundle, never a ``grader-net-*`` run directory;
* with no usable shipped grader the verdict is INCONCLUSIVE and no ``shipped_exact``
  is invented.

Offline only: fake bundles and oof frames under ``tmp_path``.
"""
import json
from types import SimpleNamespace

import pandas as pd

from cardlab import cli
from cardlab.config import Settings
from cardlab.gn_eval import compare_shipped
from cardlab.grader import GraderBundle

#: a perfect network (pred == grade) over these grades: exact 1.0, balanced 1.0,
#: always-9 0.4, so ``adopt`` passes the first two rules on its own.
GRADES = [8.0, 9.0, 10.0, 8.0, 9.0, 10.0, 8.0, 9.0, 10.0, 9.0]


# ---------------------------------------------------------------- fixtures


def _settings(tmp_path, models=()) -> Settings:
    settings = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"group": [f"g{i}" for i in range(len(GRADES))], "fold": 0}).to_parquet(
        settings.dataset_dir / "manifest.parquet", index=False
    )
    for name in models:
        (settings.models_dir / name).mkdir(parents=True, exist_ok=True)
    return settings


def _oof() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group": [f"g{i}" for i in range(len(GRADES))],
            "split": "test",
            "grade": GRADES,
            "pred": GRADES,
            "p8": [float(g == 8.0) for g in GRADES],
            "p9": [float(g == 9.0) for g in GRADES],
            "p10": [float(g == 10.0) for g in GRADES],
            "holder_mix": "slab",
        }
    )


def _run_dir(settings: Settings):
    run_dir = settings.models_dir / "grader-net-A-2026-11-30"
    cv = run_dir / "cv"
    cv.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"variant": "A"}))
    _oof().to_parquet(cv / "oof.parquet", index=False)
    return run_dir


def _frame(groups, pred=9.0) -> pd.DataFrame:
    return pd.DataFrame({"group": list(groups), "pred": [pred] * len(groups)})


def _bundle(directory, centering: str = "align") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "refs.json").write_text(json.dumps({"centering": centering}))


def _fake_load(heldout, centering="align"):
    return classmethod(lambda cls, directory: SimpleNamespace(heldout=heldout, centering=centering))


def _invoke(monkeypatch, settings: Settings, *args):
    from typer.testing import CliRunner

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "_grader_nn", lambda s, m: ({}, {}))
    result = CliRunner().invoke(cli.app, ["grader-net-report", *args])
    report = json.loads((settings.dataset_dir / "grader_net_report.json").read_text())
    return result, report


# ---------------------------------------------------------------- the three paths


def test_a_bundle_with_heldout_is_used_directly(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    run_dir = _run_dir(settings)
    shipped_dir = settings.models_dir / "grader-2026-12-01-a-align-dino"
    _bundle(shipped_dir)
    heldout = _frame(["g0", "g1", "g2", "g3", "g4", "g5"])
    monkeypatch.setattr(GraderBundle, "load", _fake_load(heldout))

    def no_retrain(*args, **kwargs):  # pragma: no cover - only runs on a regression
        raise AssertionError("the report re-trained a bundle that already had heldout")

    monkeypatch.setattr("cardlab.grader.train_grader", no_retrain)

    result, report = _invoke(monkeypatch, settings, "--runs", str(run_dir))

    assert result.exit_code == 0, result.output
    assert report["shipped_source"] == "bundle"
    assert report["shipped_model"] == str(shipped_dir)
    expected = compare_shipped(_oof(), heldout)
    assert report["compare_shipped"]["n_common"] == expected["n_common"] == 6
    assert report["compare_shipped"]["shipped_exact"] == expected["shipped_exact"]


def test_a_bundle_without_heldout_is_retrained_with_its_own_centering(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    run_dir = _run_dir(settings)
    shipped_dir = settings.models_dir / "grader-2026-11-18-b-align-dino"
    _bundle(shipped_dir, centering="align")
    monkeypatch.setattr(GraderBundle, "load", _fake_load(None))
    retrained = _frame(["g0", "g1", "g2"])
    seen: list[str] = []

    def spy(manifest, settings, nn=None, probes=None, centering="edge"):
        seen.append(centering)
        return SimpleNamespace(heldout=retrained, centering=centering)

    monkeypatch.setattr("cardlab.grader.train_grader", spy)

    result, report = _invoke(
        monkeypatch, settings, "--runs", str(run_dir), "--shipped-model", str(shipped_dir)
    )

    assert result.exit_code == 0, result.output
    assert seen == ["align"], "the shipped bundle's refs.json centering never reached train_grader"
    assert report["shipped_source"] == "retrained"
    assert report["shipped_centering"] == "align"
    assert report["compare_shipped"]["shipped_exact"] == compare_shipped(_oof(), retrained)[
        "shipped_exact"
    ]
    assert "align" in result.output and "held-out" in result.output


def test_no_shipped_grader_makes_the_verdict_inconclusive(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    run_dir = _run_dir(settings)

    def no_retrain(*args, **kwargs):  # pragma: no cover - only runs on a regression
        raise AssertionError("the report re-trained with no shipped bundle to compare against")

    monkeypatch.setattr("cardlab.grader.train_grader", no_retrain)

    result, report = _invoke(monkeypatch, settings, "--runs", str(run_dir))

    assert result.exit_code == 0, result.output
    assert report["compare_shipped"] is None, "no shipped_exact may be invented"
    assert report["shipped_source"] == "none"
    assert report["adoption"]["inconclusive"] is True
    assert report["adoption"]["adopt"] is False
    assert "exact_vs_shipped" in report["adoption"]["failed"]
    assert "INCONCLUSIVE" in result.output and "exact_vs_shipped" in result.output


# ---------------------------------------------------------------- selection


def test_default_shipped_model_is_the_newest_plain_grader_bundle(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    run_dir = _run_dir(settings)
    _bundle(settings.models_dir / "grader-2026-11-01-a-edge")
    chosen = settings.models_dir / "grader-2026-11-18-b-align-dino"
    _bundle(chosen)
    # a GraderNet run directory sorts after both by name and must never be picked
    _bundle(settings.models_dir / "grader-net-A-2026-12-01", centering="align")
    monkeypatch.setattr(
        GraderBundle, "load", _fake_load(_frame(["g0", "g1"]), centering="align")
    )

    result, report = _invoke(monkeypatch, settings, "--runs", str(run_dir))

    assert result.exit_code == 0, result.output
    assert report["shipped_model"] == str(chosen)
    assert report["shipped_source"] == "bundle"


# ---------------------------------------------------------------- the join and the rules


def test_report_adopts_when_the_network_beats_the_shipped_bundle(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    run_dir = _run_dir(settings)
    _bundle(settings.models_dir / "grader-2026-12-01-a-align-dino")
    # always-9 on every group: shipped_exact 0.4 against the perfect network's 1.0
    monkeypatch.setattr(GraderBundle, "load", _fake_load(_frame([f"g{i}" for i in range(10)])))

    result, report = _invoke(monkeypatch, settings, "--runs", str(run_dir))

    assert result.exit_code == 0, result.output
    assert report["compare_shipped"]["n_common"] == 10
    assert report["compare_shipped"]["net_exact"] == 1.0
    assert report["compare_shipped"]["shipped_exact"] == 0.4
    assert report["adoption"] == {"adopt": True, "failed": [], "headline": "A"}
    assert "ADOPT" in result.output


def test_report_does_not_adopt_when_the_network_only_ties_the_shipped_bundle(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path)
    run_dir = _run_dir(settings)
    _bundle(settings.models_dir / "grader-2026-12-01-a-align-dino")
    perfect = pd.DataFrame({"group": [f"g{i}" for i in range(10)], "pred": GRADES})
    monkeypatch.setattr(GraderBundle, "load", _fake_load(perfect))

    result, report = _invoke(monkeypatch, settings, "--runs", str(run_dir))

    assert result.exit_code == 0, result.output
    assert report["compare_shipped"]["shipped_exact"] == 1.0
    assert report["adoption"]["adopt"] is False
    assert report["adoption"]["failed"] == ["exact_vs_shipped"]
