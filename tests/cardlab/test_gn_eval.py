"""Task 5: evaluation metrics, holder splits, raw-card scoring, ablations, adoption.

Offline only: synthetic oof frames and tiny bags with a filled cache; the one
``run_cv`` call trains five tiny folds on CPU for a single epoch. The raw-card rule
(Review Focus 4) is pinned here: a bag with only slab tokens has no raw view and is
never scored as raw.
"""
import numpy as np
import pandas as pd

from cardlab.cornernet import TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_eval import (
    ablation_table,
    adopt,
    compare_shipped,
    raw_view,
    score,
    wilson,
)
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import run_cv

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


def images(seed: int, chunks: int = 1) -> TokenImages:
    gen = np.random.default_rng(seed)
    photo = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8) for _ in range(chunks)]
    ref = [gen.integers(0, 256, (TOKEN_PX, TOKEN_PX, 3), dtype=np.uint8) for _ in range(chunks)]
    return TokenImages(photo=photo, ref=ref, ref_available=True, ref_aligned=False)


def make_bag(
    group: int,
    grade: float | None,
    fold: int | None,
    holders: tuple[str, ...] = ("slab", "raw"),
    train_only: bool = False,
    card_set_id: str = "sv01",
) -> Bag:
    tokens = [
        token(f"p{group}_{i}", region, holder=holder)
        for i, (region, holder) in enumerate(zip(("corner_tl", "surface_art"), holders))
    ]
    return Bag(
        group=group,
        card_id=f"{card_set_id}-{group:03d}",
        card_set_id=card_set_id,
        grade=grade,
        fold=fold,
        train_only=train_only,
        tokens=tokens,
        measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )


def filled_cache(tmp_path, bags: list[Bag]) -> TokenCache:
    cache = TokenCache(tmp_path / "cache")
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))
    return cache


def bags_5_folds_mixed_holders() -> list[Bag]:
    """Three sv01 bags per fold: one slab-only, one raw-only, one mixed."""
    bags: list[Bag] = []
    group = 1
    for fold in range(5):
        bags.append(make_bag(group, 8.0, fold, holders=("slab", "slab")))
        group += 1
        bags.append(make_bag(group, 9.0, fold, holders=("raw", "raw")))
        group += 1
        bags.append(make_bag(group, 10.0, fold, holders=("slab", "raw")))
        group += 1
    return bags


def groups_with_non_slab_tokens() -> set[int]:
    return {b.group for b in bags_5_folds_mixed_holders() if raw_view(b) is not None}


def slab_only_bag() -> Bag:
    return make_bag(1, 9.0, 0, holders=("slab", "slab"))


def mixed_bag() -> Bag:
    return make_bag(2, 9.0, 0, holders=("slab", "raw"))


def _row(group, grade, pred, split, holder_mix="slab", p=(0.1, 0.8, 0.1)) -> dict:
    return {
        "group": group,
        "fold": 0,
        "grade": grade,
        "p8": p[0],
        "p9": p[1],
        "p10": p[2],
        "pred": pred,
        "beta8": 0.0,
        "beta10": 0.0,
        "split": split,
        "holder_mix": holder_mix,
    }


def oof_fixture() -> pd.DataFrame:
    """Test rows grades [9, 9, 8, 10] with preds [9, 9, 9, 10]; seen rows all right."""
    test = [
        _row(1, 9.0, 9.0, "test", "slab"),
        _row(2, 9.0, 9.0, "test", "raw"),
        _row(3, 8.0, 9.0, "test", "mixed"),
        _row(4, 10.0, 10.0, "test", "slab", p=(0.1, 0.1, 0.8)),
    ]
    seen = [
        _row(5, 9.0, 9.0, "train_seen"),
        _row(6, 9.0, 9.0, "train_seen"),
    ]
    return pd.DataFrame(test + seen)


#: the number of genuine sv01 test rows in ``oof_fixture``.
n_sv01_test_rows = 4


def oof_with_train_only_rows() -> pd.DataFrame:
    frame = oof_fixture().copy()
    frame["train_only"] = False
    extra = pd.DataFrame(
        [
            _row(101, 9.0, 9.0, "test"),
            _row(102, 10.0, 10.0, "test", p=(0.1, 0.1, 0.8)),
        ]
    )
    extra["train_only"] = True
    return pd.concat([frame, extra], ignore_index=True)


def fake_scores() -> dict:
    return {
        "exact": 0.6,
        "balanced": 0.4,
        "log_loss": 0.9,
        "by_holder": {
            "slab": {"exact": 0.65},
            "raw": {"exact": 0.5, "exact_ci": (0.4, 0.6)},
        },
        "gap": 0.1,
    }


# ---------------------------------------------------------------- the eight tests


def test_wilson_known_value():
    lo, hi = wilson(20, 40)
    assert abs(lo - 0.352) < 0.005 and abs(hi - 0.648) < 0.005


def test_score_uses_only_test_rows_and_same_rows_baseline():
    s = score(oof_fixture())
    assert s["n"] == 4 and s["exact"] == 0.75 and s["always9_exact"] == 0.5 and s["gap"] == 0.25


def test_train_only_never_scored():
    assert score(oof_with_train_only_rows())["n"] == n_sv01_test_rows


def test_raw_score_excludes_slab_only_bags(tmp_path):
    assert raw_view(slab_only_bag()) is None
    raw = raw_view(mixed_bag())
    assert raw and all(t.holder != "slab" for t in raw.tokens)


def test_run_cv_writes_oof_raw(tmp_path):
    bags = bags_5_folds_mixed_holders()
    run_cv(
        bags,
        [],
        filled_cache(tmp_path, bags),
        VARIANTS["A"],
        TinyBackbone,
        (0,),
        tmp_path / "cv",
        max_epochs=1,
        device="cpu",
    )
    raw = pd.read_parquet(tmp_path / "cv" / "oof_raw.parquet")
    assert set(raw["group"]) == groups_with_non_slab_tokens()


def test_adopt_rules():
    ok, why = adopt(
        {"exact": 0.56, "always9_exact": 0.54, "balanced": 0.38},
        {"net_exact": 0.56, "shipped_exact": 0.45},
    )
    assert ok and why == []
    ok, why = adopt(
        {"exact": 0.55, "always9_exact": 0.54, "balanced": 0.36},
        {"net_exact": 0.55, "shipped_exact": 0.45},
    )
    assert not ok and why == ["balanced_guard"]


def test_compare_shipped_on_common_groups():
    r = compare_shipped(oof_fixture(), pd.DataFrame({"group": [1, 2, 99], "pred": [9, 8, 9]}))
    assert r["n_common"] == 2


def test_ablation_table_rows():
    t = ablation_table({k: fake_scores() for k in "ABCDEF"})
    assert list(t.index) == list("ABCDEF") and "question" in t.columns


# ---------------------------------------------------------------- the CLI


def test_grader_net_report_without_a_manifest_exits_cleanly(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cardlab import cli
    from cardlab.config import Settings

    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, data_root=tmp_path))
    result = CliRunner().invoke(cli.app, ["grader-net-report", "--runs", "some/run"])
    assert result.exit_code == 1 and "run `cardlab dataset` first" in result.output


def test_grader_net_report_writes_json_and_html(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from cardlab import cli
    from cardlab.config import Settings
    from tests.cardlab.test_grader import _manifest

    settings = Settings(_env_file=None, data_root=tmp_path, grader_min_per_grade=20)
    settings.dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest = _manifest()
    manifest.to_parquet(settings.dataset_dir / "manifest.parquet", index=False)

    run_dir = tmp_path / "models" / "grader-net-A-2026-11-30"
    cv = run_dir / "cv"
    cv.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"variant": "A"}))
    groups = sorted(manifest["group"].unique())[:10]
    oof = [_row(g, 9.0, 9.0, "test") for g in groups]
    oof += [_row(g, 9.0, 9.0, "train_seen") for g in groups[:2]]
    pd.DataFrame(oof).to_parquet(cv / "oof.parquet", index=False)
    pd.DataFrame([_row(g, 9.0, 9.0, "test", "raw") for g in groups[:5]]).to_parquet(
        cv / "oof_raw.parquet", index=False
    )

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    result = CliRunner().invoke(cli.app, ["grader-net-report", "--runs", str(run_dir)])
    assert result.exit_code == 0, result.output

    json_path = settings.dataset_dir / "grader_net_report.json"
    html_path = settings.dataset_dir / "grader_net_report.html"
    assert json_path.exists() and html_path.exists()
    report = json.loads(json_path.read_text())
    assert report["headline"] == "A" and report["ablation"] and report["raw_cards"]["A"]["n"] == 5
    assert "ADOPT" in result.output or "exact_vs_" in result.output or "balanced_guard" in result.output
