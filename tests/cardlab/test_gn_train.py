"""Task 4: fold training with inner validation, seeds, decision bias and refit.

Offline only: ``TinyBackbone`` (or ``tiny_convnext`` inside an ``HfBackbone``), a token
cache filled with synthetic 32 px squares and at most two epochs. Two behaviours from
the earlier reviews are pinned here by name:

- a labelled, non-train-only bag whose ``fold`` is ``None`` makes ``run_cv`` raise instead
  of quietly escaping every fold (Task 1 review, finding #1);
- ``train_one`` -- not ``GraderNet.__init__`` and not the caller's ``backbone_factory`` --
  decides whether the backbone trains, and a frozen backbone is forced to eval
  (Task 3 review, finding #2).
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from cardlab import gn_train
from cardlab.cornernet import HfBackbone, TinyBackbone
from cardlab.gn_data import MEASURE_KEEP, Bag, TokenRef
from cardlab.gn_model import VARIANTS
from cardlab.gn_tiles import TokenCache, TokenImages
from cardlab.gn_train import collate, predict, refit_final, run_cv, train_one, tune_bias
from cardlab.regions import REGION_NAMES
from tests.cardlab.tiny_hf import tiny_convnext

#: the synthetic token images are small: the network is a shape/spy subject, not a model.
TOKEN_PX = 32
GRADES = (8.0, 9.0, 10.0)
#: a balance guard no bias grid point can meet, for the fallback test.
IMPOSSIBLE_GUARD = 0.99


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
    """One token's cached images: ``chunks`` photo/ref squares (edges have several)."""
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
    regions: tuple[str, ...] = ("corner_tl", "surface_art"),
) -> Bag:
    tokens = [
        token(f"p{group}_{i}", region, holder=holder)
        for i, (region, holder) in enumerate(zip(regions, holders))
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


def bags_5_folds() -> list[Bag]:
    """Three sv01 bags per fold (one 8, one 9, one 10), holder mixes slab/raw/mixed."""
    bags: list[Bag] = []
    group = 1
    for fold in range(5):
        holders = (
            ("slab", "slab") if fold == 0 else ("raw", "raw") if fold == 1 else ("slab", "raw")
        )
        for grade in GRADES:
            bags.append(make_bag(group, grade, fold, holders=holders))
            group += 1
    return bags


def train_only_bags() -> list[Bag]:
    return [
        make_bag(901, 9.0, None, holders=("raw", "raw"), train_only=True, card_set_id="sv02"),
        make_bag(902, 10.0, None, holders=("slab", "raw"), train_only=True, card_set_id="sv02"),
    ]


def big_bag(n_tokens: int = 100, holder: str = "slab") -> Bag:
    tokens = [
        token(f"pbig{i}", REGION_NAMES[i % len(REGION_NAMES)], holder=holder)
        for i in range(n_tokens)
    ]
    return Bag(
        group=1,
        card_id="sv01-001",
        card_set_id="sv01",
        grade=9.0,
        fold=0,
        train_only=False,
        tokens=tokens,
        measure=np.zeros(len(MEASURE_KEEP), np.float32),
    )


def filled_cache(tmp_path, bags: list[Bag], chunks: int = 1) -> TokenCache:
    cache = TokenCache(tmp_path / "cache")
    for position, bag in enumerate(bags):
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index, chunks))
    return cache


def groups_in_fold(bags: list[Bag], fold: int) -> set[int]:
    return {b.group for b in bags if not b.train_only and b.fold == fold}


def cv_kwargs() -> dict:
    """CPU keeps the tiny runs deterministic and free of MPS op gaps."""
    return {"max_epochs": 1, "device": "cpu"}


# ---------------------------------------------------------------- spies


class Call:
    def __init__(self, train, val):
        self.train = [b.group for b in train]
        self.val = [b.group for b in val]


def spy_on_train_one(monkeypatch) -> list[Call]:
    """Record the group ids of every ``train_one`` call, then run the real trainer."""
    calls: list[Call] = []
    real = gn_train.train_one

    def spy(train, val, unlabelled, cache, cfg, backbone_factory, **kwargs):
        calls.append(Call(train, val))
        return real(train, val, unlabelled, cache, cfg, backbone_factory, **kwargs)

    monkeypatch.setattr(gn_train, "train_one", spy)
    return calls


# ---------------------------------------------------------------- decision bias


def skewed_probs_fixture():
    """Argmax predicts 9 for every row, and the exact-optimal β misses the balance guard.

    β = 0 is exact-optimal (all 120 rows predict 9: 0.833 exact, 0.333 balanced, below
    the guard). The only β that reaches balanced ≥ 0.40 is +0.06 on β8, which fixes the
    ten eights but breaks the forty weak nines: 0.583 exact, 0.533 balanced. So a
    ``tune_bias`` that ignores the guard picks a different β from an honest one.
    """
    rows = [
        ([0.40, 0.45, 0.15], 8.0, 10),   # eights: +0.06 fixes them
        ([0.40, 0.45, 0.15], 9.0, 40),   # weak nines: the same +0.06 breaks them
        ([0.10, 0.52, 0.38], 9.0, 60),   # strong nines: robust to every grid point
        ([0.35, 0.45, 0.20], 10.0, 10),  # tens: only +0.26 fixes them, at the nines' cost
    ]
    probs = np.array([row for row, _, count in rows for _ in range(count)])
    y = np.array([grade for _, grade, count in rows for _ in range(count)])
    return probs, y


def balanced(y, pred) -> float:
    recalls = [float(np.mean(np.asarray(pred)[y == grade] == grade)) for grade in np.unique(y)]
    return float(np.mean(recalls))


def exact(y, pred) -> float:
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


def pred_with(beta, probs):
    return np.array(GRADES)[np.argmax(probs + np.asarray(beta), axis=1)]


def test_tune_bias_respects_guard():
    probs, y = skewed_probs_fixture()     # argmax predicts 9 for everything
    assert balanced(y, pred_with(np.zeros(3), probs)) < 0.40  # the guard has to bind
    beta = tune_bias(probs, y, guard=0.40)
    pred = np.array([8, 9, 10])[np.argmax(probs + beta, 1)]
    assert balanced(y, pred) >= 0.40


def test_tune_bias_prefers_exact_when_guard_met():
    y = np.array([8.0] * 10 + [9.0] * 10 + [10.0] * 10)
    rows = ([0.10, 0.55, 0.35], [0.10, 0.60, 0.30], [0.10, 0.45, 0.45])
    probs = np.array([rows[0]] * 10 + [rows[1]] * 10 + [rows[2]] * 10)
    shifted = exact(y, pred_with(tune_bias(probs, y, guard=0.0), probs))
    assert shifted > exact(y, pred_with(np.zeros(3), probs))


def test_tune_bias_falls_back_to_balanced_when_the_guard_is_unreachable():
    probs = np.tile(np.array([0.30, 0.40, 0.30]), (30, 1))
    y = np.array([8.0] * 10 + [9.0] * 10 + [10.0] * 10)
    beta = tune_bias(probs, y, guard=IMPOSSIBLE_GUARD)
    # Nothing separates the classes, so every beta ties on balanced and the smallest wins.
    assert np.allclose(beta, 0.0)


# ---------------------------------------------------------------- batching


def test_collate_eval_takes_everything_train_samples(tmp_path):
    bag = big_bag(n_tokens=100)
    cache = filled_cache(tmp_path, [bag])
    assert collate([bag], cache, VARIANTS["A"], None)["token_bag"].shape[0] == 100
    train = collate([bag], cache, VARIANTS["A"], np.random.default_rng(0))
    assert train["token_bag"].shape[0] == 64


def test_collate_samples_at_most_four_chunks_per_edge_token(tmp_path):
    bag = make_bag(1, 9.0, 0, regions=("edge_t",), holders=("slab",))
    cache = filled_cache(tmp_path, [bag], chunks=6)
    assert collate([bag], cache, VARIANTS["A"], None)["photo"].shape[0] == 6
    train = collate([bag], cache, VARIANTS["A"], np.random.default_rng(0))
    assert 1 <= train["photo"].shape[0] <= 4


def test_collate_skips_tokens_missing_from_the_cache(tmp_path):
    bag = make_bag(1, 9.0, 0)
    cache = TokenCache(tmp_path / "partial")
    first = bag.tokens[0]
    cache.put(first.photo_id, first.tile_name, images(0))
    batch = collate([bag], cache, VARIANTS["A"], None)
    assert batch["token_bag"].tolist() == [0] and batch["photo"].shape[0] == 1
    assert batch["quality"].shape == (1, 4) and batch["measure"].shape == (
        1, 2 * len(MEASURE_KEEP)
    )


def test_collate_measure_is_values_then_mask(tmp_path):
    bag = make_bag(1, 9.0, 0)
    bag.measure[0] = np.nan
    cache = filled_cache(tmp_path, [bag])
    measure = collate([bag], cache, VARIANTS["A"], None)["measure"]
    n = len(MEASURE_KEEP)
    assert float(measure[0, 0]) == 0.0 and float(measure[0, n]) == 0.0
    assert float(measure[0, n + 1]) == 1.0


def test_collate_augments_only_in_train_mode_and_is_reproducible(tmp_path):
    bags = [make_bag(group, 9.0, 0, holders=("raw", "raw")) for group in range(1, 21)]
    cache = filled_cache(tmp_path, bags)
    evaluation = collate(bags, cache, VARIANTS["A"], None)
    first = collate(bags, cache, VARIANTS["A"], np.random.default_rng(0))
    again = collate(bags, cache, VARIANTS["A"], np.random.default_rng(0))
    assert torch.equal(first["photo"], again["photo"])          # same seed, same batch
    assert not torch.equal(first["photo"], evaluation["photo"])  # 40 raw tokens: augmentation fires
    assert first["photo"].shape == evaluation["photo"].shape     # it never changes geometry
    # Varian C has holder_aug off: the train batch is then pixel-identical to evaluation.
    assert torch.equal(
        collate(bags, cache, VARIANTS["C"], np.random.default_rng(0))["photo"], evaluation["photo"]
    )


# ---------------------------------------------------------------- train_one


def split_bags(bags: list[Bag]) -> tuple[list[Bag], list[Bag]]:
    return bags[:11], bags[11:]


def test_train_one_reports_val_loss_and_predicts_the_same_probs(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    train, val = split_bags(bags)
    result = train_one(
        train, val, [], cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=2, device="cpu"
    )

    assert isinstance(result, gn_train.TrainResult)
    assert result.val_probs.shape == (len(val), 3)
    assert np.allclose(result.val_probs.sum(axis=1), 1.0, atol=1e-5)
    assert result.val_groups == [b.group for b in val]
    assert 0 <= result.best_epoch < 2 and 1 <= len(result.history) <= 2
    assert np.isfinite(result.history[-1]["val_loss"])

    probs, attention = predict(
        result.state_dict, val, cache, VARIANTS["A"], TinyBackbone, device="cpu"
    )
    assert probs.shape == (len(val), 3) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    # the reported probs are the best epoch's
    assert np.allclose(probs, result.val_probs, atol=1e-5)
    assert len(attention) == len(val)
    assert all(len(a) == len(b.tokens) for a, b in zip(attention, val))


def test_train_one_never_sends_unlabelled_grades_to_the_loss(tmp_path):
    bags = bags_5_folds()
    pool = [make_bag(901, None, None, holders=("raw", "raw"), train_only=True, card_set_id="sv02")]
    cache = filled_cache(tmp_path, [*bags, *pool])
    train, val = split_bags(bags)
    # A None grade reaching corn_loss raises; the unlabelled pool must stay adversary-only.
    result = train_one(
        train, val, pool, cache, VARIANTS["A"], TinyBackbone, seed=0, max_epochs=2, device="cpu"
    )
    assert np.isfinite(result.history[-1]["val_loss"])


def staged_parameters(backbone: HfBackbone) -> tuple[list, list]:
    finetuned, frozen = [], []
    for name, parameter in backbone.named_parameters():
        (finetuned if ("stages.2." in name or "stages.3." in name) else frozen).append(parameter)
    return finetuned, frozen


def test_train_one_owns_the_freezing_rule(tmp_path):
    """A factory handing over a frozen wrapper must not stop ``train_one`` fine-tuning."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    made: list[HfBackbone] = []

    def frozen_factory() -> HfBackbone:
        made.append(HfBackbone(tiny_convnext(), trainable=False))
        return made[-1]

    train, val = split_bags(bags)
    train_one(
        train, val, [], cache, VARIANTS["A"], frozen_factory,
        seed=0, max_epochs=2, warmup_epochs=0, device="cpu",
    )

    finetuned, frozen = staged_parameters(made[0])
    assert finetuned and all(p.requires_grad for p in finetuned)
    assert frozen and not any(p.requires_grad for p in frozen)
    assert any(p.grad is not None for p in finetuned)  # it really took a step
    assert made[0].trainable is True  # the wrapper's train/eval policy follows train_one


def test_train_one_freezes_a_factory_that_hands_over_a_trainable_backbone(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    made: list[HfBackbone] = []

    def trainable_factory() -> HfBackbone:
        made.append(HfBackbone(tiny_convnext(), trainable=True))
        return made[-1]

    train, val = split_bags(bags)
    train_one(
        train, val, [], cache, VARIANTS["E"], trainable_factory,
        seed=0, max_epochs=2, warmup_epochs=0, device="cpu",
    )
    assert not any(p.requires_grad for p in made[0].parameters())
    assert any(p.grad is not None for p in made[0].parameters()) is False
    assert made[0].trainable is False


def test_train_one_alone_decides_when_the_backbone_trains(tmp_path):
    """Task 3 review finding #2: the freezing is ``train_one``'s call, epoch by epoch.

    ``GraderNet.__init__`` would leave stages 2-3 unfrozen for variant A from step one, so
    the only way the warmup epoch is frozen and the second is not is that ``train_one``
    re-applies ``set_trainable_stages`` itself -- and records what it chose.
    """
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    made: list[HfBackbone] = []

    def trainable_factory() -> HfBackbone:
        made.append(HfBackbone(tiny_convnext(), trainable=True))
        return made[-1]

    train, val = split_bags(bags)
    result = train_one(
        train, val, [], cache, VARIANTS["A"], trainable_factory,
        seed=0, max_epochs=2, warmup_epochs=1, device="cpu",
    )

    frozen, unfrozen = (entry["backbone_trainable"] for entry in result.history)
    assert frozen == 0 and unfrozen > 0  # warmup epoch frozen, then fine-tuning
    finetuned, rest = staged_parameters(made[0])
    assert finetuned and all(p.requires_grad for p in finetuned)
    assert rest and not any(p.requires_grad for p in rest)
    assert made[0].trainable is True


def test_frozen_backbone_stays_out_of_train_mode(tmp_path):
    """TinyBackbone's BatchNorm is the witness: a frozen backbone must not drift its stats."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    made: list[TinyBackbone] = []

    def factory() -> TinyBackbone:
        made.append(TinyBackbone())
        return made[-1]

    train, val = split_bags(bags)
    train_one(
        train, val, [], cache, VARIANTS["A"], factory, seed=0, max_epochs=2, device="cpu"
    )
    backbone = made[0]
    assert not any(p.requires_grad for p in backbone.parameters())  # no ``stages.N.`` names
    tracked = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert tracked and all(int(m.num_batches_tracked) == 0 for m in tracked)
    assert all(float(m.running_mean.abs().sum()) == 0.0 for m in tracked)


# ---------------------------------------------------------------- run_cv


def test_outer_fold_never_used_for_selection(tmp_path, monkeypatch):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    seen = spy_on_train_one(monkeypatch)
    run_cv(bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", **cv_kwargs())

    assert len(seen) == 5
    for fold, call in enumerate(seen):
        assert not ({*call.train, *call.val} & groups_in_fold(bags, fold))
        assert set(call.val) == groups_in_fold(bags, (fold + 1) % 5)


def test_train_only_always_in_train(tmp_path, monkeypatch):
    bags = [*bags_5_folds(), *train_only_bags()]
    cache = filled_cache(tmp_path, bags)
    seen = spy_on_train_one(monkeypatch)
    run_cv(bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", **cv_kwargs())

    extra = {b.group for b in train_only_bags()}
    assert len(seen) == 5 and all(extra <= set(call.train) for call in seen)


def test_run_cv_rejects_a_labelled_bag_with_no_fold(tmp_path, monkeypatch):
    """Task 1 review finding #1: such a bag must raise, never escape every fold."""
    bags = bags_5_folds()
    stray = make_bag(99, 9.0, None)
    cache = filled_cache(tmp_path, [*bags, stray])
    seen = spy_on_train_one(monkeypatch)

    with pytest.raises(ValueError) as raised:
        run_cv(
            [*bags, stray], [], cache, VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv",
            **cv_kwargs(),
        )
    message = str(raised.value)
    assert "99" in message and "sv01-099" in message
    assert seen == []  # it refuses before any fold is trained


def test_run_cv_never_scores_train_only_bags(tmp_path):
    bags = [*bags_5_folds(), *train_only_bags()]
    cache = filled_cache(tmp_path, bags)
    oof = run_cv(
        bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", **cv_kwargs()
    )

    extra = {b.group for b in train_only_bags()}
    assert not (set(oof["group"]) & extra)  # they join the fit, never the sv01 metrics


def test_run_cv_writes_oof_with_seen_rows(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    oof = run_cv(
        bags, [], cache, VARIANTS["A"], TinyBackbone, (0, 1), tmp_path / "cv", **cv_kwargs()
    )

    assert set(oof["split"]) == {"test", "train_seen"}
    assert oof[oof.split == "test"]["group"].is_unique
    assert set(oof["holder_mix"]) == {"slab", "raw", "mixed"}
    assert set(oof.columns) == {
        "group", "fold", "grade", "p8", "p9", "p10", "pred", "beta8", "beta10",
        "split", "holder_mix",
    }
    assert (tmp_path / "cv" / "oof.parquet").exists()
    for fold in range(5):
        for seed in (0, 1):
            path = tmp_path / "cv" / "folds" / f"f{fold}_s{seed}.pt"
            assert path.exists() and any(k.startswith("head.") for k in torch.load(path))
    history = json.loads((tmp_path / "cv" / "history.json").read_text())
    assert len(history["folds"]) == 10 and len(history["betas"]) == 5


def test_run_cv_averages_the_seeds(tmp_path, monkeypatch):
    seed_probs = {0: np.array([0.2, 0.5, 0.3]), 1: np.array([0.4, 0.3, 0.3])}
    bags = bags_5_folds()

    def fake_train_one(train, val, unlabelled, cache, cfg, factory, **kwargs):
        seed = kwargs["seed"]
        return gn_train.TrainResult(
            state_dict={"seed": seed},
            best_epoch=0,
            history=[],
            val_probs=np.tile(seed_probs[seed], (len(val), 1)),
            val_groups=[b.group for b in val],
        )

    def fake_predict_scored(state_dict, target, cache, cfg, factory, device=None):
        probs = np.tile(seed_probs[state_dict["seed"]], (len(target), 1))
        return probs, [np.ones(len(b.tokens)) for b in target], [b.group for b in target]

    monkeypatch.setattr(gn_train, "train_one", fake_train_one)
    monkeypatch.setattr(gn_train, "predict_scored", fake_predict_scored)
    oof = run_cv(
        bags, [], TokenCache(tmp_path / "c"), VARIANTS["A"], TinyBackbone, (0, 1),
        tmp_path / "cv", **cv_kwargs(),
    )

    test_rows = oof[oof.split == "test"]
    mean = np.mean([seed_probs[0], seed_probs[1]], axis=0)
    assert np.allclose(
        test_rows[["p8", "p9", "p10"]].to_numpy(), np.tile(mean, (len(test_rows), 1))
    )


def test_run_cv_scores_only_the_bags_its_models_could_read(tmp_path, monkeypatch):
    """A bag with no cached token is skipped, counted, and never shifts its neighbours.

    ``markers`` make every probability row's group self-evident (``p8 == group``), so a
    positional off-by-one from a skipped bag shows up as a wrong p8 -- which is what a
    bag left out of the batch would otherwise cause silently.
    """
    bags = bags_5_folds()
    missing = 1  # fold 0's first bag: the position a positional shift would overwrite
    cache = TokenCache(tmp_path / "partial")
    for position, bag in enumerate(bags):
        if bag.group == missing:
            continue
        for index, tok in enumerate(bag.tokens):
            cache.put(tok.photo_id, tok.tile_name, images(1000 * position + index))

    def cached_groups(target):
        return [
            b.group for b in target if any(cache.get(t.photo_id, t.tile_name) for t in b.tokens)
        ]

    def markers(groups):
        return np.array([[float(g), 1000.0 + g, 2000.0 + g] for g in groups]).reshape(-1, 3)

    def fake_predict(state_dict, target, token_cache, cfg, factory, device=None):
        return markers(cached_groups(target)), [np.ones(len(b.tokens)) for b in target]

    def fake_predict_scored(state_dict, target, token_cache, cfg, factory, device=None):
        groups = cached_groups(target)
        return markers(groups), [np.ones(len(b.tokens)) for b in target], groups

    monkeypatch.setattr(gn_train, "predict", fake_predict)
    monkeypatch.setattr(gn_train, "predict_scored", fake_predict_scored, raising=False)
    oof = run_cv(
        bags, [], cache, VARIANTS["A"], TinyBackbone, (0,), tmp_path / "cv", **cv_kwargs()
    )

    assert missing not in set(oof["group"])          # no row pretends to score it
    for group, row in oof.set_index("group").iterrows():
        # every row carries its own group's marker: nothing slid into its place
        assert (row["p8"], row["p9"]) == (float(group), 1000.0 + group)
    for fold in range(5):
        scored = set(oof[(oof.split == "test") & (oof.fold == fold)]["group"])
        assert scored == groups_in_fold(bags, fold) - ({missing} if fold == 0 else set())
    history = json.loads((tmp_path / "cv" / "history.json").read_text())
    assert history["skipped"]["f0"]["test"] == [missing]   # skipped, and reported
    assert [fold for fold in range(5) if history["skipped"][f"f{fold}"]["train_seen"]] == [
        1, 2, 3
    ]                                       # it is only in those folds' train (0 not in {f, f+1})
    assert history["skipped"]["f1"]["train_seen"] == [missing]


# ---------------------------------------------------------------- refit


def test_refit_writes_bundle(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    out = refit_final(bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, tmp_path / "m")

    assert (out / "final.pt").exists()
    config = json.loads((out / "config.json").read_text())
    assert config["epochs"] == 1 and len(config["beta"]) == 3
    assert config["variant"] == "A" and config["cfg"]["finetune"] is True


def test_refit_takes_the_mean_of_the_fold_biases(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    cv_dir = tmp_path / "cv"
    cv_dir.mkdir()
    rows = [
        {"fold": fold, "beta8": 0.1 * (fold + 1), "beta10": -0.1 * (fold + 1)}
        for fold in range(5)
    ]
    import pandas as pd

    pd.DataFrame(rows).to_parquet(cv_dir / "oof.parquet", index=False)
    out = refit_final(bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, cv_dir / "m")

    config = json.loads((out / "config.json").read_text())
    assert np.allclose(config["beta"], [0.3, 0.0, -0.3])


def real_shaped_oof_rows() -> tuple[pd.DataFrame, dict[int, list[float]]]:
    """The oof frame exactly as ``run_cv`` writes it, with distinct per-fold βs.

    Each fold's block is its ``test`` rows (fold *f*) followed by its ``train_seen``
    rows, which carry the *bag's own* fold. So fold 2's first frame row is a seen row
    from fold 0's block -- holding fold 0's β, not fold 2's.
    """
    betas = {fold: [0.1 * (fold + 1), 0.0, -0.1 * (fold + 1)] for fold in range(5)}
    rows: list[dict] = []
    for fold in range(5):
        beta8, _, beta10 = betas[fold]
        seen_folds = sorted(f for f in range(5) if f not in (fold, (fold + 1) % 5))
        for split, folds in (("test", [fold]), ("train_seen", seen_folds)):
            for own_fold in folds:
                for grade in GRADES:
                    rows.append(
                        {
                            "group": 100 * own_fold + int(grade),
                            "fold": own_fold,
                            "grade": grade,
                            "p8": 0.2,
                            "p9": 0.5,
                            "p10": 0.3,
                            "pred": 9.0,
                            "beta8": beta8,
                            "beta10": beta10,
                            "split": split,
                            "holder_mix": "slab",
                        }
                    )
    return pd.DataFrame(rows), betas


def test_refit_takes_the_outer_fold_biases_on_a_real_shaped_oof(tmp_path):
    """β8 = mean(0.1, 0.2, 0.3, 0.4, 0.5) = 0.3, not the 0.12 a seen-row dedup gives."""
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    cv_dir = tmp_path / "cv"
    cv_dir.mkdir()
    oof, betas = real_shaped_oof_rows()
    oof.to_parquet(cv_dir / "oof.parquet", index=False)
    history = cv_dir / "history.json"
    history.write_text(
        json.dumps(
            {"seeds": [0], "folds": {}, "betas": {f"f{f}": betas[f] for f in range(5)}}
        )
    )

    out = refit_final(bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, cv_dir / "m")
    assert np.allclose(json.loads((out / "config.json").read_text())["beta"], [0.3, 0.0, -0.3])

    # history.json is the authority; the oof's own test rows must agree without it.
    history.unlink()
    out = refit_final(bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, cv_dir / "m2")
    assert np.allclose(json.loads((out / "config.json").read_text())["beta"], [0.3, 0.0, -0.3])


def test_refit_records_the_backbone_the_run_used(tmp_path):
    bags = bags_5_folds()
    cache = filled_cache(tmp_path, bags)
    model = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    out = refit_final(
        bags, [], cache, VARIANTS["A"], lambda: TinyBackbone(), 1, 0,
        tmp_path / "named", backbone_name=model,
    )
    assert json.loads((out / "config.json").read_text())["backbone"] == model

    smoke = refit_final(bags, [], cache, VARIANTS["A"], TinyBackbone, 1, 0, tmp_path / "tiny")
    assert json.loads((smoke / "config.json").read_text())["backbone"] == "tiny"


def test_train_grader_net_cli_without_a_manifest_exits_cleanly(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from cardlab import cli
    from cardlab.config import Settings

    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, data_root=tmp_path))
    result = CliRunner().invoke(cli.app, ["train-grader-net", "--tiny", "--max-epochs", "1"])
    assert result.exit_code == 1 and "run `cardlab dataset` first" in result.output
