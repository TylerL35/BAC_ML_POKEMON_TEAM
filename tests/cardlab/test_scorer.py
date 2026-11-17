import numpy as np
import pandas as pd
from cardlab.config import Settings
from cardlab.regions import REGION_NAMES, SharpnessRefs
from cardlab.scorer import FEATURE_COLUMNS, ScorerBundle, coverage, listing_features, train

S = Settings(_env_file=None)


def _manifest(n_cards=12, per_card=8, signal=True, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for c in range(n_cards):
        for i in range(per_card):
            grade = float(rng.choice([7, 8, 9, 10], p=[0.1, 0.15, 0.4, 0.35]))
            wear = (10 - grade) / 3 if signal else rng.random()
            for name in REGION_NAMES:
                rows.append({
                    "photo_id": f"p{c}-{i}", "item_group": f"g{c}-{i}", "group": f"g{c}-{i}", "card_id": f"sv01-{c:03d}",
                    "fold": c % 5, "tile_name": name, "is_back": False, "gradable": True, "holder": "none",
                    "anomaly_border": np.clip(wear + rng.normal(0, 0.05), 0, 1), "anomaly_silhouette": np.clip(wear + rng.normal(0, 0.05), 0, 1),
                    "whitening_frac": wear * 0.2, "outline_dev_mm": wear, "sharpness": 0.001 + 0.001 * rng.random(), "glare_frac": 0.0,
                    "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True, "px_per_mm": 14.0,
                    "label_lo": grade, "label_hi": grade, "label_source_rank": 1})
    return pd.DataFrame(rows)


def test_features_never_identify_the_card():
    assert not any(k in c for c in FEATURE_COLUMNS for k in ("card_id", "rarity", "identity"))
    assert len(FEATURE_COLUMNS) == 2 * 9 * 6 + 8


def test_best_gradable_view_and_coverage():
    m = _manifest(n_cards=1, per_card=1)
    f = listing_features(m)
    assert set(f) == set(FEATURE_COLUMNS) and f["n_gradable"] == 9 and np.isnan(f["back__corner_tl__sharpness"])
    assert coverage(f) == (True, None)
    m.loc[m.tile_name != "corner_tl", "gradable"] = False
    ok, reason = coverage(listing_features(m))
    assert ok is False and reason.startswith("1 of 9 regions gradable")


def test_training_beats_the_baseline_when_there_is_signal_and_says_so_when_not():
    good = train(_manifest(signal=True), S)
    assert good.metrics["beats_baseline"] is True and good.metrics["mae_heldout"] < good.metrics["baseline_mae"]
    assert good.label_basis == [1] and good.trained_range == (7.0, 10.0)
    bad = train(_manifest(signal=False), S)
    assert bad.metrics["beats_baseline"] is False


def test_prediction_is_clipped_honest_and_survives_a_round_trip(tmp_path):
    b = train(_manifest(), S)
    f = listing_features(_manifest(n_cards=1, per_card=1))
    worst = {**f, **{c: 1.0 for c in FEATURE_COLUMNS if "anomaly" in c}}
    p = b.predict(worst)
    assert p.can_tell and 7.0 <= p.score <= 10.0 and p.interval[0] >= 7.0 and p.interval[1] <= 10.0
    none = b.predict({**f, "n_gradable": 1.0, **{c: np.nan for c in FEATURE_COLUMNS if "__" in c and "corner_tl" not in c}})
    assert none.can_tell is False and none.score is None and none.reason
    b.save(tmp_path / "scorer-test")
    again = ScorerBundle.load(tmp_path / "scorer-test")
    assert again.predict(worst).score == p.score and isinstance(again.sharpness_refs, SharpnessRefs)
