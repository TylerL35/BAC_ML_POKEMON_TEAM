# tests/cardlab/test_grader.py
import numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.grader import NN_COLUMNS, GraderBundle, exact_metrics, grader_features, train_grader
from cardlab.regions import REGION_NAMES

S = Settings(_env_file=None, grader_min_per_grade=20)


def _manifest(n_cards=15, per_card=12, signal_in_nn=True, signal_in_measure=False, eights=True, seed=0):
    rng = np.random.default_rng(seed); rows = []
    grades = [8.0, 9.0, 10.0] if eights else [9.0, 10.0]
    for c in range(n_cards):
        for i in range(per_card):
            g = float(rng.choice(grades))
            border = (10 - g) / 2 + rng.normal(0, 0.02) if signal_in_measure else rng.random()
            for name in REGION_NAMES:
                rows.append({"photo_id": f"p{c}-{i}", "group": f"g{c}-{i}", "card_id": f"sv01-{c:03d}", "fold": c % 5,
                             "tile_name": name, "is_back": False, "gradable": True, "holder": "slab",
                             "anomaly_border": border, "anomaly_silhouette": rng.random(), "whitening_frac": rng.random() * 0.1,
                             "outline_dev_mm": rng.random(), "sharpness": 0.001 + 0.001 * rng.random(), "glare_frac": 0.0,
                             "centering_lr": 0.5, "centering_tb": 0.5, "centering_measurable": True, "px_per_mm": 14.0,
                             "label_lo": g, "label_hi": g, "label_source_rank": 1,
                             "nn_p10": float(g == 10.0) * 0.8 + 0.1 if signal_in_nn else rng.random(),
                             "nn_grade": g + rng.normal(0, 0.2) if signal_in_nn else 9 + rng.normal(0, 0.6)})
    return pd.DataFrame(rows)


def _nn(m):
    cols = m[["nn_p10", "nn_grade"]].assign(nn_p8=np.nan, nn_p9=np.nan)
    return {"dinov3": {k: cols for k in [0, 1, 2, 3, 4, "final"]}}


def test_features_include_nn_columns_only_when_asked():
    m = _manifest(n_cards=1, per_card=1)
    assert not set(NN_COLUMNS) & set(grader_features(m, with_nn=False))
    assert set(NN_COLUMNS) <= set(grader_features(m, with_nn=True)) and len(NN_COLUMNS) == 36


def test_network_is_kept_when_it_earns_it_and_dropped_when_not():
    good = _manifest(signal_in_nn=True)
    kept = train_grader(good, S, nn=_nn(good))
    v = kept.metrics["variants"]
    assert kept.variant == "measure+dinov3" and v["measure+dinov3"]["balanced"] >= v["measure"]["balanced"] + 0.03
    strong = _manifest(signal_in_nn=False, signal_in_measure=True, seed=1)   # the network adds nothing here
    assert train_grader(strong, S, nn=_nn(strong)).variant == "measure"


def test_too_few_eights_falls_back_to_9_vs_10():
    m = _manifest(eights=False)
    b = train_grader(m, S, nn=_nn(m))
    assert b.trained_range == (9.0, 10.0) and 8.0 in b.metrics["short_grades"] and b.classes == [9.0, 10.0]


def test_metrics_and_probabilities(tmp_path):
    out = exact_metrics([8, 9, 10, 10], [8.2, 9.6, 9.7, 10.0])
    assert out["exact"] == 0.75 and out["ten_vs_not"] == 0.75 and out["confusion"]["9→10"] == 1
    assert np.isnan(exact_metrics([], [])["balanced"])
    m = _manifest()
    b = train_grader(m, S, nn=_nn(m))
    p = b.predict(grader_features(m[m.group == m.group.iloc[0]], with_nn=b.variant != "measure"))
    assert p.can_tell and abs(sum(p.probs.values()) - 1) < 1e-6 and 8.0 <= p.score <= 10.0
    b.save(tmp_path / "g")
    assert GraderBundle.load(tmp_path / "g").variant == b.variant


def test_by_holder_present_and_sums_to_heldout():
    m = _manifest()
    b = train_grader(m, S, nn=_nn(m))
    v = b.metrics["variants"][b.variant]
    by_holder = v["by_holder"]
    assert "slab" in by_holder and "other" in by_holder
    assert by_holder["slab"]["n"] + by_holder["other"]["n"] == sum(v["n_per_grade"].values())
    assert by_holder["slab"]["n"] > 0
