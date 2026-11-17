import numpy as np, pandas as pd
from cardlab.config import Settings
from cardlab.probe import ProbeSet, fit_all, fit_probe, nested_outputs

S = Settings(_env_file=None)


def _data(n=150, d=64, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    grade = rng.choice([8.0, 9.0, 10.0], size=n)
    x = rng.normal(size=(n, d)).astype(np.float32)
    if signal:
        x[:, 0] += 3 * (grade - 9)
    table = pd.DataFrame({"photo_id": [f"p{i}" for i in range(n)], "tile_name": "corner_tl", "kind": "corner", "model_name": "fake",
                          "row": range(n), "group": [f"g{i}" for i in range(n)], "fold": np.arange(n) % 5, "grade": grade})
    return table, x


def test_out_of_fold_probabilities_track_the_grade():
    table, x = _data()
    out = nested_outputs(table, x, S)["final"]
    assert set(out.columns) == {"nn_p8", "nn_p9", "nn_p10", "nn_grade"}
    assert np.allclose(out[["nn_p8", "nn_p9", "nn_p10"]].sum(axis=1), 1.0)
    assert np.corrcoef(out.nn_grade, table.grade)[0, 1] > 0.6


def test_out_of_fold_outputs_cannot_see_the_answer():
    table, x = _data(signal=False)
    nested = nested_outputs(table, x, S)
    assert set(nested) == {0, 1, 2, 3, 4, "final"}
    for key in (0, "final"):
        assert abs(np.corrcoef(nested[key].nn_grade, table.grade)[0, 1]) < 0.25


def test_fold_f_is_scored_by_probes_that_never_saw_it():
    table, x = _data()
    nested = nested_outputs(table, x, S)
    held, rest = (table.fold == 0).to_numpy(), (table.fold != 0).to_numpy()
    outer = fit_probe(x[rest], table.grade.to_numpy()[rest], S.probe_components)
    p10 = outer.predict_proba(x[held])[:, list(outer.classes_).index(10.0)]
    assert np.allclose(nested[0].nn_p10.to_numpy()[held], p10)


def test_thin_data_gives_nan_not_a_crash():
    table, x = _data(n=11)
    table.loc[table.fold == 2, "grade"] = np.nan
    assert nested_outputs(table, x, S)["final"].nn_grade.isna().all()
    assert np.isnan(fit_all(table.assign(kind="edge"), x, S).predict("corner", x).nn_grade).all()


def test_probes_survive_a_round_trip(tmp_path):
    table, x = _data()
    probes = fit_all(table, x, S); probes.save(tmp_path / "p")
    assert np.allclose(ProbeSet.load(tmp_path / "p").predict("corner", x).nn_grade, probes.predict("corner", x).nn_grade)
