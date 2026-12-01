"""The `value` path end to end.  Prices are SYNTHETIC, generated only to exercise the code."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .conftest import has_data
from .test_pipeline import synthetic_listings

pytestmark = pytest.mark.skipif(not has_data("catalog.parquet"), reason="run `pokeprice catalog` first")
EXAMPLE = json.loads((Path(__file__).parent.parent / "docs" / "cardlab_example.json").read_text())


@pytest.fixture(scope="module")
def trained():
    from pokeprice import model
    from pokeprice.dataset import clean_listings

    df = clean_listings(synthetic_listings())
    return df, model.train(df, do_eval=False, save=False)


@pytest.fixture
def s(tmp_path):
    from pokeprice.settings import load_settings

    return load_settings(tmp_path / "none.json")


def card(card_id, **kw):
    obj = copy.deepcopy(EXAMPLE)
    obj.pop("card_name")
    obj["card_id"] = card_id
    obj.update(kw)
    return obj


def test_expected_value_and_no_decision_without_prices(trained, s):
    from pokeprice.value import format_value_report, value_card

    df, b = trained
    cid = df.card_id.iloc[0]
    r = value_card(card(cid), bundle=b, settings=s, history=pd.DataFrame())
    by = r["prices"]["by_grade"]
    assert list(by) == [10, 9, 8]
    ev = sum(v["probability"] * v["price"] for v in by.values())
    assert r["expected_value"]["if_graded"] == pytest.approx(ev, abs=0.02)
    assert r["prices"]["raw"]["source"] == "model" and r["decision"] is None and r["hold_time"] is None
    assert any("8 or lower" in w for w in r["warnings"])
    assert any("trained without any Cardlab" in w for w in r["warnings"])
    assert "Give --paid" in format_value_report(r)


def test_decision_and_hold_time(trained, s):
    from pokeprice.economics import grade_decision
    from pokeprice.value import format_value_report, value_card

    df, b = trained
    cid = df.card_id.iloc[0]
    r = value_card(card(cid), paid=40.0, raw_price=55.0, bundle=b, settings=s, history=pd.DataFrame())
    assert r["prices"]["raw"]["used_for_decision"] == 55.0 and r["prices"]["raw"]["source"] == "you"
    prices = {g: v["price"] for g, v in r["prices"]["by_grade"].items()}
    probs = {g: v["probability"] for g, v in r["prices"]["by_grade"].items()}
    again = grade_decision(55.0, prices, probs, s, paid=40.0)
    assert r["decision"]["recommendation"] == again["recommendation"]
    assert r["decision"]["grade_then_sell"]["expected_net"] == pytest.approx(
        again["grade_then_sell"]["expected_net"], abs=0.05)
    assert r["decision"]["sell_raw_now"]["profit"] == pytest.approx(55 - (0.1325 * 55 + 0.40) - 40, abs=0.01)
    h = r["hold_time"]
    assert h["available"] and h["paid"] == 40.0
    assert h["sell_raw"]["central"]["status"] in {"profitable_now", "hold", "not_within_horizon"}
    text = format_value_report(r)
    assert "Recommendation:" in text and "Hold time to profit" in text
    # Only --raw-price: decision without profit figures; hold time explains it needs --paid.
    r = value_card(card(cid), raw_price=55.0, bundle=b, settings=s, history=pd.DataFrame())
    assert r["decision"]["sell_raw_now"]["profit"] is None and r["hold_time"]["available"] is False


@pytest.mark.parametrize("kw", [{"paid": -1}, {"raw_price": float("nan")}, {"paid": "40"}])
def test_bad_prices_rejected(trained, s, kw):
    from pokeprice.value import value_card

    df, b = trained
    with pytest.raises(ValueError):
        value_card(card(df.card_id.iloc[0]), bundle=b, settings=s, **kw)


def test_unknown_card_still_priced_with_warning(trained, s):
    from pokeprice.value import value_card

    df, b = trained
    unseen = next(c for c in ("sv1-1", "sv1-2", "sv1-3", "sv1-4") if c not in set(df.card_id))
    r = value_card(card(unseen), bundle=b, settings=s, history=pd.DataFrame())
    assert r["prices"]["raw"]["price"] > 0 and any("extrapolated" in w for w in r["warnings"])


def test_region_features_change_prices_once_trained_with_cardlab(s):
    """Plant: raw price falls with whitening on the front bottom-left corner.  After importing Cardlab
    results for the training listings, the model must price a whitened card lower."""
    from pokeprice import model
    from pokeprice.cardlab import FEATURE_COLUMNS
    from pokeprice.dataset import clean_listings, merge_cardlab
    from pokeprice.value import value_card

    rng = np.random.default_rng(3)
    df = clean_listings(synthetic_listings(seed=5))
    w = rng.uniform(0, 0.3, len(df))
    raw = ~df.is_graded.astype(bool)
    df.loc[raw, "total_price"] = df.loc[raw, "total_price"] * np.exp(-6.0 * w[raw.to_numpy()])
    cl = pd.DataFrame({"item_id": df.item_id, "cl_card_id": df.card_id})
    for c in FEATURE_COLUMNS:
        cl[c] = np.nan
    cl["cl_front_corner_bl_whitening"] = w
    cl.loc[cl.index[:3], "cl_card_id"] = "sv1-1"            # wrong card: must not be attached
    merged, stats = merge_cardlab(df, cl)
    assert stats["card_mismatch"] == sum(df.card_id.iloc[:3] != "sv1-1")
    assert merged.loc[:2, "cl_front_corner_bl_whitening"].isna().sum() == stats["card_mismatch"]
    b = model.train(merged, do_eval=False, save=False)
    assert b["cardlab_listings"] == len(df) - stats["card_mismatch"]

    cid = df.card_id.value_counts().index[0]

    def raw_price(whitening):
        obj = card(cid)
        obj["regions"]["front"]["corner_bl"]["whitening"] = whitening
        r = value_card(obj, bundle=b, settings=s, history=pd.DataFrame())
        assert not any("trained without any Cardlab" in x for x in r["warnings"])
        return r["prices"]["raw"]["price"]

    assert raw_price(0.28) < 0.6 * raw_price(0.01)


def test_cli_value(trained, tmp_path, monkeypatch, capsys):
    from pokeprice import cli, config, model

    df, b = trained
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(config, "HISTORY_PATH", tmp_path / "history.parquet")
    import joblib

    joblib.dump(b, config.MODEL_PATH)
    assert model.load_bundle() is not None
    f = tmp_path / "card.json"
    f.write_text(json.dumps(card(df.card_id.iloc[0])))
    assert cli.main(["value", str(f), "--paid", "40", "--raw-price", "55"]) == 0
    out = capsys.readouterr().out
    assert "Expected value:" in out and "Recommendation:" in out
    assert cli.main(["value", str(f), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(card(df.card_id.iloc[0], schema_version=7)))
    assert cli.main(["value", str(bad)]) == 1
    assert "schema_version" in capsys.readouterr().err


def test_cli_cardlab_import(tmp_path, monkeypatch, capsys):
    import pandas as pd

    from pokeprice import cli, config

    monkeypatch.setattr(config, "CARDLAB_FEATURES_PATH", tmp_path / "cl.parquet")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.json").write_text(json.dumps(dict(EXAMPLE, listing_item_id="v1|1|0")))
    (tmp_path / "in" / "b.json").write_text(json.dumps(dict(EXAMPLE, listing_item_id="v1|2|0", schema_version=9)))
    assert cli.main(["cardlab-import", str(tmp_path / "in")]) == 0
    assert "schema_version" in capsys.readouterr().err
    assert list(pd.read_parquet(config.CARDLAB_FEATURES_PATH).item_id) == ["v1|1|0"]
    (tmp_path / "in" / "b.json").write_text(json.dumps(dict(EXAMPLE, listing_item_id="v1|2|0")))
    assert cli.main(["cardlab-import", str(tmp_path / "in" / "b.json")]) == 0
    assert sorted(pd.read_parquet(config.CARDLAB_FEATURES_PATH).item_id) == ["v1|1|0", "v1|2|0"]


def test_http_value(trained, monkeypatch):
    """The POST /value handler, called directly (no HTTP client package needed)."""
    from fastapi import HTTPException

    from pokeprice import model, server

    df, b = trained
    monkeypatch.setattr(model, "load_bundle", lambda: b)
    assert any(getattr(r, "path", None) == "/value" and "POST" in r.methods for r in server.app.routes)
    body = server.value({"cardlab": card(df.card_id.iloc[0]), "paid": 40, "raw_price": 55})
    from fastapi.encoders import jsonable_encoder

    assert json.loads(json.dumps(jsonable_encoder(body)))["result"]["card"]["card_id"] == df.card_id.iloc[0]
    assert body["result"]["decision"]["recommendation"] in {"grade", "sell_raw"} and "Expected value" in body["report"]
    for bad in ({"cardlab": card("sv99-1")}, {"nope": 1}, {"cardlab": card(df.card_id.iloc[0]), "paid": -5}):
        with pytest.raises(HTTPException) as e:
            server.value(bad)
        assert e.value.status_code == 400
