"""Task 9: multi-set collection, per-set raw files and the grade-8 sweep."""
import json

import httpx
import pandas as pd
import respx

from cardlab.collect import CallLedger, EbayClient, _match_confidence, collect_scope, read_ebay_raw
from cardlab.config import Settings
from cardlab.sets import SETS

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH = "https://api.ebay.com/buy/browse/v1/item_summary/search"
PAL_ID = next(set_id for set_id, info in SETS.items() if info.code == "PAL")
SV01_CARDS = pd.DataFrame(
    {"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]}
)
PAL_CARDS = pd.DataFrame(
    {"card_id": [f"{PAL_ID}-254"], "set_id": [PAL_ID], "local_id": ["254"], "name": ["Iono"]}
)


def _summary(i, title="Miraidon ex 253/198 PSA 10"):
    return {
        "itemId": f"v1|{i}|0",
        "legacyItemId": str(i),
        "title": title,
        "image": {"imageUrl": f"https://i.ebayimg.com/images/g/{i}/s-l500.jpg"},
        "price": {"value": "50"},
    }


def _client(tmp_path, cap=100):
    respx.post(TOKEN).mock(
        return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200})
    )
    return EbayClient("id", "secret", CallLedger(tmp_path / "ledger.json", cap))


def _settings(tmp_path):
    return Settings(_env_file=None, data_root=tmp_path)


@respx.mock
def test_other_set_rows_go_to_their_own_file(tmp_path):
    respx.get(url__startswith=SEARCH).mock(
        return_value=httpx.Response(
            200,
            json={"total": 1, "itemSummaries": [_summary(7, "Iono 254/193 Paldea Evolved PSA 10")]},
        )
    )
    settings = _settings(tmp_path)
    collect_scope(_client(tmp_path), PAL_CARDS, settings)
    assert (settings.raw_ebay_dir / f"{PAL_ID}.jsonl").exists()
    assert not (settings.raw_ebay_dir / "sv01.jsonl").exists()


def _write_raw(tmp_path, set_id, title, card_set_id, match_confidence="high"):
    settings = _settings(tmp_path)
    settings.raw_ebay_dir.mkdir(parents=True)
    row = {
        "source": "ebay_browse",
        "item_id": "1",
        "item_group": "1",
        "position": 0,
        "url": "u1",
        "card_id": f"{card_set_id}-254",
        "card_set_id": card_set_id,
        "card_local_id": "254",
        "match_confidence": match_confidence,
        "title": title,
    }
    (settings.raw_ebay_dir / f"{set_id}.jsonl").write_text(json.dumps(row) + "\n")
    return settings


def test_read_ebay_raw_keeps_own_set_titles(tmp_path):
    settings = _write_raw(
        tmp_path, PAL_ID, "Iono 254/193 Paldea Evolved PSA 10", PAL_ID, "high"
    )
    assert read_ebay_raw(settings.raw_ebay_dir).loc[0, "match_confidence"] == "high"


def test_sv01_row_naming_pal_still_mismatch(tmp_path):
    settings = _write_raw(
        tmp_path, "sv01", "Iono 254/193 Paldea Evolved PSA 10", "sv01", "high"
    )
    assert read_ebay_raw(settings.raw_ebay_dir).loc[0, "match_confidence"] == "mismatch"


@respx.mock
def test_grade8_sweep_has_its_own_key(tmp_path):
    route = respx.get(url__startswith=SEARCH).mock(
        return_value=httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]})
    )
    settings = _settings(tmp_path)
    client = _client(tmp_path)
    collect_scope(client, SV01_CARDS, settings, graded=True)
    n1 = route.call_count
    collect_scope(client, SV01_CARDS, settings, graded=True, grade=8.0)
    assert route.call_count > n1
    sweeps = [
        json.loads(line)
        for line in (settings.raw_ebay_dir / "sweeps.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {row["sweep"] for row in sweeps} == {"graded", "graded8"}
    assert route.calls[-1].request.url.params["q"].endswith("PSA 8")


def test_match_confidence_uses_set_total():
    assert _match_confidence("Iono 254/193 Paldea Evolved PSA 10", "254", PAL_ID) == "high"
    assert _match_confidence("Iono 254/193 PSA 10", "254", "sv01") == "mismatch"
    assert _match_confidence("Miraidon ex 253/198 PSA 10", "253", "sv01") == "high"


@respx.mock
def test_other_set_query_names_the_set(tmp_path):
    route = respx.get(url__startswith=SEARCH).mock(
        return_value=httpx.Response(
            200,
            json={"total": 1, "itemSummaries": [_summary(7, "Iono 254/193 Paldea Evolved PSA 10")]},
        )
    )
    collect_scope(_client(tmp_path), PAL_CARDS, _settings(tmp_path), graded=True, grade=8.0)
    query = route.calls[-1].request.url.params["q"]
    assert query == "Iono 254 Paldea Evolved PSA 8"
