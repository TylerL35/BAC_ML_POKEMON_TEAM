# tests/cardlab/test_collect_stage2.py
import json
import httpx, pandas as pd, respx
from cardlab.collect import CallLedger, EbayClient, collect_galleries, collect_scope, read_ebay_raw
from cardlab.config import Settings

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH = "https://api.ebay.com/buy/browse/v1/item_summary/search"
ITEM = "https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id"
CARDS = pd.DataFrame({"card_id": ["sv01-253"], "set_id": ["sv01"], "local_id": ["253"], "name": ["Miraidon ex"]})


def _summary(i, title="Miraidon ex 253/198 PSA 10"):
    return {"itemId": f"v1|{i}|0", "legacyItemId": str(i), "title": title,
            "image": {"imageUrl": f"https://i.ebayimg.com/images/g/{i}/s-l500.jpg"}, "price": {"value": "50"}}


def _client(tmp_path, cap=100):
    respx.post(TOKEN).mock(return_value=httpx.Response(200, json={"access_token": "t", "expires_in": 7200}))
    return EbayClient("id", "secret", CallLedger(tmp_path / "ledger.json", cap))


@respx.mock
def test_paging_stops_when_ebay_runs_out_and_is_not_repeated(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(side_effect=[
        httpx.Response(200, json={"total": 250, "itemSummaries": [_summary(i) for i in range(200)]}),
        httpx.Response(200, json={"total": 250, "itemSummaries": [_summary(i) for i in range(200, 250)]})])
    client = _client(tmp_path)
    assert collect_scope(client, CARDS, s) == 250 and route.call_count == 2
    assert collect_scope(client, CARDS, s) == 0 and route.call_count == 2
    sweeps = [json.loads(l) for l in (s.raw_ebay_dir / "sweeps.jsonl").read_text().splitlines()]
    assert [(w["sweep"], w["offset"], w["n"], w["total"]) for w in sweeps] == [("general", 0, 200, 250), ("general", 200, 50, 250)]


@respx.mock
def test_refresh_sweeps_again_without_duplicating_rows(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(side_effect=[
        httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}),
        httpx.Response(200, json={"total": 2, "itemSummaries": [_summary(7), _summary(8)]})])
    client = _client(tmp_path)
    collect_scope(client, CARDS, s)
    assert collect_scope(client, CARDS, s, refresh=True) == 1 and route.call_count == 2
    assert sorted(read_ebay_raw(s.raw_ebay_dir).item_id) == ["7", "8"]


@respx.mock
def test_graded_sweep_uses_the_query_and_filter(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    route = respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"total": 1, "itemSummaries": [_summary(7)]}))
    collect_scope(_client(tmp_path), CARDS, s, graded=True)
    params = route.calls[0].request.url.params
    assert params["q"] == "Miraidon ex 253 PSA" and params["filter"] == "conditionIds:{2750}"
    (tmp_path / "b").mkdir()
    no_filter = Settings(_env_file=None, data_root=tmp_path / "b", graded_search_filter="")
    collect_scope(_client(tmp_path / "b"), CARDS, no_filter, graded=True)
    assert "filter" not in route.calls[-1].request.url.params


@respx.mock
def test_galleries_add_photos_stop_at_the_cap_and_skip_dead_listings(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    respx.get(url__startswith=SEARCH).mock(return_value=httpx.Response(200, json={"total": 3, "itemSummaries": [
        _summary(1), _summary(2), _summary(3, title="Miraidon ex 253/198 Hyper Rare")]}))
    collect_scope(_client(tmp_path), CARDS, s)
    gallery = {**_summary(1), "additionalImages": [{"imageUrl": "https://i.ebayimg.com/images/g/1b/s-l500.jpg"}]}
    route = respx.get(url__startswith=ITEM).mock(side_effect=[httpx.Response(200, json=gallery), httpx.Response(404)])
    assert collect_galleries(_client(tmp_path, cap=1), s) == 0          # cap already spent by the search
    assert collect_galleries(_client(tmp_path / "x", cap=10), s) == 2 and route.call_count == 2
    assert collect_galleries(_client(tmp_path / "y", cap=10), s) == 0
    df = read_ebay_raw(s.raw_ebay_dir)
    assert sorted(df[df.item_id == "1"].position) == [0, 1] and "3" in set(df.item_id)
    statuses = [json.loads(l)["status"] for l in (s.raw_ebay_dir / "galleries.jsonl").read_text().splitlines()]
    assert sorted(statuses) == ["missing", "ok"]


def test_read_ebay_raw_reflags_rows_whose_title_names_another_set(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    s.raw_ebay_dir.mkdir(parents=True)
    rows = [
        {"source": "ebay_browse", "item_id": "1", "item_group": "1", "position": 0, "url": "u1",
         "card_id": "sv01-253", "card_local_id": "253", "match_confidence": "high",
         "title": "2023 Pokemon SV1V Japanese Miraidon 253/198 PSA 10"},
        {"source": "ebay_browse", "item_id": "2", "item_group": "2", "position": 0, "url": "u2",
         "card_id": "sv01-253", "card_local_id": "253", "match_confidence": "high",
         "title": "Miraidon ex 253/198 Scarlet & Violet PSA 10"},
    ]
    (s.raw_ebay_dir / "sv01.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    raw = read_ebay_raw(s.raw_ebay_dir).set_index("item_id")
    assert (raw.loc["1", "match_confidence"], raw.loc["2", "match_confidence"]) == ("mismatch", "high")
