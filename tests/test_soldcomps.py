import httpx
import pytest

from cardprep.soldcomps import QuotaExceeded, SoldCompsClient


def _item(i):
    return {"itemId": str(i), "title": f"Card {i}", "soldPrice": 10.0 + i,
            "fullResThumbnailUrl": f"https://i.ebayimg.com/{i}/s-l1600.jpg"}


def _client(handler, **kw):
    return SoldCompsClient("sc_test", transport=httpx.MockTransport(handler), sleep=lambda s: None,
                           requests_per_minute=10_000, **kw)


def test_paginates_until_no_next_page():
    pages = []

    def handler(req):
        assert req.headers["Authorization"] == "Bearer sc_test"
        page = int(req.url.params["page"])
        pages.append(page)
        return httpx.Response(200, json={"items": [_item(page)], "hasNextPage": page < 3})

    items = list(_client(handler).search("charizard", max_pages=10))
    assert pages == [1, 2, 3]
    assert [i.itemId for i in items] == ["1", "2", "3"]
    assert items[0].image_url.endswith("s-l1600.jpg")


def test_stops_on_past_last_page():
    def handler(req):
        return httpx.Response(200, json={"items": [], "hasNextPage": True, "code": "past_last_page"})

    assert list(_client(handler).search("x", max_pages=5)) == []


def test_retries_rate_limit_and_503():
    calls, sleeps = [], []
    responses = [
        httpx.Response(429, json={"code": "rate_limited"}, headers={"Retry-After": "7"}),
        httpx.Response(503, json={"code": "upstream_blocked"}),
        httpx.Response(200, json={"items": [_item(1)], "hasNextPage": False}),
    ]

    def handler(req):
        calls.append(1)
        return responses[len(calls) - 1]

    client = SoldCompsClient("sc_test", transport=httpx.MockTransport(handler), sleep=sleeps.append,
                             requests_per_minute=10_000)
    assert len(list(client.search("x"))) == 1
    assert len(calls) == 3
    assert 7.0 in sleeps


def test_quota_exceeded_raises():
    def handler(req):
        return httpx.Response(429, json={"code": "quota_exceeded"}, headers={"Retry-After": "86400"})

    with pytest.raises(QuotaExceeded):
        list(_client(handler).search("x"))


def test_cache_avoids_second_request(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json={"items": [_item(1)], "hasNextPage": False})

    list(_client(handler, cache_dir=tmp_path).search("x"))
    list(_client(handler, cache_dir=tmp_path).search("x"))
    assert len(calls) == 1
