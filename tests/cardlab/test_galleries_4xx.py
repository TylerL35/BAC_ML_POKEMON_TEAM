"""One dead listing must not end the galleries pass.

A non-429 4xx on a single `get_item` is logged with its item id, counted and skipped; a
429 or 5xx goes through the retry/backoff path instead, and a persistent 5xx or an auth
failure still fails loudly.
"""

import json

import httpx
import pytest
import respx

from cardlab.collect import CallLedger, EbayClient, collect_galleries, read_ebay_raw
from cardlab.config import Settings

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
ITEM = "https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id"
DEAD = "116890980802"
LIVE = "116890980803"
BACK = "https://i.ebayimg.com/images/g/back/s-l1600.jpg"


def _row(group: str) -> dict:
    return {
        "source": "ebay_browse",
        "item_id": group,
        "item_group": group,
        "position": 0,
        "url": f"https://i.ebayimg.com/images/g/{group}/s-l1600.jpg",
        "card_id": "sv01-253",
        "card_set_id": "sv01",
        "card_local_id": "253",
        "match_confidence": "high",
        "title": "Miraidon ex 253/198 PSA 10",
        "grader": "PSA",
        "grade_raw": 10.0,
    }


def _payload(group: str) -> dict:
    return {
        "itemId": f"v1|{group}|0",
        "legacyItemId": group,
        "title": "Miraidon ex 253/198 PSA 10",
        "image": {"imageUrl": f"https://i.ebayimg.com/images/g/{group}/s-l1600.jpg"},
        "additionalImages": [{"imageUrl": BACK}],
    }


def _settings(tmp_path, groups=(DEAD, LIVE)) -> Settings:
    settings = Settings(_env_file=None, data_root=tmp_path)
    settings.raw_ebay_dir.mkdir(parents=True, exist_ok=True)
    rows = "".join(json.dumps(_row(group)) + "\n" for group in groups)
    (settings.raw_ebay_dir / "sv01.jsonl").write_text(rows, encoding="utf-8")
    return settings


def _client(tmp_path) -> EbayClient:
    return EbayClient("id", "secret", CallLedger(tmp_path / "ledger.json", 100))


def _token(status: int = 200) -> None:
    respx.post(TOKEN).mock(
        return_value=httpx.Response(
            status, json={"access_token": "t", "expires_in": 7200}
        )
    )


@respx.mock
def test_skips_one_4xx_listing_and_writes_the_next_gallery(tmp_path):
    settings = _settings(tmp_path)
    _token()
    route = respx.get(url__startswith=ITEM).mock(
        side_effect=[
            httpx.Response(400, json={"errors": [{"errorId": 11001}]}),
            httpx.Response(200, json=_payload(LIVE)),
        ]
    )
    summary: dict = {}

    calls = collect_galleries(_client(tmp_path), settings, summary=summary)

    assert calls == 2 and route.call_count == 2
    assert summary["skipped"] == 1
    raw = read_ebay_raw(settings.raw_ebay_dir)
    live = raw[raw.item_id == LIVE]
    assert sorted(live.position.tolist()) == [0, 1]
    assert live[live.position == 1].url.tolist() == [BACK]
    log = [
        json.loads(line)
        for line in (settings.raw_ebay_dir / "galleries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {"item_group": DEAD, "status": "skipped", "http_status": 400} in log
    assert {"item_group": LIVE, "status": "ok"} in log


@respx.mock
def test_retries_429_and_then_succeeds(tmp_path):
    settings = _settings(tmp_path, groups=(DEAD,))
    _token()
    route = respx.get(url__startswith=ITEM).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json=_payload(DEAD)),
        ]
    )
    sleeps: list[float] = []
    summary: dict = {}

    calls = collect_galleries(
        _client(tmp_path), settings, summary=summary, sleep=sleeps.append
    )

    assert calls == 1 and route.call_count == 2
    assert sleeps == [1.0]
    assert summary["skipped"] == 0
    assert DEAD in set(read_ebay_raw(settings.raw_ebay_dir).item_id)
    log = (settings.raw_ebay_dir / "galleries.jsonl").read_text(encoding="utf-8")
    assert '"status": "ok"' in log and "skipped" not in log


@respx.mock
def test_max_calls_bounds_listings_and_attempts_report_the_retries(tmp_path):
    """`--max-calls` bounds listings; `attempts` reports the calls the ledger really paid."""
    settings = _settings(tmp_path)
    _token()
    route = respx.get(url__startswith=ITEM).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json=_payload(DEAD)),
        ]
    )
    client = _client(tmp_path)
    sleeps: list[float] = []
    summary: dict = {}
    spent_before = client.ledger.used_today()

    calls = collect_galleries(
        client, settings, max_calls=1, summary=summary, sleep=sleeps.append
    )

    assert calls == 1 and route.call_count == 2
    assert sleeps == [1.0]
    assert summary["calls"] == 1
    assert summary["attempts"] == 2
    assert client.ledger.used_today() - spent_before == summary["attempts"]


@respx.mock
def test_retries_a_transport_error_and_then_succeeds(tmp_path):
    settings = _settings(tmp_path, groups=(DEAD,))
    _token()
    route = respx.get(url__startswith=ITEM).mock(
        side_effect=[
            httpx.ConnectError("boom"),
            httpx.Response(200, json=_payload(DEAD)),
        ]
    )
    sleeps: list[float] = []

    calls = collect_galleries(
        _client(tmp_path), settings, sleep=sleeps.append
    )

    assert calls == 1 and route.call_count == 2
    assert sleeps == [1.0]
    assert DEAD in set(read_ebay_raw(settings.raw_ebay_dir).item_id)


@respx.mock
def test_persistent_5xx_is_retried_up_to_the_cap_then_raises(tmp_path):
    settings = _settings(tmp_path, groups=(DEAD,))
    _token()
    route = respx.get(url__startswith=ITEM).mock(
        return_value=httpx.Response(503)
    )
    sleeps: list[float] = []
    summary: dict = {}

    with pytest.raises(httpx.HTTPStatusError) as raised:
        collect_galleries(
            _client(tmp_path), settings, summary=summary, sleep=sleeps.append
        )

    assert raised.value.response.status_code == 503
    assert route.call_count == 5
    assert sleeps == [1.0, 2.0, 4.0, 8.0]
    assert summary.get("skipped", 0) == 0
    log_path = settings.raw_ebay_dir / "galleries.jsonl"
    assert not log_path.exists() or "skipped" not in log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("status", [401, 403])
@respx.mock
def test_token_auth_failure_is_not_retried(tmp_path, status):
    settings = _settings(tmp_path, groups=(DEAD,))
    route = respx.post(TOKEN).mock(
        return_value=httpx.Response(status, json={"error": "invalid_client"})
    )
    sleeps: list[float] = []

    with pytest.raises(httpx.HTTPStatusError) as raised:
        collect_galleries(_client(tmp_path), settings, sleep=sleeps.append)

    assert raised.value.response.status_code == status
    assert route.call_count == 1
    assert sleeps == []
