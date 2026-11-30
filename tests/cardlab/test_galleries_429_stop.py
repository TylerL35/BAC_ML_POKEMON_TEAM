"""A persistent 429 stops the galleries pass cleanly instead of raising a traceback.

eBay throttles the item endpoint after a long pass (live 2026-11-30: 5,548 gallery rows
written, then 429 for item 156631858056 on all five attempts). Like `DailyCapReached`,
that must end the pass without losing what is already on disk, without recording the
unfetched listing as done (so a later run retries it), and with the command reporting an
incomplete pass and when it can resume. A 429 on the very first listing leaves no gallery
rows behind.
"""

import json

import httpx
import respx
from typer.testing import CliRunner

from cardlab import cli
from cardlab import collect as collect_module
from cardlab.collect import read_ebay_raw
from cardlab.config import Settings

TOKEN = "https://api.ebay.com/identity/v1/oauth2/token"
ITEM = "https://api.ebay.com/buy/browse/v1/item/get_item_by_legacy_id"
DONE = "116890980802"
THROTTLED = "156631858056"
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


def _settings(tmp_path, monkeypatch, groups) -> Settings:
    monkeypatch.setenv("EBAY_CLIENT_ID", "id")
    monkeypatch.setenv("EBAY_CLIENT_SECRET", "secret")
    settings = Settings(_env_file=None, data_root=tmp_path, ebay_daily_call_cap=100)
    settings.raw_ebay_dir.mkdir(parents=True, exist_ok=True)
    rows = "".join(json.dumps(_row(group)) + "\n" for group in groups)
    (settings.raw_ebay_dir / "sv01.jsonl").write_text(rows, encoding="utf-8")
    return settings


def _responder():
    """A 200 for every listing but `THROTTLED`, which answers 429 on every attempt."""

    def respond(request):
        legacy = request.url.params.get("legacy_item_id")
        if legacy == THROTTLED:
            return httpx.Response(429, json={"errors": [{"errorId": 2001}]})
        return httpx.Response(200, json=_payload(DONE))

    return respond


def _invoke(monkeypatch, settings):
    """Run the real `galleries` command, with only the retry backoff slept away."""
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    real_get_item = collect_module.EbayClient.get_item

    def get_item(self, legacy_item_id, **kwargs):
        kwargs["sleep"] = lambda _seconds: None
        return real_get_item(self, legacy_item_id, **kwargs)

    monkeypatch.setattr(collect_module.EbayClient, "get_item", get_item)
    return CliRunner().invoke(cli.app, ["galleries"])


@respx.mock
def test_persistent_429_keeps_earlier_rows_and_reports_an_incomplete_pass(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path, monkeypatch, groups=(DONE, THROTTLED))
    respx.post(TOKEN).mock(
        return_value=httpx.Response(
            200, json={"access_token": "t", "expires_in": 7200}
        )
    )
    route = respx.get(url__startswith=ITEM).mock(side_effect=_responder())

    result = _invoke(monkeypatch, settings)

    assert result.exit_code == 0, result.output
    assert result.exception is None
    assert "rate limit" in result.output.lower()
    assert "00:00 UTC" in result.output
    assert "listings completed before stopping: 1" in result.output
    assert route.call_count == 6  # one listing fetched, the other retried five times
    raw = read_ebay_raw(settings.raw_ebay_dir)
    assert sorted(raw[raw.item_id == DONE].position.tolist()) == [0, 1]
    assert raw[raw.item_id == DONE].url.tolist()[-1] == BACK
    assert sorted(raw[raw.item_id == THROTTLED].position.tolist()) == [0]
    log = [
        json.loads(line)
        for line in (settings.raw_ebay_dir / "galleries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {"item_group": DONE, "status": "ok"} in log
    # The throttled listing is not marked done, so the resume after 00:00 UTC retries it.
    assert all(row["item_group"] != THROTTLED for row in log)


@respx.mock
def test_429_on_the_first_listing_exits_cleanly_with_no_gallery_rows(
    tmp_path, monkeypatch
):
    settings = _settings(tmp_path, monkeypatch, groups=(THROTTLED,))
    respx.post(TOKEN).mock(
        return_value=httpx.Response(
            200, json={"access_token": "t", "expires_in": 7200}
        )
    )
    route = respx.get(url__startswith=ITEM).mock(return_value=httpx.Response(429))

    result = _invoke(monkeypatch, settings)

    assert result.exit_code == 0, result.output
    assert result.exception is None
    assert "rate limit" in result.output.lower()
    assert "00:00 UTC" in result.output
    assert "listings completed before stopping: 0" in result.output
    assert route.call_count == 5
    raw = read_ebay_raw(settings.raw_ebay_dir)
    assert sorted(raw[raw.item_id == THROTTLED].position.tolist()) == [0]
    log_path = settings.raw_ebay_dir / "galleries.jsonl"
    assert not log_path.exists() or "ok" not in log_path.read_text(encoding="utf-8")
