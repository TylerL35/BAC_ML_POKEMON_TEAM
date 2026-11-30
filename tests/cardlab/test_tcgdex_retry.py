"""Task 0b: tcgdex throttles bursts, so ``_get_json`` must retry transient failures.

Live failure it pins: ``cardlab cards-sync --set sv01`` died on a 503 part-way through
the set because ``_get_json`` raised on the first throttled response.
"""
import httpx
import pytest
import respx

from cardlab import tcgdex
from cardlab.tcgdex import _get_json

CARD_PATH = "cards/sv01-097"
CARD_URL = f"https://api.tcgdex.net/v2/en/{CARD_PATH}"
BODY = {"id": "sv01-097", "localId": "97", "name": "Sprigatito", "rarity": "Common"}


def _no_sleep(_seconds):
    return None


@respx.mock
def test_retries_transient_503():
    route = respx.get(CARD_URL).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(200, json=BODY),
        ]
    )
    assert _get_json(httpx.Client(), CARD_PATH, sleep=_no_sleep) == BODY
    assert route.call_count == 3


@respx.mock
def test_gives_up_after_max_attempts():
    route = respx.get(CARD_URL).mock(return_value=httpx.Response(503))
    with pytest.raises(httpx.HTTPStatusError):
        _get_json(httpx.Client(), CARD_PATH, sleep=_no_sleep)
    assert route.call_count == 5
    assert tcgdex.MAX_ATTEMPTS == 5


@respx.mock
def test_does_not_retry_client_errors():
    route = respx.get(CARD_URL).mock(return_value=httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        _get_json(httpx.Client(), CARD_PATH, sleep=_no_sleep)
    assert route.call_count == 1


@respx.mock
def test_no_real_sleep_in_tests():
    delays: list[float] = []
    respx.get(CARD_URL).mock(return_value=httpx.Response(503))
    with pytest.raises(httpx.HTTPStatusError):
        _get_json(httpx.Client(), CARD_PATH, sleep=delays.append)
    assert delays == [1.0, 2.0, 4.0, 8.0]
    assert tcgdex.BACKOFF_START == 1.0


@respx.mock
def test_retries_throttling_429():
    route = respx.get(CARD_URL).mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json=BODY)]
    )
    assert _get_json(httpx.Client(), CARD_PATH, sleep=_no_sleep) == BODY
    assert route.call_count == 2


@respx.mock
def test_retries_transport_errors():
    route = respx.get(CARD_URL).mock(
        side_effect=[httpx.ConnectError("connection reset"), httpx.Response(200, json=BODY)]
    )
    assert _get_json(httpx.Client(), CARD_PATH, sleep=_no_sleep) == BODY
    assert route.call_count == 2
