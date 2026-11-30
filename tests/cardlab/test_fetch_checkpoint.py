"""The fetch log is checkpointed every 500 URLs, so a killed run keeps its downloads.

A fetch killed mid-run (tool timeout, closed pane) leaves photos on disk. If the log is
only written at the very end, the next run cannot see them and re-downloads everything.
"""

import cv2
import httpx
import pandas as pd
import pytest
import respx

from cardlab.config import Settings
from cardlab.fetch import FETCH_LOG_COLUMNS, fetch_urls
from tests.cardlab.synth import render_card

JPEG = cv2.imencode(".jpg", render_card(height_px=400))[1].tobytes()
URLS = [f"https://i.ebayimg.com/images/g/{i:04d}/s-l1600.jpg" for i in range(1200)]
CHUNK = 500


class _Killed(BaseException):
    """The process dying mid-fetch: not an `Exception`, so `_get` does not swallow it."""


def _server(state: dict):
    """A catch-all transport that records requests and can die after `kill_after`."""

    def handler(request: httpx.Request) -> httpx.Response:
        state["requested"].append(str(request.url))
        if state["kill_after"] is not None and len(state["requested"]) > state["kill_after"]:
            raise _Killed()
        return httpx.Response(200, content=JPEG)

    return handler


@respx.mock
def test_a_killed_run_keeps_the_chunks_it_already_logged(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    state = {"requested": [], "kill_after": 2 * CHUNK}
    respx.route(method="GET").mock(side_effect=_server(state))

    with pytest.raises(_Killed):
        fetch_urls(URLS, settings)

    # The first two chunks were on disk before the third one started.
    on_disk = pd.read_parquet(settings.fetch_log_path)
    assert list(on_disk.columns) == FETCH_LOG_COLUMNS
    assert len(on_disk) == 2 * CHUNK
    assert set(on_disk["status"]) == {"ok"}
    assert on_disk["url"].tolist() == URLS[: 2 * CHUNK]

    # A re-run requests the remaining URLs only.
    state["requested"] = []
    state["kill_after"] = None
    log = fetch_urls(URLS, settings)

    assert len(state["requested"]) == len(URLS) - 2 * CHUNK
    assert set(state["requested"]) == set(URLS[2 * CHUNK :])
    assert log["url"].tolist() == URLS
    assert set(log["status"]) == {"ok"}


@respx.mock
def test_chunks_do_not_change_a_complete_run(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    state = {"requested": [], "kill_after": None}
    respx.route(method="GET").mock(side_effect=_server(state))

    log = fetch_urls(URLS, settings)

    assert set(state["requested"]) == set(URLS) and len(state["requested"]) == len(URLS)
    assert list(log.columns) == FETCH_LOG_COLUMNS
    assert log["url"].tolist() == URLS
    assert set(log["status"]) == {"ok"}
