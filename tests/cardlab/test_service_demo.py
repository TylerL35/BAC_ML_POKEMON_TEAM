"""The one-page demo frontend served at ``/`` (cardlab local grading service).

The page itself is browser JavaScript and is checked by hand; this pins that the
service serves it, that it talks to the v1 API, and that it loads nothing from the
internet (a demo must not depend on venue Wi-Fi).
"""
from __future__ import annotations

import re

from fastapi.testclient import TestClient

from cardlab.service.app import DEMO_PAGE, create_app
from cardlab.service.jobs import JobStore
from cardlab.service.runtime import export_runtime, load_runtime
from tests.cardlab.service_fakes import write_fake_data_root


def _app(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    runtime_dir = export_runtime(settings, tmp_path / "runtime", include_sam=False)
    ctx = load_runtime(runtime_dir)
    return create_app(ctx, JobStore(tmp_path / "jobs"), start_worker=False)


def test_root_serves_demo_page(tmp_path):
    response = TestClient(_app(tmp_path)).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "/v1/jobs" in response.text
    assert "/v1/cards" in response.text


def test_demo_page_loads_nothing_remote():
    html = DEMO_PAGE.read_text(encoding="utf-8")
    # The eBay placeholder text is the only URL allowed in the page.
    urls = re.findall(r"https?://[^\s\"'<>)]+", html)
    assert all(u.startswith("https://www.ebay.com/itm/") for u in urls), urls
