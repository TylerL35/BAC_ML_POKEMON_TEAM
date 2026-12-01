"""The disk guard is a real stop, pinned against a free-space reading we control.

The rest of the fetch suite runs with the floor set to 0 (see ``conftest``) so the host
machine's free space cannot decide a test's result.  That isolation is only honest if the
guard's real behaviour is tested here, with ``fetch._free_bytes`` mocked instead.
"""

import cv2
import httpx
import pytest
import respx

from cardlab import fetch
from cardlab.config import Settings
from cardlab.fetch import _DiskGuard, fetch_min_free_bytes, fetch_urls
from tests.cardlab.synth import render_card

GIB = 1024**3
FLOOR = 5 * GIB
JPEG = cv2.imencode(".jpg", render_card(height_px=200))[1].tobytes()
URL = "https://i.ebayimg.com/images/g/{}/s-l1600.jpg"


class _Reading:
    """A free-space reading a test can move up and down."""

    def __init__(self, free: int):
        self.free = free

    def __call__(self, path):
        return self.free


def _pin_free_bytes(monkeypatch, free: int) -> _Reading:
    reading = _Reading(free)
    monkeypatch.setattr(fetch, "_free_bytes", reading)
    return reading


def test_the_guard_latches_once_free_space_drops_below_the_floor(tmp_path, monkeypatch):
    reading = _pin_free_bytes(monkeypatch, FLOOR - 1)
    guard = _DiskGuard(tmp_path, FLOOR)
    assert guard.block() is True
    reading.free = 500 * GIB
    assert guard.block() is True, "the stop latches: recovered space must not resume a killed run"


@pytest.mark.parametrize("free", [FLOOR, FLOOR + 1, 500 * GIB])
def test_the_guard_allows_a_run_at_or_above_the_floor(tmp_path, monkeypatch, free):
    _pin_free_bytes(monkeypatch, free)
    guard = _DiskGuard(tmp_path, FLOOR)
    assert guard.block() is False
    assert guard.block() is False, "a guard that never tripped keeps allowing requests"


@respx.mock
def test_a_tripped_guard_logs_errors_and_writes_no_photos(tmp_path, monkeypatch):
    _pin_free_bytes(monkeypatch, 0)
    route = respx.get(url__startswith="https://i.ebayimg.com/").mock(
        return_value=httpx.Response(200, content=JPEG)
    )
    settings = Settings(_env_file=None, data_root=tmp_path, free_space_min_gib=5.0)
    urls = [URL.format(k) for k in ("one", "two", "three")]
    log = fetch_urls(urls, settings)
    assert list(log["url"]) == urls
    assert list(log["status"]) == ["error"] * 3, "a skipped URL is still logged, as an error"
    assert route.call_count == 0, "the guard must stop before any request goes out"
    assert list(settings.photos_dir.glob("*")) == [], "a stopped fetch leaves no photos behind"


@respx.mock
def test_a_hostile_environment_floor_does_not_neuter_the_guard(tmp_path, monkeypatch):
    """conftest sets CARDLAB_FREE_SPACE_MIN_GIB=0; an explicit setting must still bind."""
    hostile = Settings(_env_file=None, data_root=tmp_path)
    assert float(hostile.free_space_min_gib) == 0.0, "the session floor the isolation fixture installs"

    settings = Settings(_env_file=None, data_root=tmp_path, free_space_min_gib=5.0)
    assert fetch_min_free_bytes(settings) == FLOOR
    _pin_free_bytes(monkeypatch, FLOOR - 1)
    assert _DiskGuard(settings.photos_dir, fetch_min_free_bytes(settings)).block() is True

    route = respx.get(url__startswith="https://i.ebayimg.com/").mock(
        return_value=httpx.Response(200, content=JPEG)
    )
    log = fetch_urls([URL.format("one")], settings)
    assert list(log["status"]) == ["error"] and route.call_count == 0
    assert list(settings.photos_dir.glob("*")) == []
