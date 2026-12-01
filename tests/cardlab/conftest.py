import json
import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _host_disk_floor_is_not_a_test_input():
    """Take the host machine's free space out of every fetch test's verdict.

    ``fetch._DiskGuard`` refuses to download once free space on the data volume drops
    below ``settings.free_space_min_gib`` (5 GiB by default).  That floor describes the
    machine, not ``tmp_path``, so while it is in force a test passes or fails depending
    on how full this laptop's disk happens to be.  The tests below measure the fetch
    code, not the host, so the floor is set to 0 for the whole session -- before any
    ``Settings`` is constructed, and restored afterwards.

    The guard itself stays covered: ``test_fetch_disk_guard.py`` pins its real behaviour
    against a mocked free-space reading, including with a nonzero floor.
    """
    key = "CARDLAB_FREE_SPACE_MIN_GIB"
    previous = os.environ.get(key)
    os.environ[key] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous

LISTINGS = [
    {"item_id": "366749903594", "card_id": "sv01-253", "image_url": "https://i.ebayimg.com/images/g/aaa/s-l1600.jpg",
     "title": "Miraidon ex 253/198 SV01: Scarlet & Violet Base Set Holo", "price": 7.75, "listing_type": "buyItNow",
     "match_confidence": "high", "grader": None, "grade": None, "cert_number": None, "seller": None, "status": "active"},
    {"item_id": "366749903595", "card_id": "sv01-253", "image_url": "https://i.ebayimg.com/images/g/bbb/s-l1600.webp",
     "title": "Miraidon ex 253/198 PSA 10 Scarlet & Violet Base Pokemon 2023", "price": 80.0, "listing_type": "auction",
     "match_confidence": "high", "grader": "PSA", "grade": 10.0, "cert_number": None, "seller": None, "status": "active"},
]
SALES = [
    {"sale_id": "168778537656", "card_id": "sv01-254", "image_url": "https://i.ebayimg.com/images/g/ccc/s-l1600.webp",
     "title": "Koraidon ex 254/198 Hyper Rare", "sold_price": 34.99, "ended_at": "2026-10-23", "buying_format": "buyItNow",
     "best_offer_accepted": True, "seller": "ronkrips", "match_confidence": "no_number", "grader": None, "grade": None},
    {"sale_id": "168778537657", "card_id": "sv01-254", "image_url": None,
     "title": "Koraidon ex CGC 9.5", "sold_price": 50.0, "ended_at": "2026-10-20", "buying_format": "auction",
     "best_offer_accepted": False, "seller": "x", "match_confidence": "high", "grader": "CGC", "grade": 9.5},
]
CARDS = [
    {"card_id": "sv01-001", "set_id": "sv01", "local_id": "001", "name": "Pineco", "rarity_norm": "common", "rarity_rank": 0,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/001/high.webp"},
    {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "Miraidon ex", "rarity_norm": "hyper_rare", "rarity_rank": 7,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/253/high.webp"},
    {"card_id": "sv01-254", "set_id": "sv01", "local_id": "254", "name": "Koraidon ex", "rarity_norm": "hyper_rare", "rarity_rank": 7,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/254/high.webp"},
]


@pytest.fixture
def silver_dir(tmp_path):
    d = tmp_path / "silver"; d.mkdir()
    for name, rows in {"listings": LISTINGS, "sales": SALES, "cards": CARDS}.items():
        (d / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return d
