"""Task 8: card lists and pristine URLs from tcgdex."""
import json

import httpx
import pandas as pd
import respx

from cardlab.config import Settings
from cardlab.fetch import fetch_min_free_bytes
from cardlab.sets import SETS
from cardlab.sources import CARD_COLUMNS, read_cards
from cardlab.tcgdex import RARITY_RANK, fetch_set_cards, read_scope_cards, sync_cards

PAL_ID = next(set_id for set_id, info in SETS.items() if info.code == "PAL")
PAL = SETS[PAL_ID]
SET_URL = "https://api.tcgdex.net/v2/en/sets"
CARD_URL = "https://api.tcgdex.net/v2/en/cards"


def mock_set(respx_mock, info, cards):
    respx_mock.get(f"{SET_URL}/{info.tcgdex_id}").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": info.tcgdex_id,
                "cards": [
                    {"id": f"{info.tcgdex_id}-{local_id}", "localId": local_id, "name": f"Card {local_id}", "image": image}
                    for local_id, _rarity, image in cards
                ],
            },
        )
    )
    for local_id, rarity, image in cards:
        respx_mock.get(f"{CARD_URL}/{info.tcgdex_id}-{local_id}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": f"{info.tcgdex_id}-{local_id}",
                    "localId": local_id,
                    "name": f"Card {local_id}",
                    "rarity": rarity,
                    "image": image,
                },
            )
        )


@respx.mock
def test_fetch_set_cards_columns_and_ids():
    mock_set(
        respx,
        PAL,
        [("001", "Common", "https://x/001"), ("254", "Special illustration rare", "https://x/254")],
    )
    df = fetch_set_cards(PAL, httpx.Client())
    assert list(df.columns) == CARD_COLUMNS
    assert df.loc[1, "card_id"] == f"{PAL_ID}-254"
    assert df.loc[1, "image_url_hi"] == "https://x/254/high.webp"
    assert df.loc[1, "rarity_rank"] >= 2 and df.loc[0, "rarity_rank"] == 0


@respx.mock
def test_fetch_set_cards_handles_missing_image():
    mock_set(respx, PAL, [("001", "Common", None)])
    df = fetch_set_cards(PAL, httpx.Client())
    assert df.loc[0, "image_url_hi"] is None


def _write_cards(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_read_scope_cards_filters_sets_and_prefers_b(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path, collect_sets=("sv01",))
    _write_cards(
        settings.silver_dir / "cards.jsonl",
        [
            {"card_id": "sv01-001", "set_id": "sv01", "local_id": "001", "name": "Pineco", "rarity_norm": "common", "rarity_rank": 0, "image_url_hi": None},
            {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "name from B", "rarity_norm": "hyper_rare", "rarity_rank": 7, "image_url_hi": None},
        ],
    )
    _write_cards(
        settings.cards_extra_path,
        [
            {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "name from extra", "rarity_rank": 7},
            {"card_id": f"{PAL_ID}-254", "set_id": PAL_ID, "local_id": "254", "name": "Iono", "rarity_rank": 7},
        ],
    )
    assert set(read_scope_cards(settings)["set_id"]) == {"sv01"}
    wider = settings.model_copy(update={"collect_sets": ("sv01", PAL_ID)})
    out = read_scope_cards(wider)
    assert out.loc[out.card_id == "sv01-253", "name"].item() == "name from B"
    assert set(out["set_id"]) == {"sv01", PAL_ID}


@respx.mock
def test_sync_cards_replaces_only_the_named_sets(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    _write_cards(
        settings.cards_extra_path,
        [
            {"card_id": "sv05-001", "set_id": "sv05", "local_id": "001", "name": "old", "rarity_rank": 2},
            {"card_id": f"{PAL_ID}-999", "set_id": PAL_ID, "local_id": "999", "name": "stale", "rarity_rank": 2},
        ],
    )
    mock_set(respx, PAL, [("001", "Common", "https://x/001")])
    sync_cards(settings, [PAL_ID])
    rows = [json.loads(line) for line in settings.cards_extra_path.read_text().splitlines() if line.strip()]
    assert {row["set_id"] for row in rows} == {"sv05", PAL_ID}
    assert {row["card_id"] for row in rows if row["set_id"] == PAL_ID} == {f"{PAL_ID}-001"}


def test_disk_floor_is_a_setting():
    assert fetch_min_free_bytes(Settings(_env_file=None, free_space_min_gib=2.0)) == 2 * 1024**3


def test_rarity_rank_covers_common_uncommon_and_rare_plus():
    assert RARITY_RANK["Common"] == 0 and RARITY_RANK["Uncommon"] == 1
    assert all(rank >= 2 for name, rank in RARITY_RANK.items() if name not in ("Common", "Uncommon"))
    assert RARITY_RANK["Special illustration rare"] >= 2
