"""``cardlab fetch`` asks for pristine art for every collected set.

The pristine fetch used to read B's ``silver/cards.jsonl`` alone, which holds sv01.
So a multi-set ``collect_sets`` downloaded pristine references for sv01 only and the
new sets starved the corner network's art pool. These tests drive the real Typer
command against a tiny tmp data root with every network touch mocked.
"""
import json

import pandas as pd
from typer.testing import CliRunner

from cardlab import cli
from cardlab.config import Settings

SV01_CARDS = [
    {"card_id": "sv01-001", "set_id": "sv01", "local_id": "001", "name": "Pineco",
     "rarity_norm": "common", "rarity_rank": 0,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/001/high.webp"},
    {"card_id": "sv01-253", "set_id": "sv01", "local_id": "253", "name": "Miraidon ex",
     "rarity_norm": "hyper_rare", "rarity_rank": 7,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv01/253/high.webp"},
]
SV02_CARDS = [
    {"card_id": "sv02-001", "set_id": "sv02", "local_id": "001", "name": "Pineco",
     "rarity_norm": "common", "rarity_rank": 0,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv02/001/high.webp"},
    {"card_id": "sv02-254", "set_id": "sv02", "local_id": "254", "name": "Iono",
     "rarity_norm": "special_illustration_rare", "rarity_rank": 7,
     "image_url_hi": "https://assets.tcgdex.net/en/sv/sv02/254/high.webp"},
]


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def _root(tmp_path, **overrides):
    settings = Settings(_env_file=None, data_root=tmp_path, **overrides)
    _write_jsonl(settings.silver_dir / "cards.jsonl", SV01_CARDS)
    _write_jsonl(settings.cards_extra_path, SV02_CARDS)
    return settings


def _invoke(monkeypatch, settings):
    """Run ``fetch`` with the network fully mocked; return the frame pristine fetch saw."""
    seen = {}

    def fake_pristine(cards, _settings):
        seen["cards"] = cards.copy()
        return pd.DataFrame({"status": ["ok"] * len(cards)})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "candidate_urls", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(cli, "fetch_urls", lambda *_args, **_kwargs: pd.DataFrame({"status": ["ok"]}))
    monkeypatch.setattr(cli, "fetch_pristine", fake_pristine)

    result = CliRunner().invoke(cli.app, ["fetch"])
    assert result.exit_code == 0, result.output
    return seen["cards"]


def test_fetch_requests_pristine_for_every_collected_set(tmp_path, monkeypatch):
    settings = _root(tmp_path, collect_sets=("sv01", "sv02"))

    cards = _invoke(monkeypatch, settings)

    assert set(cards["set_id"]) == {"sv01", "sv02"}
    assert "sv02-254" in set(cards["card_id"])


def test_fetch_default_scope_stays_sv01(tmp_path, monkeypatch):
    settings = _root(tmp_path)

    cards = _invoke(monkeypatch, settings)

    assert set(cards["set_id"]) == {"sv01"}
    assert set(cards["card_id"]) == {"sv01-253"}


def test_fetch_with_empty_scope_exits_zero(tmp_path, monkeypatch):
    """An all-out-of-scope root stays the no-op it was: exit 0, zero-row pristine status."""
    settings = Settings(_env_file=None, data_root=tmp_path)
    _write_jsonl(settings.silver_dir / "cards.jsonl", [SV01_CARDS[0]])
    pristine_calls = []

    def fake_pristine(cards, _settings):
        pristine_calls.append(cards.copy())
        return pd.DataFrame({"status": []})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "candidate_urls", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(cli, "fetch_urls", lambda *_args, **_kwargs: pd.DataFrame({"status": ["ok"]}))
    monkeypatch.setattr(cli, "fetch_pristine", fake_pristine)

    result = CliRunner().invoke(cli.app, ["fetch"])

    assert result.exit_code == 0, result.output
    assert sum(len(frame) for frame in pristine_calls) == 0, pristine_calls
    assert "pristine: 0 rows" in result.output
