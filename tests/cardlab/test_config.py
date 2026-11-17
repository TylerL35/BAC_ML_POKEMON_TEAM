from pathlib import Path
import pytest
from cardlab.config import REPO_ROOT, Settings


def test_defaults_point_at_b_data_and_own_root():
    s = Settings(_env_file=None)
    assert s.data_root == REPO_ROOT.parent / "data"
    assert s.silver_dir == s.data_root / "silver"
    assert s.cardlab_dir == s.data_root / "cardlab"
    assert s.photos_dir == s.cardlab_dir / "photos"
    assert s.corpus_path == s.cardlab_dir / "corpus.parquet"
    assert (s.card_aspect, s.canon_w, s.canon_h) == (0.715882, 1024, 1430)
    assert (s.min_region_px, s.glare_max, s.ebay_daily_call_cap) == (48, 0.35, 4800)


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("CARDLAB_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("EBAY_CLIENT_ID", "id-x")
    s = Settings(_env_file=None)
    assert s.data_root == tmp_path and s.ebay_client_id == "id-x"


def test_guard_write_refuses_paths_outside_cardlab(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    assert s.guard_write(s.cardlab_dir / "x.parquet") == s.cardlab_dir / "x.parquet"
    with pytest.raises(ValueError):
        s.guard_write(s.silver_dir / "listings.jsonl")
