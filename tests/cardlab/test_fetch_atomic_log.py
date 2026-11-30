"""Writing the fetch log is atomic: a kill mid-write never truncates the previous log.

The checkpoint exists to survive a kill. A kill during the parquet write must therefore
leave the last good `fetch_log.parquet` readable, not a half-written file that loses the
whole log.

Chosen failure behaviour: the temporary file is removed on failure, so no `*.tmp` is left
behind and the real path still holds the previous log.
"""

from pathlib import Path

import pandas as pd
import pytest

from cardlab.config import Settings
from cardlab.fetch import _write_log

COLUMNS = ["url", "status", "local_path"]


def _frame(urls: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": urls,
            "status": ["ok"] * len(urls),
            "local_path": [f"/photos/{i}.jpg" for i in range(len(urls))],
        }
    )[COLUMNS]


def _tmp_path(settings: Settings) -> Path:
    path = settings.fetch_log_path
    return path.with_name(path.name + ".tmp")


def test_a_failed_write_keeps_the_previous_log_intact(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, data_root=tmp_path)
    previous = _frame(["https://example.test/a.jpg", "https://example.test/b.jpg"])
    _write_log(previous, settings)

    def exploding_to_parquet(self, path, *args, **kwargs):
        # Simulate a kill/disk error after the temp file has already been created.
        Path(path).write_bytes(b"truncated parquet")
        raise OSError("disk full mid-write")

    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, "to_parquet", exploding_to_parquet)
        with pytest.raises(OSError):
            _write_log(_frame(["https://example.test/c.jpg"]), settings)

    on_disk = pd.read_parquet(settings.fetch_log_path)
    assert list(on_disk.columns) == COLUMNS
    assert on_disk.equals(previous)
    assert not _tmp_path(settings).exists()


def test_a_successful_write_replaces_the_log_and_leaves_no_tmp(tmp_path):
    settings = Settings(_env_file=None, data_root=tmp_path)
    _write_log(_frame(["https://example.test/a.jpg"]), settings)

    replacement = _frame(["https://example.test/b.jpg", "https://example.test/c.jpg"])
    _write_log(replacement, settings)

    on_disk = pd.read_parquet(settings.fetch_log_path)
    assert on_disk.equals(replacement)
    assert not _tmp_path(settings).exists()
