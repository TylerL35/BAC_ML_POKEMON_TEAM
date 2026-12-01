"""The fetch log records the absolute photo path of the machine that downloaded the photo.

A data root copied to another machine (the pod) holds the same files under its own
``photos_dir``, so the join stage must re-point a stale recorded path before
``build_corpus`` reads it -- otherwise every row's photo looks unreadable. These tests pin
that re-pointing: it resolves what it can, changes nothing else, and never drops a row.
"""

import numpy as np
import pandas as pd

from cardlab.config import Settings
from cardlab.fetch import FETCH_LOG_COLUMNS
from cardlab.ingest import build_corpus, relocate_local_paths, run
from cardlab.sources import read_b

# The parts of a path recorded by the downloading machine (this Mac) before the photos dir.
MAC_PHOTOS = ("Users", "someone", "Desktop", "Projects", "data", "cardlab", "photos")


def _log(rows):
    return pd.DataFrame([dict(zip(FETCH_LOG_COLUMNS, r)) for r in rows], columns=FETCH_LOG_COLUMNS)


def _settings(tmp_path):
    return Settings(_env_file=None, data_root=tmp_path)


def _photos_dir(tmp_path):
    photos = tmp_path / "cardlab" / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    return photos


def _recorded(tmp_path, name):
    """A path as it was recorded on the other machine: under `tmp_path`, but not present."""
    return str(tmp_path.joinpath(*MAC_PHOTOS) / name)


def test_a_recorded_path_found_under_the_local_photos_dir_is_relocated(
    tmp_path, silver_dir, capsys
):
    photos = _photos_dir(tmp_path)
    (photos / "sha-mac.jpg").write_bytes(b"jpeg")
    cands = read_b(silver_dir)
    url = cands.url.dropna().iloc[0]
    recorded = _recorded(tmp_path, "sha-mac.jpg")
    log = _log([(url, "ok", 4, "sha-mac", "0" * 16, "jpg", recorded, 1200, 1600, "t")])

    relocated, count = relocate_local_paths(log, photos)

    assert count == 1
    corpus = build_corpus(cands, relocated)
    row = corpus[corpus.url == url].iloc[0]
    assert row.local_path == str(photos / "sha-mac.jpg")
    assert row.local_path != recorded

    # `run` must report the count, so a pod run is auditable.
    (tmp_path / "cardlab").mkdir(parents=True, exist_ok=True)
    log.to_parquet(tmp_path / "cardlab" / "fetch_log.parquet", index=False)
    path = run(_settings(tmp_path))
    out = capsys.readouterr().out
    assert "relocated local paths: 1 (recorded under another data root)" in out
    written = pd.read_parquet(path)
    assert written[written.url == url].iloc[0].local_path == str(photos / "sha-mac.jpg")


def test_a_recorded_path_that_exists_here_is_kept_verbatim(tmp_path):
    photos = _photos_dir(tmp_path)
    photo = photos / "sha-here.jpg"
    photo.write_bytes(b"jpeg")
    log = _log([("u", "ok", 4, "sha-here", "0" * 16, "jpg", str(photo), 1, 1, "t")])

    relocated, count = relocate_local_paths(log, photos)

    assert count == 0
    assert relocated["local_path"].tolist() == [str(photo)]
    assert relocated.equals(log)


def test_a_recorded_path_whose_basename_is_nowhere_is_left_as_recorded(tmp_path, silver_dir):
    photos = _photos_dir(tmp_path)
    cands = read_b(silver_dir)
    url = cands.url.dropna().iloc[0]
    recorded = _recorded(tmp_path, "gone.jpg")
    log = _log([(url, "ok", 4, "sha-gone", "0" * 16, "jpg", recorded, 1200, 1600, "t")])

    relocated, count = relocate_local_paths(log, photos)

    assert count == 0
    corpus = build_corpus(cands, relocated)
    assert len(corpus) == len(cands)  # nothing dropped
    row = corpus[corpus.url == url].iloc[0]
    assert row.local_path == recorded
    assert bool(row.ingest_ok) is True and row.ingest_reason is None


def test_null_recorded_paths_pass_through_untouched(tmp_path):
    photos = _photos_dir(tmp_path)
    (photos / "sha-null.jpg").write_bytes(b"jpeg")
    log = _log([
        ("u1", "ok", 0, None, None, None, None, None, None, "t"),
        ("u2", "http_404", 0, None, None, None, None, None, None, "t"),
        ("u3", "ok", 0, None, None, None, None, None, None, "t"),
    ])
    log["local_path"] = pd.Series([None, pd.NA, np.nan], dtype=object)

    relocated, count = relocate_local_paths(log, photos)

    assert count == 0
    assert relocated["local_path"].isna().tolist() == [True, True, True]
    assert relocated.equals(log)


def test_the_callers_frame_is_not_mutated_and_a_second_pass_relocates_nothing(tmp_path):
    photos = _photos_dir(tmp_path)
    (photos / "sha-a.jpg").write_bytes(b"jpeg")
    log = _log([
        ("u1", "ok", 4, "sha-a", "0" * 16, "jpg", _recorded(tmp_path, "sha-a.jpg"), 1, 1, "t"),
        ("u2", "ok", 4, "sha-b", "1" * 16, "jpg", _recorded(tmp_path, "missing.jpg"), 1, 1, "t"),
        ("u3", "http_404", 0, None, None, None, None, None, None, "t"),
    ])
    before_fix = log.copy()

    relocated, count = relocate_local_paths(log, photos)

    assert count == 1
    assert log.equals(before_fix)  # the caller's frame is untouched
    assert not relocated.equals(before_fix)  # ...and something did change
    again, second = relocate_local_paths(relocated, photos)
    assert second == 0
    assert again.equals(relocated)


def test_a_frame_without_a_local_path_column_or_with_no_rows_is_returned_unchanged(tmp_path):
    photos = _photos_dir(tmp_path)
    no_column = pd.DataFrame({"url": ["u"], "status": ["ok"]})
    empty = _log([])

    assert relocate_local_paths(no_column, photos)[1] == 0
    assert relocate_local_paths(no_column, photos)[0].equals(no_column)
    assert relocate_local_paths(empty, photos)[1] == 0
    assert relocate_local_paths(empty, photos)[0].equals(empty)


def test_run_writes_the_resolved_path_into_corpus_parquet(tmp_path, silver_dir):
    photos = _photos_dir(tmp_path)
    (photos / "sha-mac.jpg").write_bytes(b"jpeg")
    cands = read_b(silver_dir)
    url = cands.url.dropna().iloc[0]
    recorded = _recorded(tmp_path, "sha-mac.jpg")
    _log([(url, "ok", 4, "sha-mac", "0" * 16, "jpg", recorded, 1200, 1600, "t")]).to_parquet(
        tmp_path / "cardlab" / "fetch_log.parquet", index=False
    )

    path = run(_settings(tmp_path))

    assert path == (tmp_path / "cardlab" / "corpus.parquet")
    corpus = pd.read_parquet(path)
    row = corpus[corpus.url == url].iloc[0]
    assert row.local_path == str(photos / "sha-mac.jpg")
    assert recorded not in corpus["local_path"].tolist()
