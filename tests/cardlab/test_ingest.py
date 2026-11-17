import pandas as pd
from cardlab.fetch import FETCH_LOG_COLUMNS
from cardlab.ingest import build_corpus, seed_holder
from cardlab.sources import read_b


def _log(rows):
    return pd.DataFrame([dict(zip(FETCH_LOG_COLUMNS, r)) for r in rows], columns=FETCH_LOG_COLUMNS)


def test_corpus_keeps_every_candidate_and_flags_failures(silver_dir):
    cands = read_b(silver_dir)
    u = cands.url.dropna().tolist()
    log = _log([
        (u[0], "ok", 100, "sha-a", "0" * 16, "jpg", "photos/sha-a.jpg", 1200, 1600, "t"),
        (u[1], "ok", 100, "sha-a", "0" * 16, "webp", "photos/sha-a.webp", 1200, 1600, "t"),   # same bytes
        (u[2], "http_404", 0, None, None, None, None, None, None, "t"),
    ])
    c = build_corpus(cands, log)
    assert len(c) == len(cands) == 4
    assert c.photo_id.tolist()[0] == "soldcomps_listing:366749903594:0"
    assert c.ingest_ok.tolist() == [True, True, False, False]
    assert c.ingest_reason.tolist()[2:] == ["http_404", "no_url"]
    assert c.duplicate_of.tolist()[:2] == [None, "soldcomps_listing:366749903594:0"]
    graded = c[c.item_id == "366749903595"].iloc[0]
    assert (graded.holder_seed, graded.is_slab, graded.grade_bucket, graded.label_source_rank) == ("slab", True, "psa_10", 1)
    assert not c.psa_verified.any()


def test_seed_holder():
    assert seed_holder("Miraidon ex in top loader", None) == "toploader"
    assert seed_holder("Miraidon ex sleeved", None) == "sleeve"
    assert seed_holder("Miraidon ex", "PSA") == "slab" and seed_holder("Miraidon ex", None) == "unknown"
