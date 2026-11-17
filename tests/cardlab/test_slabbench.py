import pandas as pd
from cardlab.slabbench import sample_failed_slabs


def test_sample_keeps_only_failed_psa_slabs_from_sv01_titles():
    base = dict(ingest_ok=True, duplicate_of=None, grader="PSA", grade_source="title",
                holder="slab", register_reason="aspect", match_confidence="high")
    rows = [dict(base, photo_id=f"ok{i}") for i in range(5)] + [
        dict(base, photo_id="registered", register_reason=None),
        dict(base, photo_id="bare", holder="none"),
        dict(base, photo_id="cgc", grader="CGC"),
        dict(base, photo_id="japanese", match_confidence="mismatch"),
        dict(base, photo_id="dupe", duplicate_of="x"),
    ]
    out = sample_failed_slabs(pd.DataFrame(rows), n=3, seed=0)
    assert len(out) == 3 and set(out.photo_id) <= {f"ok{i}" for i in range(5)}
    assert len(sample_failed_slabs(pd.DataFrame(rows), n=50)) == 5
