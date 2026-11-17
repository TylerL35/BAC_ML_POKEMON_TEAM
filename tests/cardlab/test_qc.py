import pandas as pd
from cardlab.qc import funnel, reasons


def test_funnel_counts_each_stage_by_holder():
    corpus = pd.DataFrame({"photo_id": list("abcd"), "ingest_ok": [True, True, True, False]})
    measured = pd.DataFrame({
        "photo_id": list("abcd"), "ingest_ok": [True, True, True, False], "ingest_reason": [None, None, None, "http_404"],
        "holder": ["none", "sleeve", "none", None], "register_quality": [0.9, 0.7, 0.0, None],
        "register_reason": [None, None, "multi_card", None], "gradable": [True, False, False, False],
        "gradable_reason": [None, "blur", "register", None]})
    f = funnel(corpus, measured).groupby("stage")["count"].sum().to_dict()
    assert f == {"discovered": 4, "downloaded": 3, "registered": 2, "gradable": 1}
    r = reasons(measured)
    assert set(zip(r.stage, r.reason, r["count"])) >= {("ingest", "http_404", 1), ("register", "multi_card", 1), ("gradable", "blur", 1)}
