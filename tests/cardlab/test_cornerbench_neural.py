"""Task 1: benchmark sampling, the click-label page and corner error in mm."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from cardlab.cornerbench import (
    BENCH_STRATA,
    bench_report,
    corner_error_mm,
    import_labels,
    sample_benchmark,
    write_label_page,
)

HOLDERS = ("none", "sleeve", "toploader", "slab")


def _quad() -> list[float]:
    return [10.0, 10.0, 110.0, 12.0, 108.0, 150.0, 8.0, 148.0]


@pytest.fixture
def measured_fixture(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(200):
        holder = HOLDERS[i % 4]
        path = tmp_path / f"p{i}.png"
        cv2.imwrite(str(path), np.zeros((200, 200, 3), np.uint8))
        failed = i % 5 in (0, 1)
        reason = "aspect" if failed else None
        if i < 8:
            reason = "multi_card"
        rows.append(
            {
                "photo_id": f"p{i}",
                "local_path": str(path),
                "sha256": f"sha{i:03d}",
                "holder": holder,
                "register_reason": reason,
                "register_method": "rules",
                "quad": _quad() if reason is None else None,
                "register_quality": 0.9 if reason is None else 0.0,
                "identity_score": float(rng.uniform(0.5, 1.0)),
            }
        )
    return pd.DataFrame(rows)


def test_sample_benchmark_strata_and_failures(measured_fixture):
    s = sample_benchmark(measured_fixture, {"slab": 10, "none": 10}, failed_share=0.3, seed=0)
    assert (s["holder"] == "slab").sum() == 10 and (s["holder"] == "none").sum() == 10
    assert s.groupby("holder")["register_reason"].apply(lambda r: r.notna().sum()).min() == 3
    assert "multi_card" not in set(s["register_reason"].dropna())
    assert s.equals(
        sample_benchmark(measured_fixture, {"slab": 10, "none": 10}, failed_share=0.3, seed=0)
    )
    assert list(s.columns) == ["photo_id", "sha256", "local_path", "holder", "register_reason"]


def test_import_labels_orders_and_validates(tmp_path, measured_fixture):
    sample = sample_benchmark(measured_fixture, {"slab": 2}, failed_share=0.0, seed=0)
    pid = str(sample.loc[0, "photo_id"])
    labels = {
        "labels": [
            {
                "photo_id": pid,
                "points": [[108, 150], [10, 10], [8, 148], [110, 12]],
                "skip": False,
            }
        ]
    }
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels))
    out = import_labels(path, sample)
    assert np.allclose(out.loc[0, "quad"], _quad())
    assert list(out.columns) == ["photo_id", "sha256", "holder", "quad"]

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"labels": [{"photo_id": pid, "points": [[1, 1], [2, 2], [3, 3]], "skip": False}]}))
    with pytest.raises(ValueError, match=pid):
        import_labels(bad, sample)

    outside = tmp_path / "outside.json"
    outside.write_text(
        json.dumps({"labels": [{"photo_id": pid, "points": [[1, 1], [2, 2], [3, 3], [999, 999]], "skip": False}]})
    )
    with pytest.raises(ValueError, match=pid):
        import_labels(outside, sample)

    skipped = tmp_path / "skip.json"
    skipped.write_text(json.dumps({"labels": [{"photo_id": pid, "points": [], "skip": True}]}))
    assert import_labels(skipped, sample).empty


def test_corner_error_mm_on_known_offset():
    truth = np.array([[0, 0], [630, 0], [630, 880], [0, 880]], float)  # 10 px/mm
    pred = truth + [[5, 0], [0, 0], [0, 0], [0, 0]]
    assert np.allclose(corner_error_mm(pred, truth), [0.5, 0, 0, 0])


def test_bench_report_counts_unregistered():
    truth = np.array([[0, 0], [630, 0], [630, 880], [0, 880]], float)
    bench = pd.DataFrame(
        {
            "photo_id": ["a", "b"],
            "holder": ["slab", "slab"],
            "sha256": ["x", "y"],
            "quad": [list(truth.reshape(-1)), list(truth.reshape(-1))],
        }
    )
    r = bench_report(bench, {"a": truth, "b": None})
    assert r["all"]["n"] == 2 and r["all"]["registered"] == 1
    assert r["all"]["median_mm"] == 0.0
    assert r["slab"]["n"] == 2 and r["slab"]["registered"] == 1


def test_label_page_contains_every_photo(tmp_path, measured_fixture):
    sample = sample_benchmark(measured_fixture, {"slab": 6}, failed_share=0.3, seed=1)
    html = write_label_page(sample, tmp_path / "p.html").read_text()
    assert all(str(pid) in html for pid in sample["photo_id"])
    assert "labels" in html and "download" in html.lower()


def test_bench_strata_are_the_spec_defaults():
    assert BENCH_STRATA == {"slab": 100, "toploader": 70, "sleeve": 70, "none": 60}
