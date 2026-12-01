"""The benchmark sample keeps only rows that can actually be labelled."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.cornerbench import _COLUMNS, sample_benchmark

_COLUMNS_TODAY = ["photo_id", "sha256", "local_path", "holder", "register_reason"]


def _image(tmp_path, name: str) -> str:
    path = tmp_path / name
    cv2.imwrite(str(path), np.zeros((20, 20, 3), np.uint8))
    return str(path)


def _row(photo_id, holder, reason, local_path) -> dict:
    return {
        "photo_id": photo_id,
        "sha256": f"sha-{photo_id}",
        "local_path": local_path,
        "holder": holder,
        "register_reason": reason,
    }


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_COLUMNS_TODAY)


def _ids(frame: pd.DataFrame) -> set[str]:
    return {str(v) for v in frame["photo_id"]}


def _split(frame: pd.DataFrame) -> tuple[set[str], set[str]]:
    failed = frame[frame["register_reason"].notna()]
    accepted = frame[frame["register_reason"].isna()]
    return _ids(failed), _ids(accepted)


def test_rows_without_an_image_are_in_neither_pool(tmp_path):
    ok_photo = _image(tmp_path, "ok.png")
    fail_photo = _image(tmp_path, "fail.png")
    rows = [
        _row("slab-ok", "slab", None, ok_photo),
        _row("slab-fail", "slab", "aspect", fail_photo),
        _row("slab-null", "slab", None, None),
        _row("slab-missing", "slab", None, str(tmp_path / "absent.png")),
        _row("slab-null-fail", "slab", "aspect", None),
        _row("slab-missing-fail", "slab", "aspect", str(tmp_path / "absent2.png")),
        _row("slab-empty-path", "slab", None, ""),
        _row("toploader-ok", "toploader", None, ok_photo),
    ]
    sample = sample_benchmark(
        _frame(rows), {"slab": 100, "toploader": 1}, failed_share=0.3, seed=0
    )

    failed, accepted = _split(sample)
    for pid in (
        "slab-null",
        "slab-missing",
        "slab-null-fail",
        "slab-missing-fail",
        "slab-empty-path",
    ):
        assert pid not in failed
        assert pid not in accepted
        assert pid not in _ids(sample)
    assert failed == {"slab-fail"}
    assert accepted == {"slab-ok", "toploader-ok"}
    assert set(sample["local_path"]).issubset(
        {p for p in sample["local_path"] if Path(p).exists()}
    )


def test_unreadable_rows_are_dropped_from_both_pools(tmp_path):
    photo = _image(tmp_path, "photo.png")
    rows = [
        _row("good", "sleeve", None, photo),
        _row("broken", "sleeve", "unreadable", photo),
        _row("broken-fetched", "sleeve", "unreadable", None),
        _row("rejected", "sleeve", "blur", photo),
    ]
    sample = sample_benchmark(_frame(rows), {"sleeve": 100}, failed_share=0.5, seed=3)
    failed, accepted = _split(sample)
    assert "broken" not in failed and "broken" not in accepted
    assert "broken-fetched" not in failed and "broken-fetched" not in accepted
    assert failed == {"rejected"}
    assert accepted == {"good"}


def test_clean_frame_keeps_counts_and_is_deterministic(tmp_path):
    rows = []
    for holder in ("slab", "none"):
        for i in range(20):
            rows.append(
                _row(
                    f"{holder}-{i}",
                    holder,
                    "aspect" if i % 4 == 0 else None,
                    _image(tmp_path, f"{holder}-{i}.png"),
                )
            )
    frame = _frame(rows)
    strata = {"slab": 10, "none": 6}
    sample = sample_benchmark(frame, strata, failed_share=0.3, seed=7)
    assert sample.groupby("holder").size().to_dict() == strata
    assert sample.groupby("holder")["register_reason"].apply(
        lambda r: r.notna().sum()
    ).to_dict() == {"none": 2, "slab": 3}
    assert "multi_card" not in set(sample["register_reason"].dropna())
    assert sample.equals(sample_benchmark(frame, strata, failed_share=0.3, seed=7))


def test_all_rows_dropped_returns_an_empty_frame_with_the_same_columns(tmp_path):
    rows = [
        _row("null-path", "slab", None, None),
        _row("gone", "slab", None, str(tmp_path / "gone.png")),
        _row("unreadable", "slab", "unreadable", _image(tmp_path, "ok.png")),
    ]
    sample = sample_benchmark(_frame(rows), {"slab": 10}, seed=0)
    assert sample.empty
    assert list(sample.columns) == _COLUMNS == _COLUMNS_TODAY

    empty_in = sample_benchmark(_frame([]), {"slab": 10}, seed=0)
    assert empty_in.empty
    assert list(empty_in.columns) == _COLUMNS
