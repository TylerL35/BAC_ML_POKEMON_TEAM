"""The written corner-label page is real HTML: no ``.format`` braces, real SVG, a polygon."""
import cv2
import numpy as np
import pandas as pd

from cardlab.cornerbench import write_label_page


def _sample(tmp_path) -> pd.DataFrame:
    rows = []
    for i in range(2):
        path = tmp_path / f"photo{i}.png"
        cv2.imwrite(str(path), np.zeros((40, 30, 3), np.uint8))
        rows.append(
            {
                "photo_id": f"bench-{i}",
                "sha256": f"sha{i}",
                "local_path": str(path),
                "holder": "slab",
                "register_reason": None,
            }
        )
    return pd.DataFrame(
        rows, columns=["photo_id", "sha256", "local_path", "holder", "register_reason"]
    )


def test_label_page_has_no_leftover_format_braces(tmp_path):
    sample = _sample(tmp_path)
    html = write_label_page(sample, tmp_path / "labels.html").read_text(encoding="utf-8")
    assert "{{" not in html
    assert "}}" not in html
    assert "display: grid" in html
    assert "outline: 2px solid #4caf50" in html


def test_label_page_draws_elements_in_the_svg_namespace(tmp_path):
    sample = _sample(tmp_path)
    html = write_label_page(sample, tmp_path / "labels.html").read_text(encoding="utf-8")
    assert 'createElementNS("http://www.w3.org/2000/svg"' in html
    assert '<polygon points=' in html


def test_label_page_still_carries_photos_and_export(tmp_path):
    sample = _sample(tmp_path)
    html = write_label_page(sample, tmp_path / "labels.html").read_text(encoding="utf-8")
    assert "__PHOTOS__" not in html
    assert all(str(pid) in html for pid in sample["photo_id"])
    assert 'a.download = "labels.json"' in html
