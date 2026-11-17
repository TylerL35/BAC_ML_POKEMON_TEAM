import pandas as pd
from cardlab.anomaly import score_tiles


def test_scores_are_normalised_within_the_photo():
    t = pd.DataFrame({
        "photo_id": ["p"] * 4, "tile_name": ["edge_l", "edge_r", "corner_tl", "surface_art"],
        "gradable": [True, True, False, True],
        "whitening_frac": [0.30, 0.05, 0.50, None], "outline_dev_mm": [0.2, 0.0, 3.0, None]})
    out = score_tiles(t).set_index("tile_name")
    assert out.loc["edge_l", "anomaly_border"] == 1.0 and out.loc["edge_r", "anomaly_border"] == 0.0
    assert abs(out.loc["edge_l", "anomaly_silhouette"] - 0.1) < 1e-9
    assert pd.isna(out.loc["corner_tl", "anomaly_border"]) and pd.isna(out.loc["surface_art", "anomaly_silhouette"])
