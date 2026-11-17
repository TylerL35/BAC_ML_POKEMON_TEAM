import cv2
import pandas as pd
from cardlab.config import Settings
from cardlab.pipeline import process_photo, run
from cardlab.pristine import from_image
from tests.cardlab.synth import place, render_card, to_asset, two_cards

S0 = Settings(_env_file=None)


def test_process_photo_runs_all_stages_and_survives_failure():
    ok = process_photo(place(render_card()).image, from_image(to_asset(render_card())), "unknown", S0)
    assert ok.reg.register_reason is None and len(ok.tiles) == 9 and ok.meas.centering_measurable
    bad = process_photo(two_cards(), None, "unknown", S0)
    assert bad.reg.register_reason == "multi_card" and bad.meas is None and bad.tiles == []


def test_batch_keeps_every_row(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path)
    s.photos_dir.mkdir(parents=True); (s.pristine_dir / "sv01").mkdir(parents=True)
    cv2.imwrite(str(s.photos_dir / "a.png"), place(render_card()).image)
    cv2.imwrite(str(s.photos_dir / "b.png"), two_cards())
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(render_card()))
    pd.DataFrame({
        "photo_id": ["x:1:0", "x:2:0", "x:3:0"], "card_id": ["sv01-253"] * 3, "card_set_id": ["sv01"] * 3,
        "card_local_id": ["253"] * 3, "holder_seed": ["unknown"] * 3,
        "local_path": [str(s.photos_dir / "a.png"), str(s.photos_dir / "b.png"), None],
        "ingest_ok": [True, True, False]}).to_parquet(s.corpus_path)
    out = run(s)
    measured, tiles, scores = (pd.read_parquet(out[k]) for k in ["measured", "tiles", "scores"])
    assert len(measured) == 3 and measured.gradable.tolist() == [True, False, False]
    assert measured.register_reason.tolist()[1] == "multi_card"
    assert len(tiles) == 9 and {"anomaly_border", "anomaly_silhouette"} <= set(scores.columns)
    assert s.sharpness_refs_path.exists()
