"""Fix B: ``measured.parquet`` must carry ``identity_score``.

``regcheck.registration_check`` reads identity scores from the measured table, so
``MEASURED_CARRY`` has to forward ``identity_score`` from registration into it.
"""
import cv2
import pandas as pd

from cardlab.config import Settings
from cardlab.pipeline import run
from cardlab.synth import place, render_card, to_asset


def test_measured_carries_identity_score(tmp_path):
    s = Settings(_env_file=None, data_root=tmp_path, registration_rules="v2")
    s.photos_dir.mkdir(parents=True)
    (s.pristine_dir / "sv01").mkdir(parents=True)
    card = render_card(art_seed=3)
    scene = place(card)
    cv2.imwrite(str(s.photos_dir / "a.png"), scene.image)
    cv2.imwrite(str(s.pristine_dir / "sv01" / "253.webp"), to_asset(card))
    pd.DataFrame({
        "photo_id": ["x:1:0"],
        "card_id": ["sv01-253"],
        "card_set_id": ["sv01"],
        "card_local_id": ["253"],
        "holder_seed": ["unknown"],
        "grader": [None],
        "sha256": ["a"],
        "local_path": [str(s.photos_dir / "a.png")],
        "ingest_ok": [True],
    }).to_parquet(s.corpus_path)

    measured = pd.read_parquet(run(s, workers=0)["measured"])
    assert "identity_score" in measured.columns
    assert measured.identity_score.notna().all()
    assert float(measured.identity_score.iloc[0]) >= 0.6
