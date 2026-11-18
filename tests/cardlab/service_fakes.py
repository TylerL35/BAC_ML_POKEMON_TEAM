"""Shared synthetic fixtures for the service tests.

One synthetic in-scope card (``sv01-001``, a ``render_miscut`` front), its pristine
reference, a tiny 8/9/10 grader trained on synthetic data, and the centering /
segmenter fakes the ``score_photos`` hook tests drive.  ``write_fake_data_root`` adds
up the whole tree a ``data_root`` needs (roster, references, grader), so the runtime
tests can export a bundle from inside ``tmp_path``.  Nothing here touches the real
data root or ``.env``: every ``Settings`` is built with ``_env_file=None`` and any
on-disk fixture lives under the caller's ``tmp_path`` root.
"""
from __future__ import annotations

import functools
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cardlab.centering_refs import save_centering_refs
from cardlab.config import Settings
from cardlab.grader import train_grader
from cardlab.regions import REGION_NAMES
from cardlab.synth import place, render_card, render_miscut, to_asset
from tests.cardlab.centering_fakes import REFS_SYN
from tests.cardlab.fakes_stage2 import FakeSegmenter

CARD_ID = "sv01-001"

CARDS = pd.DataFrame(
    {
        "card_id": [CARD_ID],
        "set_id": ["sv01"],
        "local_id": ["001"],
        "name": ["Synthetic Card"],
    }
)

__all__ = [
    "CARD_ID",
    "CARDS",
    "REFS_SYN",
    "FakeSegmenter",
    "tiny_bundle",
    "write_fake_data_root",
    "write_pristine",
    "synthetic_photo",
]


def synthetic_photo(shift: tuple[float, float] = (1.0, -0.5)) -> np.ndarray:
    """One BGR photo of the synthetic card, placed straight-on."""
    return place(render_miscut(shift)).image


def write_pristine(tmp_path) -> Settings:
    """A ``Settings`` rooted at ``tmp_path`` with ``pristine/sv01/001.webp`` written."""
    settings = Settings(_env_file=None, data_root=tmp_path)
    (settings.pristine_dir / "sv01").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(settings.pristine_dir / "sv01" / "001.webp"),
        to_asset(render_card()),
    )
    return settings


def write_fake_data_root(tmp_path) -> Settings:
    """A complete synthetic data root: one in-scope card, its reference, refs and a grader.

    Writes ``silver/cards.jsonl`` (the one in-scope ``sv01-001`` row),
    ``cardlab/pristine/sv01/001.webp``, ``cardlab/pristine/centering_refs.json`` plus
    ``back_reference.png`` (through ``save_centering_refs`` with ``REFS_SYN``), and one
    trained grader under ``cardlab/models/grader-<version>/``.  The returned ``Settings``
    is rooted at ``tmp_path``; nothing here reads a dotenv file or the real data root.
    """
    settings = write_pristine(tmp_path)
    save_centering_refs(REFS_SYN, settings)

    settings.silver_dir.mkdir(parents=True, exist_ok=True)
    roster = {
        "card_id": CARD_ID,
        "set_id": "sv01",
        "local_id": "001",
        "name": "Synthetic Card",
        "rarity_norm": "double_rare",
        # in scope: the default scope_min_rarity_rank is 2
        "rarity_rank": 5,
        "image_url_hi": "https://example.invalid/sv01/001/high.webp",
    }
    (settings.silver_dir / "cards.jsonl").write_text(json.dumps(roster) + "\n")

    bundle = tiny_bundle()
    bundle.save(settings.models_dir / f"grader-{bundle.version}")
    return settings


def _manifest(
    n_cards=15,
    per_card=12,
    signal_in_nn=True,
    signal_in_measure=False,
    eights=True,
    seed=0,
):
    rng = np.random.default_rng(seed)
    rows = []
    grades = [8.0, 9.0, 10.0] if eights else [9.0, 10.0]
    for c in range(n_cards):
        for i in range(per_card):
            g = float(rng.choice(grades))
            border = (10 - g) / 2 + rng.normal(0, 0.02) if signal_in_measure else rng.random()
            for name in REGION_NAMES:
                rows.append(
                    {
                        "photo_id": f"p{c}-{i}",
                        "group": f"g{c}-{i}",
                        "card_id": f"sv01-{c:03d}",
                        "fold": c % 5,
                        "tile_name": name,
                        "is_back": False,
                        "gradable": True,
                        "holder": "slab",
                        "anomaly_border": border,
                        "anomaly_silhouette": rng.random(),
                        "whitening_frac": rng.random() * 0.1,
                        "outline_dev_mm": rng.random(),
                        "sharpness": 0.001 + 0.001 * rng.random(),
                        "glare_frac": 0.0,
                        "centering_lr": 0.5,
                        "centering_tb": 0.5,
                        "centering_measurable": True,
                        "px_per_mm": 14.0,
                        "label_lo": g,
                        "label_hi": g,
                        "label_source_rank": 1,
                        "nn_p10": float(g == 10.0) * 0.8 + 0.1 if signal_in_nn else rng.random(),
                        "nn_grade": g + rng.normal(0, 0.2) if signal_in_nn else 9 + rng.normal(0, 0.6),
                    }
                )
    return pd.DataFrame(rows)


def _nn(m):
    cols = m[["nn_p10", "nn_grade"]].assign(nn_p8=np.nan, nn_p9=np.nan)
    return {"dinov3": {k: cols for k in [0, 1, 2, 3, 4, "final"]}}


@functools.lru_cache(maxsize=1)
def tiny_bundle():
    """A tiny 8/9/10 grader trained on synthetic data (cached; no network probes)."""
    with tempfile.TemporaryDirectory(prefix="cardlab-service-fakes-") as tmp:
        settings = Settings(
            _env_file=None, grader_min_per_grade=20, data_root=Path(tmp)
        )
        manifest = _manifest()
        return train_grader(manifest, settings, nn=_nn(manifest))
