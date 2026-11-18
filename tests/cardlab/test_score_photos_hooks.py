"""``score_photos``'s new ``card_id`` override and ``on_step`` hook.

Task 1 service hooks: a caller can force the resolved card and observe the
``card`` / ``registered`` / ``regions`` checkpoints without re-implementing
grading.  The defaults must keep the existing ``score_photos`` behaviour and its
returned key set exactly as they are today.
"""
from __future__ import annotations

import pytest

from cardlab.score_listing import score_photos
from tests.cardlab.service_fakes import (
    CARD_ID,
    CARDS,
    synthetic_photo,
    tiny_bundle,
    write_pristine,
)

#: the full answer key set for the tiny grader bundle, pinned from today's code.
GRADER_KEYS = {
    "score",
    "interval",
    "trained_range",
    "can_tell",
    "reason",
    "label_basis",
    "regions",
    "centering",
    "holder",
    "card_id",
    "in_scope",
    "p8",
    "p9",
    "p10",
    "register_methods",
    "title_other_set",
    "warnings",
}


def _env(tmp_path):
    return write_pristine(tmp_path), tiny_bundle()


def test_card_id_overrides_title(tmp_path):
    settings, bundle = _env(tmp_path)
    out = score_photos(
        [synthetic_photo()],
        "a title with no card number",
        bundle,
        settings,
        CARDS,
        card_id=CARD_ID,
    )
    assert out["card_id"] == CARD_ID
    assert out["in_scope"] is True


def test_unknown_card_id_raises(tmp_path):
    settings, bundle = _env(tmp_path)
    with pytest.raises(ValueError, match="unknown card_id"):
        score_photos([], "x", bundle, settings, CARDS, card_id="sv01-999")


def test_on_step_order_and_payloads(tmp_path):
    settings, bundle = _env(tmp_path)
    steps = []

    def on_step(name, payload):
        steps.append((name, payload))

    images = [synthetic_photo(), synthetic_photo((0.5, 0.3))]
    score_photos(
        images,
        "Synthetic Card 1/198",
        bundle,
        settings,
        CARDS,
        on_step=on_step,
    )

    names = [name for name, _ in steps]
    assert names == ["card", "registered", "regions"]

    card_payload = steps[0][1]
    assert set(card_payload) == {"card_id", "in_scope", "title_other_set", "warning"}
    assert card_payload["card_id"] == CARD_ID
    assert card_payload["in_scope"] is True

    registered_payload = steps[1][1]
    assert set(registered_payload) == {"results", "card_id"}
    assert registered_payload["card_id"] == CARD_ID
    assert len(registered_payload["results"]) == len(images)

    regions_payload = steps[2][1]
    assert "anomaly_border" in regions_payload["tiles"].columns


def test_defaults_unchanged(tmp_path):
    settings, bundle = _env(tmp_path)
    photo = synthetic_photo()
    title = "Synthetic Card 1/198"

    baseline = score_photos([photo], title, bundle, settings, CARDS)
    explicit = score_photos(
        [photo], title, bundle, settings, CARDS, card_id=None, on_step=None
    )

    assert set(baseline) == GRADER_KEYS
    assert set(explicit) == GRADER_KEYS
    assert explicit == baseline
