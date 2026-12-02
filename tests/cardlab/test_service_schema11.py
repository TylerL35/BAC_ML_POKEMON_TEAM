"""Result schema 1.1: the additive fields, a v1 consumer's view, and the example files.

Task 1 of the GraderNet service plan.  Schema 1.1 only *adds* fields: every v1 key
keeps its v1 name and type, and the new ones are ``grade.grade``,
``grade.model_kind``, ``grade.attention``, ``grade.attention_image`` and the
top-level ``price``.  Nothing here reads the real data root, the network or
``.env``: the documents are built from :mod:`cardlab.service.result` and the
example files on disk.
"""
from __future__ import annotations

import json
from pathlib import Path

import jsonschema

import cardlab.service.result as result_module
from cardlab.service.jobs import JobStore
from cardlab.service.result import SCHEMA_VERSION, empty_result, grade_block

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "docs" / "api" / "result-v1.schema.json"
EXAMPLES_DIR = ROOT / "docs" / "api" / "examples"
CONTRACT = ROOT / "docs" / "service" / "CONTRACT.md"

#: the v1 top-level keys a v1 consumer reads, with the type each one has.
V1_TOP_LEVEL = {
    "schema_version": str,
    "job": dict,
    "card": (dict, type(None)),
    "photos": list,
    "centering": (dict, type(None)),
    "grade": (dict, type(None)),
    "warnings": list,
}

#: the v1 ``grade`` keys, with the type each one has (``bool`` is a ``bool``, never an int).
V1_GRADE = {
    "score": (float, type(None)),
    "interval": (list, type(None)),
    "p8": (float, type(None)),
    "p9": (float, type(None)),
    "p10": (float, type(None)),
    "can_tell": bool,
    "reason": (str, type(None)),
    "experimental": bool,
    "model": str,
    "model_accuracy": dict,
}

ATTENTION_KEYS = {"photo_index", "side", "region", "weight"}


def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _job() -> dict:
    """A queued job block, exactly as ``JobStore`` writes it."""
    return {
        "id": "3f2a1c9d8b7e4a6f9c0d5e2b1a4f7c83",
        "status": "queued",
        "step": None,
        "reason": None,
        "created": "2026-12-01T12:00:00+00:00",
        "updated": "2026-12-01T12:00:00+00:00",
        "attempts": 0,
        "timings_s": {},
        "input": {
            "kind": "photos",
            "card_id": "sv01-001",
            "ebay_url": None,
            "n_photos": 1,
        },
    }


class _Bundle:
    """The bits of a runtime grader bundle ``grade_block`` reads."""

    version = "2026-12-01"
    variant = "A"
    metrics = {"variants": {"A": {"balanced": 0.34, "exact": 0.41}}}


def _gbm_score() -> dict:
    """``score_photos``'s answer from the old gradient-boosting grader."""
    return {
        "score": 9.25,
        "interval": [9.0, 10.0],
        "p8": 0.2,
        "p9": 0.5,
        "p10": 0.3,
        "can_tell": True,
        "reason": None,
    }


def _gradernet_score() -> dict:
    """``score_photos``'s answer once a GraderNet bundle is in the runtime."""
    return {
        "can_tell": True,
        "reason": None,
        "p8": 0.15,
        "p9": 0.55,
        "p10": 0.30,
        "grade": 9,
        "model_kind": "gradernet",
        "attention": [
            {"photo_index": 0, "side": "front", "region": "corner_tl", "weight": 0.51},
            {"photo_index": 1, "side": "back", "region": "edge_r", "weight": 0.78},
        ],
        "attention_image": "p0_attention.jpg",
    }


def _document(score_out: dict, **extra) -> dict:
    result = empty_result(_job())
    result["grade"] = grade_block(score_out, _Bundle())
    result.update(extra)
    return result


# --- the version and the additive fields -----------------------------------


def test_schema_version_is_1_1():
    assert SCHEMA_VERSION == "1.1"
    assert result_module.SCHEMA_VERSION == "1.1"


def test_empty_result_keeps_every_v1_key_and_adds_price():
    result = empty_result(_job())

    assert set(result) == {
        "schema_version",
        "job",
        "card",
        "photos",
        "centering",
        "grade",
        "price",
        "warnings",
    }
    assert result["schema_version"] == "1.1"
    assert result["price"] is None
    for key, expected in V1_TOP_LEVEL.items():
        assert isinstance(result[key], expected), key
    jsonschema.validate(result, _schema())


def test_a_v1_consumer_reads_every_v1_grade_field_unchanged():
    grade = grade_block(_gbm_score(), _Bundle())

    for key, expected in V1_GRADE.items():
        assert key in grade, key
        assert isinstance(grade[key], expected), key
    assert grade["experimental"] is True
    assert grade["model"] == "2026-12-01"
    assert set(grade["model_accuracy"]) == {"balanced", "exact"}
    assert len(grade["interval"]) == 2


def test_the_old_grader_reports_gbm_and_no_attention():
    grade = grade_block(_gbm_score(), _Bundle())

    assert grade["model_kind"] == "gbm"
    assert grade["grade"] is None
    assert grade["attention"] == []
    assert grade["attention_image"] is None
    jsonschema.validate(_document(_gbm_score()), _schema())


def test_a_gradernet_grade_carries_its_decision_and_attention():
    grade = grade_block(_gradernet_score(), _Bundle())

    assert grade["model_kind"] == "gradernet"
    assert grade["grade"] == 9
    assert grade["attention_image"] == "p0_attention.jpg"
    assert [entry["weight"] for entry in grade["attention"]] == [0.78, 0.51]
    for entry in grade["attention"]:
        assert set(entry) == ATTENTION_KEYS
    jsonschema.validate(_document(_gradernet_score()), _schema())


def test_attention_is_capped_at_the_twelve_heaviest_tiles():
    score = _gradernet_score()
    score["attention"] = [
        {"photo_index": i % 2, "side": "front", "region": "corner_tl", "weight": i / 100}
        for i in range(20)
    ]

    grade = grade_block(score, _Bundle())

    assert len(grade["attention"]) == 12
    weights = [entry["weight"] for entry in grade["attention"]]
    assert weights == sorted(weights, reverse=True)
    assert weights[0] == 0.19
    jsonschema.validate(_document(score), _schema())


def test_attention_regions_outside_the_schema_enum_are_dropped():
    """A region the schema does not know never reaches the frontend."""
    score = _gradernet_score()
    score["attention"] = [
        {"photo_index": 0, "side": "front", "region": "corner_tl", "weight": 0.4},
        {"photo_index": 0, "side": "front", "region": "not_a_region", "weight": 0.9},
    ]

    grade = grade_block(score, _Bundle())

    assert [entry["region"] for entry in grade["attention"]] == ["corner_tl"]
    jsonschema.validate(_document(score), _schema())


def test_a_cannot_tell_grade_stays_null_and_bare():
    score = {
        "can_tell": False,
        "reason": "no gradable tile: reason",
        "p8": None,
        "p9": None,
        "p10": None,
        "grade": None,
        "model_kind": "gradernet",
        "attention": [],
        "attention_image": None,
    }

    grade = grade_block(score, _Bundle())

    assert grade["can_tell"] is False
    assert grade["grade"] is None
    assert grade["score"] is None
    assert grade["interval"] is None
    assert grade["model_kind"] == "gradernet"
    document = _document(score)
    document["price"] = None
    jsonschema.validate(document, _schema())


# --- the example files the frontend builds against -------------------------


def _examples() -> list[dict]:
    paths = sorted(EXAMPLES_DIR.glob("*.json"))
    assert paths, f"no example result files under {EXAMPLES_DIR}"
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def test_every_example_validates_against_the_1_1_schema():
    for document in _examples():
        jsonschema.validate(document, _schema())
        assert document["schema_version"] == "1.1"
        assert document["example"] is True


def test_examples_cover_the_four_cases_the_team_needs():
    documents = _examples()

    assert any(
        document["job"]["status"] == "done"
        and isinstance(document.get("price"), dict)
        and {"price_psa8", "price_psa9", "price_psa10", "expected_value", "currency", "as_of"}
        <= set(document["price"])
        and document["grade"]["can_tell"] is True
        for document in documents
    )
    assert any(
        isinstance(document.get("grade"), dict)
        and document["grade"]["can_tell"] is False
        and document["grade"]["grade"] is None
        and document["price"] is None
        for document in documents
    )
    assert any(document["job"]["status"] == "running" for document in documents)
    assert any(
        isinstance(document.get("price"), dict) and "error" in document["price"]
        for document in documents
    )


def test_examples_only_name_pictures_a_client_can_fetch():
    """Every picture name is one ``GET /v1/jobs/{id}/files/{name}`` serves."""
    for document in _examples():
        for photo in document["photos"]:
            names = list(photo["images"].values())
            if photo["centering"]["overlay"]:
                names.append(photo["centering"]["overlay"])
            names += [region["image"] for region in photo["regions"] if region["image"]]
            for name in names:
                if name is None:
                    continue
                assert name.startswith("p"), name
                assert name.endswith(".jpg"), name


# --- pre-1.1 jobs already on disk ------------------------------------------


def _price() -> dict:
    """A complete pricing answer: the six keys the frontend reads."""
    return {
        "price_psa8": 21.5,
        "price_psa9": 45.0,
        "price_psa10": 132.0,
        "expected_value": 61.25,
        "currency": "USD",
        "as_of": "2026-12-01",
    }


def _old_document() -> dict:
    """A ``schema_version: "1"`` result: what a job graded before this deploy holds."""
    document = _document(_gbm_score())
    document["schema_version"] = "1"
    del document["price"]
    for key in ("grade", "model_kind", "attention", "attention_image"):
        del document["grade"][key]
    return document


def _stored(tmp_path, document: dict) -> tuple[JobStore, str]:
    """A ``JobStore`` holding one job folder whose ``result.json`` is ``document``."""
    store = JobStore(tmp_path)
    job_id = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
    folder = tmp_path / job_id
    (folder / "input").mkdir(parents=True)
    (folder / "files").mkdir()
    (folder / "result.json").write_text(json.dumps(document), encoding="utf-8")
    return store, job_id


def test_a_pre_1_1_job_is_normalised_on_read(tmp_path):
    """An old result is served as 1.1 with the missing keys filled, never guessed."""
    store, job_id = _stored(tmp_path, _old_document())

    result = store.read(job_id)

    assert result["schema_version"] == "1.1"
    assert result["price"] is None
    grade = result["grade"]
    assert grade["model_kind"] == "gbm"
    assert grade["grade"] is None
    assert grade["attention"] == []
    assert grade["attention_image"] is None
    assert grade["score"] == 9.25 and grade["can_tell"] is True
    jsonschema.validate(result, _schema())


def test_a_pre_1_1_job_that_never_graded_is_normalised_too(tmp_path):
    document = _old_document()
    document["grade"] = None
    document["job"]["status"] = "failed"
    document["job"]["reason"] = "interrupted"
    store, job_id = _stored(tmp_path, document)

    result = store.read(job_id)

    assert result["schema_version"] == "1.1"
    assert result["grade"] is None
    assert result["price"] is None
    jsonschema.validate(result, _schema())


def test_a_1_1_job_is_served_verbatim(tmp_path):
    """Normalisation only upgrades an old document; a 1.1 one is not rewritten."""
    document = _document(_gradernet_score(), price=_price())
    store, job_id = _stored(tmp_path, document)

    assert store.read(job_id) == document


# --- the one-page contract for the teammates -------------------------------


def test_contract_doc_names_the_pricing_contract():
    text = CONTRACT.read_text(encoding="utf-8")

    for token in (
        "price(card_id, p8, p9, p10)",
        "price_psa8",
        "price_psa9",
        "price_psa10",
        "expected_value",
        "currency",
        "as_of",
        "sv01-001",
        "CARDLAB_PRICING_MODULE",
    ):
        assert token in text, token


def test_contract_doc_names_the_endpoints_and_the_1_1_fields():
    text = CONTRACT.read_text(encoding="utf-8")

    for token in (
        "/v1/health",
        "/v1/cards",
        "POST /v1/jobs",
        "GET /v1/jobs/{job_id}",
        "/v1/jobs/{job_id}/files/{name}",
        "schema_version",
        "1.1",
        "model_kind",
        "attention",
        "attention_image",
        "price",
    ):
        assert token in text, token


def test_contract_doc_answers_the_price_and_version_questions():
    """The four questions the reviewer said a frontend engineer will still ask."""
    text = CONTRACT.read_text(encoding="utf-8")

    assert "verbatim" in text
    assert "major units" in text and "21.50" in text
    assert "$id" in text and "schema_version" in text
    assert "`example`" in text
    assert "pricing bug" in text
