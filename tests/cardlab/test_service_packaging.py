"""Docker packaging and teammate docs (cardlab local grading service).

Task 6.  These tests never build an image, never start a container and never touch
the owner's data: they parse the files a teammate is handed and assert the
promises the README and the API guide make.  The two authorities they check
against are ``cardlab.service.app.ERROR_CODES`` (error codes) and
``docs/api/result-v1.schema.json`` (field names).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

from cardlab.service.app import ERROR_CODES

ROOT = Path(__file__).resolve().parents[2]
SERVICE = ROOT / "service"
DOCKERFILE = SERVICE / "Dockerfile"
COMPOSE = SERVICE / "docker-compose.yml"
ENTRYPOINT = SERVICE / "entrypoint.sh"
ENV_EXAMPLE = SERVICE / ".env.example"
README = SERVICE / "README.md"
API_DOC = ROOT / "docs" / "api" / "v1.md"
SCHEMA_PATH = ROOT / "docs" / "api" / "result-v1.schema.json"

#: the reason values the result document can carry, as the code produces them:
#: ``register`` (outer-quad and card-quad gates), ``measure_centering`` and
#: ``region_gradable`` (plus ``"register"`` when a photo has no tiles at all).
REGISTER_REASONS = (
    "no_foreground",
    "multi_card",
    "not_convex",
    "cut_off",
    "angle",
    "area",
    "aspect",
    "no_card_quad",
    "holder_no_inner_quad",
)
CENTERING_REASONS = (
    "not_registered",
    "low_resolution",
    "no_reference",
    "low_alignment",
    "implausible_shift",
)
REGION_REASONS = ("register", "resolution", "region_px", "blur")
#: ``JobStore.set_status`` reasons a failed job reports.
JOB_REASONS = ("timeout", "interrupted", "worker_crashed")


def _compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def _volume_specs() -> list[str]:
    """The cardlab service's volumes as ``source:target[:ro]`` strings.

    Both compose volume syntaxes (the short string and the long mapping) normalise
    to the same spec, so the mount promises hold however the file is written.
    """
    specs: list[str] = []
    for entry in _compose()["services"]["cardlab"]["volumes"]:
        if isinstance(entry, str):
            specs.append(entry)
            continue
        spec = f"{entry.get('source', '')}:{entry.get('target', '')}"
        if entry.get("read_only"):
            spec += ":ro"
        specs.append(spec)
    return specs


def _property_names(node: object) -> set[str]:
    """Every property name declared anywhere in the schema, ``$defs`` included."""
    names: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                names.update(str(name) for name in value)
            names |= _property_names(value)
    elif isinstance(node, list):
        for item in node:
            names |= _property_names(item)
    return names


def test_compose_mounts_runtime_read_only_and_never_data_cardlab():
    specs = _volume_specs()
    assert "./runtime:/runtime:ro" in specs
    assert "cardlab-data:/data" in specs
    for spec in specs:
        source = spec.split(":", 1)[0]
        assert "data/cardlab" not in source, spec
    assert "data/cardlab" not in README.read_text(encoding="utf-8")


def test_compose_builds_the_repo_root_and_publishes_port_8000():
    service = _compose()["services"]["cardlab"]
    assert service["build"]["context"] == ".."
    assert service["build"]["dockerfile"] == "service/Dockerfile"
    assert service["ports"] == ["8000:8000"]
    assert service["restart"] == "unless-stopped"
    env_files = service["env_file"]
    assert {"path": ".env", "required": False} in env_files


def test_env_example_has_no_values():
    lines = [
        line.strip()
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assignments = [line for line in lines if not line.startswith("#")]
    assert assignments == ["EBAY_CLIENT_ID=", "EBAY_CLIENT_SECRET="]
    # a comment tells the teammate the keys are their own and optional
    comments = "\n".join(line for line in lines if line.startswith("#")).lower()
    assert "optional" in comments
    assert "your own" in comments


def test_dockerfile_uses_cpu_torch_and_offline_hf():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(r"^FROM python:3\.12-slim$", text, re.MULTILINE)
    # CPU torch first, from the CPU index, then the project's service extra ...
    assert "https://download.pytorch.org/whl/cpu" in text
    assert text.index("download.pytorch.org/whl/cpu") < text.index('pip install ".[service]"')
    assert 'pip install ".[service]"' in text
    # ... then sam2, pinned to the version the owner's .venv runs.
    assert "sam2==1.1.0" in text
    assert "HF_HUB_OFFLINE=1" in text
    assert "HF_HOME=/data/hf" in text
    assert "CARDLAB_DATA_ROOT=/data" in text
    assert "EXPOSE 8000" in text
    assert 'ENTRYPOINT ["/app/service/entrypoint.sh"]' in text
    # a non-root user owns the container's process
    users = [
        line.split()[1]
        for line in text.splitlines()
        if line.strip().upper().startswith("USER ")
    ]
    assert users and users[-1] != "root"


def test_entrypoint_copies_the_bundle_and_serves():
    assert ENTRYPOINT.is_file()
    assert os.access(ENTRYPOINT, os.X_OK), "entrypoint.sh must be executable"
    text = ENTRYPOINT.read_text(encoding="utf-8")
    assert text.startswith("#!"), "entrypoint.sh needs a shebang"
    assert "/runtime/manifest.json" in text
    assert "/data/manifest.json" in text
    assert "runtime bundle not found: unpack it into service/runtime/" in text
    assert re.search(r"^\s*exit 2\s*$", text, re.MULTILINE)
    assert re.search(r"cp\b[^\n]*/runtime/\.", text), "copies the bundle into /data"
    assert (
        "cardlab serve --data-root /data --jobs /data/jobs"
        " --host 0.0.0.0 --port 8000"
    ) in text
    assert re.search(r"^\s*exec ", text, re.MULTILINE)


def test_api_doc_lists_every_error_code():
    doc = API_DOC.read_text(encoding="utf-8")
    for code in ERROR_CODES:
        assert f"`{code}`" in doc, code


def test_api_doc_lists_every_schema_field():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    names = _property_names(schema)
    assert len(names) > 40, names
    doc = API_DOC.read_text(encoding="utf-8")
    missing = sorted(name for name in names if f"`{name}`" not in doc)
    assert not missing, missing


def test_api_doc_lists_every_reason_value():
    doc = API_DOC.read_text(encoding="utf-8")
    for reason in REGISTER_REASONS + CENTERING_REASONS + REGION_REASONS:
        assert f"`{reason}`" in doc, reason
    assert "glare <n>%" in doc
    for reason in JOB_REASONS:
        assert f"`{reason}`" in doc, reason
    assert "error: <ExceptionType>" in doc


def test_readme_takes_a_teammate_from_clone_to_docs():
    text = README.read_text(encoding="utf-8")
    assert "Docker Desktop" in text
    assert re.search(r"about 4 GB|~4 GB|4 GB", text)
    assert "service/runtime/" in text, "tells the teammate where the bundle goes"
    assert "cp .env.example .env" in text
    assert "docker compose up --build" in text
    assert "http://localhost:8000/docs" in text
    assert "troubleshooting" in text.lower()
    assert "curl" in text
    assert "--form" in text or "-F " in text  # the photo upload example
    assert "ebay_url" in text
    # The README must warn that the grades are experimental and name where the model's own
    # held-out figures live -- without hard-coding them: they change with every model swap.
    assert "experimental" in text.lower()
    assert "model_accuracy" in text
    for stale in ("0.37", "0.43", "balanced accuracy", "exact accuracy"):
        assert stale not in text, f"the README hard-codes {stale!r}"
