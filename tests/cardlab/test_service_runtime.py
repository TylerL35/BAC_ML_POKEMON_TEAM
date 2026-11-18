"""The runtime bundle: exported from the owner's data, loaded by the service.

Task 2.  ``export_runtime`` writes a tree that mirrors a ``data_root`` (grader,
card roster, reference images, centering references, optional SAM cache) plus a
``manifest.json`` with a SHA-256 for every file; ``load_runtime`` turns that tree
into a :class:`RuntimeContext`.  Every test builds its own synthetic data root
under ``tmp_path``: no SAM download, no real ``data/cardlab/``, no ``.env``.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cardlab.cli import app
from cardlab.service.runtime import RuntimeContext, export_runtime, load_runtime
from tests.cardlab.service_fakes import CARD_ID, write_fake_data_root


def _export(tmp_path) -> Path:
    """Export the synthetic data root (no SAM) and return the bundle directory."""
    settings = write_fake_data_root(tmp_path / "owner")
    return export_runtime(settings, tmp_path / "runtime", include_sam=False)


def _manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text())


def test_export_then_load_roundtrip(tmp_path):
    out = _export(tmp_path)

    # the tree mirrors a data root, so the service's Settings resolve inside it
    assert (out / "cardlab" / "pristine" / "sv01" / "001.webp").is_file()
    assert (out / "cardlab" / "pristine" / "centering_refs.json").is_file()
    assert (out / "cardlab" / "pristine" / "back_reference.png").is_file()
    assert (out / "silver" / "cards.jsonl").is_file()
    assert not (out / "hf").exists()

    ctx = load_runtime(out)
    assert isinstance(ctx, RuntimeContext)
    assert ctx.bundle.version
    assert ctx.settings.centering_fallback is False
    assert Path(ctx.settings.data_root) == out
    assert len(ctx.cards) == 1
    assert ctx.cards.loc[0, "card_id"] == CARD_ID

    manifest = _manifest(out)
    assert manifest["grader"] == f"grader-{ctx.bundle.version}"
    assert manifest["card_count"] == 1
    assert manifest["sam"] is False
    assert manifest["schema_version"] == "1"
    assert re.fullmatch(r"grader-[^+]+\+\d{8}", manifest["bundle_id"])


def test_manifest_lists_every_file_with_sha256(tmp_path):
    out = _export(tmp_path)
    manifest = _manifest(out)

    listed = [entry["path"] for entry in manifest["files"]]
    assert listed == sorted(listed)
    on_disk = {
        path.relative_to(out).as_posix()
        for path in out.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert set(listed) == on_disk
    assert "silver/cards.jsonl" in on_disk

    for entry in manifest["files"]:
        data = (out / entry["path"]).read_bytes()
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()

    # the roster is filtered to the in-scope cards: one card, one reference image
    roster = [
        json.loads(line)
        for line in (out / "silver" / "cards.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [row["card_id"] for row in roster] == [CARD_ID]


def test_export_refuses_without_centering_refs(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    settings.centering_refs_path.unlink()

    with pytest.raises(RuntimeError, match="centering-refs"):
        export_runtime(settings, tmp_path / "runtime", include_sam=False)
    assert not (tmp_path / "runtime" / "silver" / "cards.jsonl").exists()


def test_export_refuses_a_non_empty_out_dir_and_writes_nothing(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    out = tmp_path / "runtime"
    stale = out / "hf" / "model.bin"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale sam weights")

    with pytest.raises(RuntimeError, match="not an empty directory"):
        export_runtime(settings, out, include_sam=False)

    # the stale tree is untouched, and nothing of the new bundle was written: a second
    # export must never leave an old ``hf/`` behind while its manifest says sam: false
    assert stale.read_bytes() == b"stale sam weights"
    assert not (out / "silver").exists()
    assert not (out / "cardlab").exists()
    assert not (out / "manifest.json").exists()


def test_export_accepts_an_existing_empty_out_dir(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    out = tmp_path / "runtime"
    out.mkdir()

    assert export_runtime(settings, out, include_sam=False) == out
    assert (out / "manifest.json").is_file()


def test_export_refuses_out_dir_equal_to_data_root(tmp_path):
    settings = write_fake_data_root(tmp_path / "owner")
    roster_path = settings.silver_dir / "cards.jsonl"
    out_of_scope = {
        "card_id": "sv01-002",
        "set_id": "sv01",
        "local_id": "002",
        "name": "Out of scope",
        "rarity_rank": 0,
    }
    roster_path.write_text(roster_path.read_text() + json.dumps(out_of_scope) + "\n")
    before = roster_path.read_bytes()

    with pytest.raises(RuntimeError, match="overlaps the data root"):
        export_runtime(settings, settings.data_root, include_sam=False)

    # the owner's roster was not overwritten with the narrowed in-scope one
    assert roster_path.read_bytes() == before
    assert not (settings.data_root / "manifest.json").exists()


@pytest.mark.parametrize("where", ["inside", "above"])
def test_export_refuses_out_dir_overlapping_data_root(tmp_path, where):
    settings = write_fake_data_root(tmp_path / "owner")
    root = settings.data_root
    out = root / "runtime" if where == "inside" else root.parent

    with pytest.raises(RuntimeError, match="overlaps the data root"):
        export_runtime(settings, out, include_sam=False)
    assert not (root / "runtime").exists()


def test_ebay_enabled_follows_env(tmp_path, monkeypatch):
    out = _export(tmp_path)

    monkeypatch.delenv("EBAY_CLIENT_ID", raising=False)
    monkeypatch.delenv("EBAY_CLIENT_SECRET", raising=False)
    assert load_runtime(out).ebay_enabled is False

    monkeypatch.setenv("EBAY_CLIENT_ID", "dummy-id-123")
    monkeypatch.setenv("EBAY_CLIENT_SECRET", "dummy-secret-456")
    ctx = load_runtime(out)
    assert ctx.ebay_enabled is True
    assert "dummy-id-123" not in repr(ctx)
    assert "dummy-secret-456" not in repr(ctx)


def test_cli_export_prints_bundle_id_and_writes_tarball(tmp_path, monkeypatch):
    owner = write_fake_data_root(tmp_path / "owner").data_root
    monkeypatch.setenv("CARDLAB_DATA_ROOT", str(owner))

    result = CliRunner().invoke(
        app, ["export-runtime", "--out", str(tmp_path / "runtime"), "--no-sam", "--tar"]
    )
    assert result.exit_code == 0, result.output
    bundle_id = _manifest(tmp_path / "runtime")["bundle_id"]
    assert bundle_id in result.output
    assert (tmp_path / "runtime.tar.gz").is_file()
