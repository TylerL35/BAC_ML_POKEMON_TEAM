"""The runtime bundle: everything the local service needs that is not code.

``export_runtime`` runs on the owner's machine (``cardlab export-runtime``) and copies
the grader, the in-scope card roster, the reference images and the centering references
out of a ``data_root`` into a tree that *is* a ``data_root``, adding a ``manifest.json``
with a SHA-256 for every file. The owner ships that tree as one archive; inside the
container it is mounted read-only at ``/data``. ``load_runtime`` turns it into a
:class:`RuntimeContext` — the only state the service (tasks 3-6) needs.

The service never reads the owner's ``data/cardlab/`` and never reads a dotenv file:
``load_runtime`` builds its ``Settings`` with ``_env_file=None``, so the eBay keys come
from the process environment (what docker compose's ``env_file:`` provides) and nothing
else. Importing this module never imports Hugging Face or torch: the SAM cache is only
downloaded when ``export_runtime`` is asked for it.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from cardlab.config import Settings
from cardlab.grader import GraderBundle
from cardlab.sources import read_cards, scope_cards

__all__ = [
    "GRADERNET_DIR",
    "MANIFEST_NAME",
    "SAM_CACHE_DIR",
    "SCHEMA_VERSION",
    "RuntimeContext",
    "export_runtime",
    "load_runtime",
    "newest_grader_dir",
    "sha256_file",
]

#: the bundle's format version; the service reports it as ``schema_version``.
SCHEMA_VERSION = "1"
#: the manifest's file name, at the bundle root (excluded from its own file list).
MANIFEST_NAME = "manifest.json"
#: where the Hugging Face cache lives inside the bundle.
SAM_CACHE_DIR = "hf"
#: where an exported GraderNet bundle lives inside the runtime bundle.
GRADERNET_DIR = "gradernet"


def sha256_file(path: Path) -> str:
    """The hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def newest_grader_dir(settings: Settings) -> Path:
    """The newest saved ``models/grader-*`` directory that is a grader bundle.

    The same rule ``cardlab score`` uses (``cli._load_newest_bundle``): the model
    directory names carry a date and sort, so the last one is the newest. A directory
    without ``refs.json`` is not a grader bundle — the GraderNet shipments
    (``models/grader-net-*``) sort after the date-named ones and hold no ``refs.json`` —
    so it is skipped rather than making the export fail.
    """
    models_dir = settings.models_dir
    graders = sorted(models_dir.glob("grader-*")) if models_dir.exists() else []
    graders = [path for path in graders if (path / "refs.json").is_file()]
    if not graders:
        raise RuntimeError(
            f"no saved grader under {models_dir}; run `cardlab train-grader` first"
        )
    return graders[-1]


# ------------------------------------------------------------------------- out target
# The export merges into ``out_dir`` (``dirs_exist_ok=True``) and never deletes, so the
# target has to be fresh: a second run would otherwise keep a stale ``hf/`` tree while its
# manifest says ``sam: false``, and stale references for cards the roster dropped. And it
# must not overlap the data root, or ``_write_cards`` could narrow the owner's own
# ``silver/cards.jsonl`` in place. Both refusals happen before anything is written.


def _check_out_dir(settings: Settings, out_dir: Path) -> None:
    """Refuse an export target that is not fresh, or that overlaps the data root."""
    out_dir = Path(out_dir)
    data_root = Path(settings.data_root).resolve()
    target = out_dir.resolve()
    if target == data_root or target in data_root.parents or data_root in target.parents:
        raise RuntimeError(
            f"refusing to export into {target}: it overlaps the data root {data_root}"
        )
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise RuntimeError(
            f"refusing to export into {target}: it exists and is not an empty directory; "
            f"export into a new directory, or remove it first"
        )


# --------------------------------------------------------------------------- sources
# The bundle's inputs are resolved and checked before anything is written, so a refusal
# never leaves a half-written bundle behind for the owner to publish by mistake.


def _grader_source(grader_dir: Path | None, settings: Settings) -> Path:
    """The grader bundle directory to copy: the given one, else the newest ``grader-*``."""
    grader_dir = Path(grader_dir) if grader_dir is not None else newest_grader_dir(settings)
    if not (grader_dir / "refs.json").is_file():
        raise RuntimeError(f"not a grader bundle (no refs.json): {grader_dir}")
    return grader_dir


def _centering_sources(settings: Settings) -> tuple[Path, Path]:
    """``(centering_refs.json, back_reference.png)``, refusing when either is missing."""
    refs = settings.centering_refs_path
    if not refs.is_file():
        raise RuntimeError(
            f"centering-refs missing: {refs}; run `cardlab centering-refs` first"
        )
    back = settings.back_reference_path
    if not back.is_file():
        raise RuntimeError(f"centering-refs incomplete: the back reference is missing: {back}")
    return refs, back


def _gradernet_source(gradernet_dir: Path | None) -> Path | None:
    """The GraderNet bundle directory to copy, refusing anything that is not one.

    A bundle is ``config.json`` plus its weights under either name the project uses:
    ``model.pt`` (``cardlab gn-export``) or ``final.pt`` (``refit_final``'s own run dir).
    """
    if gradernet_dir is None:
        return None
    gradernet_dir = Path(gradernet_dir)
    if not (gradernet_dir / "config.json").is_file():
        raise RuntimeError(f"not a GraderNet bundle (no config.json): {gradernet_dir}")
    if not any((gradernet_dir / name).is_file() for name in ("model.pt", "final.pt")):
        raise RuntimeError(
            f"not a GraderNet bundle (no model.pt or final.pt): {gradernet_dir}"
        )
    return gradernet_dir


def _in_scope_cards(settings: Settings) -> pd.DataFrame:
    """The roster the pipeline scopes in: ``rarity_rank >= scope_min_rarity_rank``."""
    cards = scope_cards(read_cards(settings.silver_dir), settings.scope_min_rarity_rank)
    if cards.empty:
        raise RuntimeError(
            f"no in-scope cards in {settings.silver_dir / 'cards.jsonl'} "
            f"(rarity_rank >= {settings.scope_min_rarity_rank})"
        )
    return cards


def _pristine_sources(settings: Settings, cards: pd.DataFrame) -> list[tuple[Path, Path]]:
    """``(source, bundle path)`` for every in-scope card's reference image."""
    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for _, card in cards.iterrows():
        set_id, local_id = str(card["set_id"]), str(card["local_id"])
        source = settings.pristine_dir / set_id / f"{local_id}.webp"
        if not source.is_file():
            missing.append(str(card["card_id"]))
            continue
        pairs.append((source, Path("cardlab") / "pristine" / set_id / source.name))
    if missing:
        raise RuntimeError(
            f"{len(missing)} in-scope card(s) have no pristine reference under "
            f"{settings.pristine_dir}: {', '.join(sorted(missing))}"
        )
    return pairs


# ---------------------------------------------------------------------------- writers


def _copy(source: Path, out_dir: Path, relative: Path) -> None:
    """Copy one file into the bundle, creating its parents."""
    target = out_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _json_cell(value: Any) -> Any:
    """A dataframe cell as a plain JSON value: NA and NaN become ``null``."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value.item() if hasattr(value, "item") else value


def _write_cards(cards: pd.DataFrame, target: Path) -> None:
    """Write the roster as one JSON object per line, in ``CARD_COLUMNS`` order."""
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({str(column): _json_cell(row[column]) for column in cards.columns})
        for _, row in cards.iterrows()
    ]
    target.write_text("".join(line + "\n" for line in lines))


def _export_sam(settings: Settings, out_dir: Path) -> None:
    """Download the SAM checkpoint into the bundle's own Hugging Face cache.

    Only ``cardlab export-runtime`` on the owner's machine reaches this: it is the one
    network call of the export, and the import lives inside so the ``include_sam=False``
    path never loads or contacts Hugging Face at all.
    """
    from huggingface_hub import snapshot_download

    target = out_dir / SAM_CACHE_DIR
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=settings.sam_checkpoint, local_dir=target)


def _file_entries(out_dir: Path) -> list[dict]:
    """Every bundle file but the manifest, sorted by path, with size and SHA-256."""
    entries = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path == out_dir / MANIFEST_NAME:
            continue
        entries.append(
            {
                "path": path.relative_to(out_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return entries


def export_runtime(
    settings: Settings,
    out_dir: Path,
    grader_dir: Path | None = None,
    include_sam: bool = True,
    gradernet_dir: Path | None = None,
) -> Path:
    """Build a runtime bundle at ``out_dir`` from the owner's data root; return ``out_dir``.

    The tree mirrors a ``data_root``: ``cardlab/models/<grader>/``, ``cardlab/pristine/``
    (the in-scope cards' references plus the centering references), ``silver/cards.jsonl``
    filtered to the in-scope cards, ``hf/`` when ``include_sam``, and ``manifest.json``.
    ``grader_dir`` defaults to the newest ``models/grader-*``.

    ``gradernet_dir`` adds a GraderNet bundle (``cardlab gn-export``'s output, or
    ``refit_final``'s run dir) at ``gradernet/`` and names it in the manifest; without it
    the service grades with the old grader exactly as before.

    Refuses, with ``RuntimeError``, when ``out_dir`` is a non-empty directory (the export
    merges and never deletes, so a re-used target would not mirror the data root) or when
    ``out_dir`` and ``settings.data_root`` overlap (writing the narrowed roster over the
    owner's own would lose data).
    """
    out_dir = Path(out_dir)
    _check_out_dir(settings, out_dir)
    source_grader = _grader_source(grader_dir, settings)
    source_gradernet = _gradernet_source(gradernet_dir)
    refs, back = _centering_sources(settings)
    cards = _in_scope_cards(settings)
    pristine = _pristine_sources(settings, cards)

    # Everything the bundle needs exists: from here on, export only writes.
    shutil.copytree(
        source_grader,
        out_dir / "cardlab" / "models" / source_grader.name,
        dirs_exist_ok=True,
    )
    for source, relative in pristine:
        _copy(source, out_dir, relative)
    _copy(refs, out_dir, Path("cardlab") / "pristine" / refs.name)
    _copy(back, out_dir, Path("cardlab") / "pristine" / back.name)
    _write_cards(cards, out_dir / "silver" / "cards.jsonl")
    if source_gradernet is not None:
        shutil.copytree(source_gradernet, out_dir / GRADERNET_DIR, dirs_exist_ok=True)
    if include_sam:
        _export_sam(settings, out_dir)

    now = datetime.now(timezone.utc)
    manifest = {
        "bundle_id": f"{source_grader.name}+{now:%Y%m%d}",
        "created": now.isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        "grader": source_grader.name,
        "gradernet": GRADERNET_DIR if source_gradernet is not None else None,
        "card_count": int(len(cards)),
        "sam": bool(include_sam),
        "files": _file_entries(out_dir),
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out_dir


@dataclass
class RuntimeContext:
    """Everything the service loads once at start-up.

    ``settings`` is deliberately left out of the repr: it holds the eBay keys, and a repr
    ends up in log files.
    """

    settings: Settings
    bundle: GraderBundle
    cards: pd.DataFrame
    manifest: dict
    ebay_enabled: bool
    gradernet: Any = None

    def __repr__(self) -> str:
        return (
            f"RuntimeContext(bundle_id={self.manifest.get('bundle_id')!r}, "
            f"model={self.bundle.version!r}, cards={len(self.cards)}, "
            f"ebay_enabled={self.ebay_enabled})"
        )


def load_runtime(data_root: Path) -> RuntimeContext:
    """Load a runtime bundle mounted at ``data_root``.

    The eBay keys come from the process environment only: ``_env_file=None`` keeps this
    from ever opening the owner's dotenv files. Centering's pristine fallback stays off,
    as the spec settles it.
    """
    data_root = Path(data_root)
    manifest_path = data_root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise RuntimeError(f"not a runtime bundle (no {MANIFEST_NAME}): {data_root}")
    manifest = json.loads(manifest_path.read_text())

    settings = Settings(data_root=data_root, centering_fallback=False, _env_file=None)
    grader_name = manifest.get("grader")
    grader_dir = settings.models_dir / grader_name if grader_name else newest_grader_dir(settings)
    if not grader_dir.is_dir():
        raise RuntimeError(f"the bundle's manifest names a missing grader: {grader_name}")
    bundle = GraderBundle.load(grader_dir)

    # Imported here, not at module level: this module stays free of torch and Hugging
    # Face for every service path that does not carry a GraderNet bundle.
    gradernet = None
    if manifest.get("gradernet"):
        from cardlab.gn_infer import GraderNetPredictor

        gradernet_dir = data_root / str(manifest["gradernet"])
        gradernet = GraderNetPredictor.load(gradernet_dir)

    return RuntimeContext(
        settings=settings,
        bundle=bundle,
        cards=read_cards(settings.silver_dir),
        manifest=manifest,
        ebay_enabled=bool(settings.ebay_client_id and settings.ebay_client_secret),
        gradernet=gradernet,
    )
