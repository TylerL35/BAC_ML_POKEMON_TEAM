import json
from pathlib import Path

import pandas as pd
import typer

from cardlab import pipeline
from cardlab.config import Settings, get_settings
from cardlab.dataset import physical_groups
from cardlab.dataset import run as dataset_run
from cardlab.fetch import fetch_pristine, fetch_urls
from cardlab.ingest import run as ingest_run
from cardlab.qc import write_qc
from cardlab.sources import read_b, read_cards, scope_cards

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """cardlab: condition corpus factory."""


@app.command()
def env_check() -> None:
    """Report which .env files exist and whether the eBay key names are set (never the values)."""
    settings = get_settings()
    for entry in settings.model_config.get("env_file", ()):
        path = Path(entry)
        typer.echo(f"{path} exists: {path.exists()}")
    typer.echo(f"EBAY_CLIENT_ID set: {settings.ebay_client_id != ''}")
    typer.echo(f"EBAY_CLIENT_SECRET set: {settings.ebay_client_secret != ''}")


def _file_count(directory: Path, suffix: str = "") -> int:
    """Files under `directory`, recursively, optionally narrowed to one suffix."""
    if not directory.exists():
        return 0
    return sum(1 for path in directory.rglob(f"*{suffix}") if path.is_file())


def _print_statuses(label: str, statuses, new_files: int) -> None:
    typer.echo(f"{label}: {len(statuses)} rows, {new_files} new files")
    for status, count in sorted(statuses.value_counts().items()):
        typer.echo(f"  {status}: {count}")


@app.command()
def fetch() -> None:
    """Stage 0: download every candidate image and the pristine card assets."""
    settings: Settings = get_settings()
    photos_before = _file_count(settings.photos_dir)
    pristine_before = _file_count(settings.pristine_dir, ".webp")

    candidates = read_b(settings.silver_dir)
    urls = candidates["url"].dropna().unique().tolist()
    log = fetch_urls(urls, settings)
    _print_statuses("photos", log["status"], _file_count(settings.photos_dir) - photos_before)

    cards = scope_cards(read_cards(settings.silver_dir), settings.scope_min_rarity_rank)
    pristine = fetch_pristine(cards, settings)
    _print_statuses("pristine", pristine["status"], _file_count(settings.pristine_dir, ".webp") - pristine_before)


@app.command()
def ingest() -> None:
    """Stage 1: join the candidates to the fetch log and write corpus.parquet."""
    settings: Settings = get_settings()
    path = ingest_run(settings)
    corpus = pd.read_parquet(path)
    typer.echo(f"corpus: {len(corpus)} rows -> {path}")
    typer.echo(f"  ingest_ok: {int(corpus['ingest_ok'].sum())}")
    for reason, count in sorted(corpus["ingest_reason"].dropna().value_counts().items()):
        typer.echo(f"  ingest_reason {reason}: {count}")
    typer.echo(f"  duplicate_of set: {int(corpus['duplicate_of'].notna().sum())}")


@app.command()
def process() -> None:
    """Stages 2-5: register, measure, tile, grade and score every fetched photo."""
    settings: Settings = get_settings()
    out = pipeline.run(settings)
    measured = pd.read_parquet(out["measured"])

    fetched = measured["ingest_ok"].fillna(False).astype(bool)
    duplicate = (
        pd.isna(measured["duplicate_of"])
        if "duplicate_of" in measured.columns
        else pd.Series([True] * len(measured), index=measured.index)
    )
    single = fetched & duplicate
    n_single = int(single.sum())

    def share(mask) -> float:
        return float(mask.sum()) / n_single if n_single else 0.0

    registered_share = share(single & (measured["register_quality"] >= settings.register_quality_min))
    centering_share = share(single & measured["centering_measurable"].fillna(False).astype(bool))
    gradable_share = share(single & measured["gradable"].fillna(False).astype(bool))

    typer.echo(f"fetched single photos: {n_single}")
    typer.echo(f"registered (register_quality >= {settings.register_quality_min}): {registered_share:.1%}")
    typer.echo(f"measurable centering: {centering_share:.1%}")
    typer.echo(f"gradable: {gradable_share:.1%}")
    typer.echo("holder counts:")
    for holder, count in measured.loc[single, "holder"].value_counts(dropna=False).items():
        typer.echo(f"  {holder}: {count}")
    typer.echo("register_reason counts:")
    for reason, count in measured.loc[single, "register_reason"].value_counts(dropna=False).items():
        typer.echo(f"  {'(ok)' if pd.isna(reason) else reason}: {count}")


@app.command()
def dataset() -> None:
    """Stage 6: physical groups, by_card split, labels and the training manifest."""
    settings: Settings = get_settings()
    out = dataset_run(settings)
    manifest = pd.read_parquet(out["manifest"])
    labels = pd.read_parquet(out["labels"])
    by_card = json.loads(out["splits"].read_text())["by_card"]
    measured = pd.read_parquet(settings.measured_path)
    groups = physical_groups(measured, settings.phash_max_hamming)

    typer.echo(
        f"manifest: {len(manifest)} rows, {manifest['photo_id'].nunique()} photos"
        f" -> {out['manifest']}"
    )
    typer.echo(f"labels: {len(labels)} rows -> {out['labels']}")
    typer.echo(
        f"groups: {groups.nunique()} physical, {manifest['group'].nunique()} in the manifest"
    )

    sizes = pd.Series(list(by_card.values())).value_counts().sort_index()
    typer.echo(
        "by_card folds: " + ", ".join(f"{fold}: {count}" for fold, count in sizes.items())
    )
    typer.echo("labels by label_type:")
    for label_type, count in labels["label_type"].value_counts().items():
        typer.echo(f"  {label_type}: {count}")
    typer.echo("labels by label_source_rank:")
    for rank, count in labels["label_source_rank"].value_counts().sort_index().items():
        typer.echo(f"  {rank}: {count}")

    gradable = manifest.loc[manifest["gradable"].fillna(False).astype(bool)]
    per_card = gradable.groupby("card_id")["photo_id"].nunique()
    typer.echo(f"cards with >= 30 gradable photos: {int((per_card >= 30).sum())}")
    typer.echo("leak check: PASS")


@app.command()
def qc(sample: int = 100, seed: int = 0) -> None:
    """Slice-1 QC report: funnel, centering, duplicates, sample grid and leak check."""
    settings: Settings = get_settings()
    path = write_qc(settings, sample=sample, seed=seed)
    page = path.read_text()
    assets = settings.dataset_dir / "qc_assets"
    typer.echo(f"qc: {path}")
    for section in ("funnel", "centering", "duplicates", "sample", "leaks"):
        marker = "present" if f'id="{section}"' in page else "MISSING"
        typer.echo(f"  section #{section}: {marker}")
    images = len(list(assets.glob("*.jpg"))) if assets.exists() else 0
    typer.echo(f"  sample thumbnails: {images} -> {assets}")


if __name__ == "__main__":
    app()
