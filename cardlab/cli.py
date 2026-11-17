from pathlib import Path

import pandas as pd
import typer

from cardlab.config import Settings, get_settings
from cardlab.fetch import fetch_pristine, fetch_urls
from cardlab.ingest import run as ingest_run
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


if __name__ == "__main__":
    app()
