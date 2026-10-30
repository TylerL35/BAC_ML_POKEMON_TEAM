import logging

import pandas as pd
import typer

from cardprep.config import get_settings
from cardprep.pipeline import fetch_listings, new_run_id, process_listings
from cardprep.soldcomps import Listing

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format="%(levelname)s %(message)s")


@app.command()
def fetch(
    keyword: str,
    sold_after: str | None = None,
    sold_before: str | None = None,
    max_pages: int = 1,
) -> None:
    """Fetch sold listings into data/listings/{run_id}.parquet (1 API request per page)."""
    run_id = new_run_id()
    fetch_listings(get_settings(), keyword, sold_after, sold_before, max_pages, run_id)
    typer.echo(run_id)


@app.command()
def process(run_id: str) -> None:
    """Download, crop, center, and blur-check the listings from a previous fetch."""
    settings = get_settings()
    df = pd.read_parquet(settings.listings_dir / f"{run_id}.parquet")
    listings = [Listing.model_validate({k: v for k, v in r.items() if pd.notna(v)}) for r in df.to_dict("records")]
    out = process_listings(settings, listings, run_id)
    _summary(out)


@app.command()
def run(
    keyword: str,
    sold_after: str | None = None,
    sold_before: str | None = None,
    max_pages: int = 1,
) -> None:
    """fetch + process in one go."""
    settings = get_settings()
    run_id = new_run_id()
    listings = fetch_listings(settings, keyword, sold_after, sold_before, max_pages, run_id)
    out = process_listings(settings, listings, run_id)
    _summary(out)
    typer.echo(f"review page: {settings.manifests_dir / f'{run_id}.html'}")


@app.command()
def embed(run_ids: list[str] = typer.Argument(None)) -> None:
    """Stage 2: compute SigLIP embeddings for runs (default: all stage-1 runs)."""
    from cardprep.embed import Embedder
    from cardprep.stage2 import load_runs, stage1_runs

    settings = get_settings()
    df, _ = load_runs(settings, run_ids or stage1_runs(settings), Embedder(settings.embed_model, settings.embed_batch_size))
    typer.echo(f"{len(df)} images embedded")


@app.command("label-page")
def label_page(run_ids: list[str] = typer.Argument(None)) -> None:
    """Stage 2: write the labeling page (default: all stage-1 runs)."""
    from cardprep.stage2 import make_label_page, stage1_runs

    settings = get_settings()
    typer.echo(f"open {make_label_page(settings, run_ids or stage1_runs(settings))}")


@app.command("train-filter")
def train_filter(labels: str | None = None) -> None:
    """Stage 2: train the single-card classifier from data/labels/labels.json."""
    from pathlib import Path

    from cardprep.stage2 import train_filter as _train

    typer.echo(str(_train(get_settings(), Path(labels) if labels else None)))


@app.command("filter")
def filter_cmd(run_ids: list[str] = typer.Argument(None)) -> None:
    """Stage 2: keep only single-card images (default: all stage-1 runs)."""
    from cardprep.stage2 import filter_run, stage1_runs

    settings = get_settings()
    for run in run_ids or stage1_runs(settings):
        out = filter_run(settings, run)
        reasons = out.loc[~out["is_single"], "reject_reason"].value_counts().to_dict()
        typer.echo(f"{run}: {int(out['is_single'].sum())}/{len(out)} single · rejected {reasons}")
        typer.echo(f"  review: {settings.manifests_dir / f'{run}_stage2.html'}")


def _summary(df: pd.DataFrame) -> None:
    done = df[df["processed_path"].notna()] if "processed_path" in df else df.iloc[0:0]
    statuses = done["crop_status"].value_counts().to_dict() if len(done) else {}
    blurry = int(done["is_blurry"].sum()) if len(done) else 0
    typer.echo(f"{len(df)} listings · {len(done)} processed · {blurry} blurry · crop {statuses}")


if __name__ == "__main__":
    app()
