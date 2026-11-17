from pathlib import Path

import typer

from cardlab.config import get_settings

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


if __name__ == "__main__":
    app()
