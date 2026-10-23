"""Central config: paths and secrets.

Everything reads from here so a future DATABASE_URL / STORAGE_URL switch
(see masterplan.md §22, hosted migration) has exactly one place to land.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("ML_DATA_ROOT", ROOT / "data"))
CONFIG_ROOT = Path(os.environ.get("ML_CONFIG_ROOT", ROOT / "config"))

# silver == JSONL source of truth, tables == derived CSV, bronze == raw API bytes
SILVER = DATA_ROOT / "silver"
TABLES = DATA_ROOT / "tables"
BRONZE = DATA_ROOT / "bronze"
OPS = DATA_ROOT / "ops"
IMAGES = DATA_ROOT / "store" / "images"
PRESETS = CONFIG_ROOT / "presets"


def load_env(path: Path | None = None) -> None:
    """Minimal .env loader. Real env always wins."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def secret(name: str) -> str | None:
    load_env()
    value = os.environ.get(name)
    return value or None


def ensure_dirs() -> None:
    for d in (SILVER, TABLES, BRONZE, OPS, IMAGES):
        d.mkdir(parents=True, exist_ok=True)
