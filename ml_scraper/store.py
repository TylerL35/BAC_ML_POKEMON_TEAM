"""The store seam.

JSONL is the source of truth (append-only); CSV is a derived view. Every read
and write in the project goes through this module so backends can be swapped
(JSONL -> SQLite -> Postgres) without touching adapters or jobs.

Design rules, from masterplan.md §8:
  1. JSONL is append-only. Nothing is ever rewritten.
  2. CSV is derived and safe to delete.
  3. Bronze raw responses are immutable.
  4. Every record carries fetched_at / source / job_id where relevant.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from . import config

# entity -> fields that identify a record for dedupe
DEDUPE_KEYS: dict[str, tuple[str, ...]] = {
    "cards": ("card_id",),
    "listings": ("item_id",),
    "item_specifics": ("item_id", "name"),
    "images": ("item_id", "position"),  # gallery slot; eBay rotates .jpg/.webp for one image
    "snapshots": ("item_id", "seen_at", "sweep_id"),
    "sales": ("sale_id",),
    "comps": ("card_id", "grade_bucket", "window_days", "last_fetched"),
    "psa_queue": ("cert_number",),
}

# append-only event logs: no dedupe, every line is a new fact
EVENT_ENTITIES = ("jobs", "api_calls", "runs")

ALL_ENTITIES = tuple(DEDUPE_KEYS) + EVENT_ENTITIES


def _key(record: dict[str, Any], fields: Sequence[str]) -> tuple:
    return tuple(str(record.get(f)) for f in fields)


class Store:
    def __init__(self, root: Path | None = None, data_root: Path | None = None):
        self.root = Path(root) if root else config.SILVER
        self.ops_root = Path(data_root) / "ops" if data_root else config.OPS
        self.tables_root = Path(data_root) / "tables" if data_root else config.TABLES
        self.root.mkdir(parents=True, exist_ok=True)
        self.ops_root.mkdir(parents=True, exist_ok=True)
        self.tables_root.mkdir(parents=True, exist_ok=True)
        self._keys: dict[str, set[tuple]] = {}

    # ---------- paths ----------

    def path(self, entity: str) -> Path:
        base = self.ops_root if entity in EVENT_ENTITIES else self.root
        return base / f"{entity}.jsonl"

    # ---------- write ----------

    def append(self, entity: str, records: Iterable[dict[str, Any]]) -> tuple[int, int]:
        """Append records, skipping ones whose dedupe key already exists.

        Returns (added, skipped).
        """
        added = skipped = 0
        lines: list[str] = []

        if entity in EVENT_ENTITIES:
            for rec in records:
                lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
                added += 1
        else:
            fields = DEDUPE_KEYS.get(entity)
            if not fields:
                raise ValueError(f"unknown entity {entity!r}")
            seen = self._existing_keys(entity)
            for rec in records:
                k = _key(rec, fields)
                if k in seen:
                    skipped += 1
                    continue
                seen.add(k)
                lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))
                added += 1

        if lines:
            with self.path(entity).open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        return added, skipped

    def _existing_keys(self, entity: str) -> set[tuple]:
        if entity not in self._keys:
            fields = DEDUPE_KEYS[entity]
            self._keys[entity] = {_key(r, fields) for r in self.read(entity)}
        return self._keys[entity]

    # ---------- read ----------

    def read(self, entity: str, **filters: Any) -> Iterator[dict[str, Any]]:
        p = self.path(entity)
        if not p.exists():
            return
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if all(rec.get(k) == v for k, v in filters.items()):
                    yield rec

    def count(self, entity: str, **filters: Any) -> int:
        return sum(1 for _ in self.read(entity, **filters))

    def latest(self, entity: str, key: str) -> dict[str, dict[str, Any]]:
        """Fold an append-only event log into its latest state per key."""
        state: dict[str, dict[str, Any]] = {}
        for rec in self.read(entity):
            state[str(rec.get(key))] = rec
        return state

    # ---------- derived ----------

    def materialize(self, entity: str) -> Path:
        """Rewrite data/tables/<entity>.csv from the JSONL source of truth."""
        records = list(self.read(entity))
        out = self.tables_root / f"{entity}.csv"
        columns: list[str] = []
        for rec in records:
            for k in rec:
                if k not in columns:
                    columns.append(k)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for rec in records:
                writer.writerow({k: _flat(rec.get(k)) for k in columns})
        return out

    def materialize_all(self) -> list[Path]:
        return [self.materialize(e) for e in ALL_ENTITIES if self.path(e).exists()]


def _flat(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value
