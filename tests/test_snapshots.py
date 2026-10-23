"""Snapshot logic: price history must survive the append-only listings dedupe.

`listings` dedupes on item_id, so a second sweep over the same card adds nothing — a
price move would vanish. `snapshots` is keyed (item_id, seen_at, sweep_id) so every sweep
appends, which is what makes stage 8 (price history / backtesting) possible at all.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml_scraper.store import Store


class SnapshotDedupeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "silver", data_root=Path(self.tmp.name))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_listings_dedupe_would_swallow_price_changes(self) -> None:
        listing = {"item_id": "i1", "price": 10.0}
        self.store.append("listings", [listing])
        added, skipped = self.store.append("listings", [{"item_id": "i1", "price": 25.0}])
        self.assertEqual((added, skipped), (0, 1), "listings must not overwrite")

    def test_snapshots_append_across_sweeps(self) -> None:
        # same item, three sweeps, prices moving
        sweeps = [
            {"item_id": "i1", "seen_at": "2026-10-20T00:00:00+00:00", "sweep_id": "s1", "price": 10.0},
            {"item_id": "i1", "seen_at": "2026-10-21T00:00:00+00:00", "sweep_id": "s2", "price": 12.0},
            {"item_id": "i1", "seen_at": "2026-10-22T00:00:00+00:00", "sweep_id": "s3", "price": 9.0},
        ]
        for row in sweeps:
            added, _ = self.store.append("snapshots", [row])
            self.assertEqual(added, 1)
        self.assertEqual(self.store.count("snapshots", item_id="i1"), 3)

    def test_same_sweep_does_not_duplicate(self) -> None:
        row = {"item_id": "i1", "seen_at": "2026-10-20T00:00:00+00:00", "sweep_id": "s1", "price": 10.0}
        self.store.append("snapshots", [row])
        added, skipped = self.store.append("snapshots", [row])
        self.assertEqual((added, skipped), (0, 1), "retrying one sweep must be safe")


if __name__ == "__main__":
    unittest.main()
