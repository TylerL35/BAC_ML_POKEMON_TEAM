"""Store contract: append-only, idempotent, derived CSV."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml_scraper.store import Store


class StoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = Store(root / "silver", data_root=root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_append_is_idempotent_on_dedupe_key(self) -> None:
        rows = [{"card_id": "sv01-253", "name": "Miraidon ex"}]
        added, skipped = self.store.append("cards", rows)
        self.assertEqual((added, skipped), (1, 0))

        added, skipped = self.store.append("cards", rows)
        self.assertEqual((added, skipped), (0, 1), "re-appending must skip")
        self.assertEqual(self.store.count("cards"), 1)

    def test_composite_dedupe_key(self) -> None:
        self.store.append("item_specifics", [{"item_id": "1", "name": "Game", "value": "Pokemon"}])
        added, skipped = self.store.append(
            "item_specifics", [{"item_id": "1", "name": "Game", "value": "Pokemon TCG"}]
        )
        # same key -> skipped, even though the value changed: sources are immutable
        self.assertEqual((added, skipped), (0, 1))

    def test_event_entities_never_dedupe(self) -> None:
        self.store.append("api_calls", [{"call_id": "a", "ts": "2026-10-23T00:00:00+00:00"}])
        self.store.append("api_calls", [{"call_id": "a", "ts": "2026-10-23T00:00:01+00:00"}])
        self.assertEqual(self.store.count("api_calls"), 2)

    def test_latest_folds_event_log(self) -> None:
        self.store.append("jobs", [{"job_id": "j1", "state": "queued"}])
        self.store.append("jobs", [{"job_id": "j1", "state": "running"}])
        store = Store(self.store.root, data_root=self.store.root.parent)
        self.assertEqual(store.latest("jobs", "job_id")["j1"]["state"], "running")

    def test_materialize_writes_csv_with_flattened_nested_values(self) -> None:
        self.store.append("cards", [{"card_id": "c1", "name": "X", "extra": {"a": 1}}])
        path = self.store.materialize("cards")
        text = path.read_text()
        self.assertIn("card_id", text.splitlines()[0])
        self.assertIn('"{""a"": 1}"', text)


if __name__ == "__main__":
    unittest.main()
