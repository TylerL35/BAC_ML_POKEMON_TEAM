"""Budget accounting: the ledger must be the single source of quota truth."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml_scraper.ops import Budget, Limit
from ml_scraper.store import Store


class BudgetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "silver", data_root=Path(self.tmp.name))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_charges_accumulate(self) -> None:
        b = Budget(self.store, "soldcomps", Limit(per_period=3, period="month"))
        self.assertEqual(b.remaining, 3)
        b.charge("/v1/scrape")
        b.charge("/v1/scrape")
        self.assertEqual(b.remaining, 1)
        self.assertTrue(b.can_afford(1))
        self.assertFalse(b.can_afford(2))

    def test_charges_are_scoped_per_adapter(self) -> None:
        a = Budget(self.store, "soldcomps", Limit(per_period=3, period="month"))
        c = Budget(self.store, "other", Limit(per_period=3, period="month"))
        a.charge("/v1/scrape")
        self.assertEqual(c.used(), 0)

    def test_unmetered_adapters_always_afford(self) -> None:
        b = Budget(self.store, "tcgdex", Limit(per_period=None))
        for _ in range(50):
            b.charge("/cards/{id}")
        self.assertIsNone(b.remaining)
        self.assertTrue(b.can_afford(10_000))

    def test_exhausted_budget_blocks(self) -> None:
        b = Budget(self.store, "soldcomps", Limit(per_period=1, period="month"))
        b.charge("/v1/scrape")
        self.assertFalse(b.can_afford())


if __name__ == "__main__":
    unittest.main()
