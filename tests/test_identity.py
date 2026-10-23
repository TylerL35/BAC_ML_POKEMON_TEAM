"""Title-number identity check.

This is the stand-in for FAISS/DINOv2 identity matching (masterplan stage 5, deferred).
eBay keyword search is loose: searching `Miraidon ex 253` also returns the much pricier
SIR `244/198`, which would corrupt price stats if unflagged. We flag, never delete.
"""

from __future__ import annotations

import unittest

from ml_scraper.adapters.soldcomps import match_confidence, title_number


class TitleNumberTest(unittest.TestCase):
    def test_extracts_common_formats(self) -> None:
        cases = {
            "Miraidon ex 253/198 gold": ("253", "198"),
            "Basic Fighting Energy [258/198] NM": ("258", "198"),
            "2023 Pokemon Miraidon ex Secret Rare #244/198": ("244", "198"),
            "Koraidon ex 073/217": ("73", "217"),
        }
        for title, expected in cases.items():
            self.assertEqual(title_number(title), expected, title)

    def test_returns_none_when_absent(self) -> None:
        self.assertIsNone(title_number("Miraidon ex gold secret rare"))
        self.assertIsNone(title_number(None))

    def test_does_not_match_bare_fractions_like_prices(self) -> None:
        # "1/2" style text must not be read as a collector number
        self.assertIsNone(title_number("Miraidon ex 1/2 off sale"))


class MatchConfidenceTest(unittest.TestCase):
    def conf(self, local_id: str, title: str) -> str:
        return match_confidence({"local_id": local_id}, title)["match_confidence"]

    def test_matching_number_is_high(self) -> None:
        self.assertEqual(self.conf("253", "Miraidon ex 253/198 gold"), "high")
        self.assertEqual(self.conf("255", "Nest Ball 255/198 Hyper Rare"), "high")
        self.assertEqual(self.conf("258", "Basic Fighting Energy [258/198] NM"), "high")

    def test_leading_zero_on_target_is_normalised(self) -> None:
        self.assertEqual(self.conf("255", "Nest Ball 255/198"), "high")

    def test_other_number_is_mismatch(self) -> None:
        self.assertEqual(self.conf("253", "MIRAIDON EX 244/198 SIR"), "mismatch")
        self.assertEqual(self.conf("253", "2023 Pokemon Miraidon ex Secret Rare #244/198"), "mismatch")

    def test_absent_number_is_flagged_not_dropped(self) -> None:
        self.assertEqual(self.conf("253", "Miraidon ex gold secret rare"), "no_number")

    def test_none_card_is_safe(self) -> None:
        self.assertEqual(match_confidence(None, "Miraidon ex 253/198")["match_confidence"], "unknown")


if __name__ == "__main__":
    unittest.main()
