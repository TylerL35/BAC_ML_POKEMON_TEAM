"""Grade extraction: `condition` is primary, title is the cross-check.

Domain rules being locked in here:
  * "Graded - PSA 10"            -> psa_10
  * "Graded - Other 10" + title  -> uses the title's grader, keeps condition's grade
  * "New (Other)"                -> raw
  * "PSA 10 candidate" on a raw  -> raw, never psa_10
"""

from __future__ import annotations

import unittest

from ml_scraper.adapters.soldcomps import build_keyword, normalise_shipping, parse_grade


class ParseGradeTest(unittest.TestCase):
    def test_psa_10_from_condition(self) -> None:
        g = parse_grade("Graded - PSA 10", "2023 Pokemon Miraidon ex 253/198")
        self.assertEqual(g["grader"], "PSA")
        self.assertEqual(g["grade"], 10.0)
        self.assertEqual(g["grade_bucket"], "psa_10")
        self.assertEqual(g["grade_source"], "condition")

    def test_psa_9_from_condition(self) -> None:
        self.assertEqual(parse_grade("Graded - PSA 9", None)["grade_bucket"], "psa_9")

    def test_other_grader_resolved_from_title(self) -> None:
        g = parse_grade("Graded - Other 10", "Miraidon ex 253/198 CGC 10 Gem Mint")
        self.assertEqual(g["grader"], "CGC")
        self.assertEqual(g["grade"], 10.0)
        self.assertEqual(g["grade_bucket"], "cgc_other")

    def test_raw_listing(self) -> None:
        g = parse_grade("New (Other)", "Miraidon ex 253/198 NM")
        self.assertIsNone(g["grade"])
        self.assertEqual(g["grade_bucket"], "raw")

    def test_candidate_is_not_graded(self) -> None:
        g = parse_grade("Used", "Miraidon ex 253/198 PSA 10 candidate!")
        self.assertIsNone(g["grade"], "a raw card described as a grading candidate is still raw")
        self.assertEqual(g["grade_bucket"], "raw")

    def test_title_only_fallback(self) -> None:
        g = parse_grade(None, "Koraidon ex 254/198 BGS 9.5")
        self.assertEqual(g["grader"], "BGS")
        self.assertEqual(g["grade"], 9.5)
        self.assertEqual(g["grade_source"], "title")

    def test_no_information(self) -> None:
        self.assertEqual(parse_grade(None, None)["grade_bucket"], "unknown")

    def test_disagreement_is_flagged(self) -> None:
        g = parse_grade("Graded - PSA 10", "Miraidon ex PSA 9")
        self.assertTrue(g.get("grade_disagrees"), "condition/title mismatch must be visible")


class HelpersTest(unittest.TestCase):
    def test_build_keyword_strips_leading_zeros(self) -> None:
        self.assertEqual(build_keyword({"name": "Miraidon ex", "local_id": "253"}), "Miraidon ex 253")
        self.assertEqual(build_keyword({"name": "Nest Ball", "local_id": "055"}), "Nest Ball 55")

    def test_normalise_shipping_parses_item_shape(self) -> None:
        self.assertEqual(normalise_shipping("US $9.99"), "9.99")
        self.assertEqual(normalise_shipping("6.42"), "6.42")
        self.assertEqual(normalise_shipping(4), "4")
        self.assertIsNone(normalise_shipping(None))


if __name__ == "__main__":
    unittest.main()
