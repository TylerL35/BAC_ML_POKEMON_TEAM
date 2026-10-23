"""GUI smoke test — every screen must render without an exception.

Runs under the GUI interpreter (Streamlit has no Python 3.15 wheels):

    make test-gui

Skipped automatically in the stdlib-only test run.
"""

from __future__ import annotations

import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest

    HAVE_STREAMLIT = True
except Exception:  # noqa: BLE001
    HAVE_STREAMLIT = False

APP = Path(__file__).resolve().parents[1] / "app.py"
SCREENS = ["Sources", "Target cards", "Job builder", "Run monitor", "Data browser"]


@unittest.skipUnless(HAVE_STREAMLIT, "streamlit not installed (run `make setup-gui`)")
class GuiSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.at = AppTest.from_file(str(APP), default_timeout=90)
        self.at.run()

    def test_app_boots(self) -> None:
        self.assertEqual(len(self.at.exception), 0, [e.value for e in self.at.exception])
        self.assertIn(self.at.sidebar.radio[0].value, SCREENS)

    def test_every_screen_renders(self) -> None:
        for screen in SCREENS:
            with self.subTest(screen=screen):
                self.at.sidebar.radio[0].set_value(screen).run()
                self.assertEqual(len(self.at.exception), 0, f"{screen}: {[e.value for e in self.at.exception]}")
                self.assertEqual([h.value for h in self.at.header], [screen])

    def test_no_delete_controls(self) -> None:
        """'Nothing deletes data' is a design rule, so it gets a test."""
        for screen in SCREENS:
            self.at.sidebar.radio[0].set_value(screen).run()
            labels = [b.label.lower() for b in self.at.button]
            self.assertFalse([lbl for lbl in labels if "delete" in lbl or "remove" in lbl], screen)

    def test_job_builder_reports_estimate_and_budget(self) -> None:
        self.at.sidebar.radio[0].set_value("Job builder").run()
        labels = [m.label for m in self.at.metric]
        self.assertIn("estimated calls", labels)
        self.assertIn("remaining budget", labels)
        self.assertIn("preflight", labels)


if __name__ == "__main__":
    unittest.main()
