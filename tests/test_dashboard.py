"""Dashboard smoke tests: run app/dashboard.py headlessly and check it renders.

    python -m unittest tests.test_dashboard              # sample data, no database
    RUN_LIVE=1 python -m unittest tests.test_dashboard   # also reads the real Supabase
"""

import os
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

LIVE = os.environ.get("RUN_LIVE") == "1"
DASHBOARD = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def run_dashboard(source: str) -> AppTest:
    app = AppTest.from_file(DASHBOARD, default_timeout=60).run()
    if source != app.sidebar.selectbox[0].value:
        app.sidebar.selectbox[0].set_value(source).run()
    return app


def metrics(app: AppTest) -> dict:
    return {m.label: m.value for m in app.metric}


class DashboardTests(unittest.TestCase):
    def test_sample_data_renders(self):
        app = run_dashboard("Sample data")
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        self.assertIn("Transactions", metrics(app))
        self.assertGreater(int(metrics(app)["Transactions"]), 0)

    @unittest.skipUnless(LIVE, "set RUN_LIVE=1 to read the real Supabase project")
    def test_live_database_renders(self):
        app = run_dashboard("Live database")
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        self.assertEqual(len(app.error), 0, [e.value for e in app.error])
        self.assertIn("Transactions", metrics(app))


if __name__ == "__main__":
    unittest.main()
