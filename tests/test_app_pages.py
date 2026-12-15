"""Smoke tests: every page renders without exceptions or error boxes."""

import ast
import numpy as np
import pandas as pd
from pathlib import Path
import os
import tempfile
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_DIR / "app.py"
EXPECTED_PAGES = [
    "System Overview",
    "Individual Assessment",
    "Batch CSV Analysis",
    "About the Model",
    "RUL Estimation",
    "Fleet Health",
    "About and Limitations",
]
GLOSSARY_LABEL = "New to this? What the terms mean"


class PageSmokeTests(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self._old_db = os.environ.get("MACHINEGUARD_HISTORY_DB")
        os.environ["MACHINEGUARD_HISTORY_DB"] = str(
            Path(self._temp_dir.name) / "history.sqlite3"
        )

    def tearDown(self):
        if self._old_db is None:
            os.environ.pop("MACHINEGUARD_HISTORY_DB", None)
        else:
            os.environ["MACHINEGUARD_HISTORY_DB"] = self._old_db
        self._temp_dir.cleanup()

    def open_page(self, page):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.sidebar.radio[0].set_value(page).run()
        return app

    def test_navigation_lists_every_page(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        self.assertEqual(list(app.sidebar.radio[0].options), EXPECTED_PAGES)

    def test_every_page_renders_cleanly(self):
        for page in EXPECTED_PAGES:
            with self.subTest(page=page):
                app = self.open_page(page)
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)

    def test_glossary_is_available_where_rul_terms_appear(self):
        for page in ("RUL Estimation", "Fleet Health", "About and Limitations"):
            with self.subTest(page=page):
                app = self.open_page(page)
                self.assertIn(GLOSSARY_LABEL, [e.label for e in app.expander])

    def test_fleet_priority_filters_do_not_break_the_page(self):
        app = self.open_page("Fleet Health")
        for choice in ("Critical", "High", "Monitor", "All"):
            with self.subTest(choice=choice):
                picker = [s for s in app.selectbox if s.label == "Filter by priority"][0]
                picker.set_value(choice).run()
                self.assertEqual(len(app.exception), 0)

    def test_about_page_states_limitations(self):
        app = self.open_page("About and Limitations")
        text = " ".join(m.value for m in app.markdown)
        self.assertIn("simulated", text)
        self.assertIn("predict when a real machine will fail", text)

    def test_rul_distribution_bins_are_unique_for_constant_and_narrow_values(self):
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        namespace = {"np": np, "pd": pd}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "build_rul_distribution":
                exec(compile(ast.Module([node], []), "app_fn", "exec"), namespace)
                break
        build_dist = namespace["build_rul_distribution"]

        constant_df = build_dist([125.0, 125.0, 125.0])
        self.assertEqual(len(constant_df), 1)
        self.assertEqual(int(constant_df["Engine count"].sum()), 3)

        narrow_df = build_dist([50.1, 50.2, 50.3, 50.4, 50.5])
        labels = narrow_df["RUL range (cycles)"].tolist()
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(int(narrow_df["Engine count"].sum()), 5)

    def test_oversized_engine_id_and_duplicate_rul_columns_are_rejected(self):
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        namespace = {"np": np, "pd": pd}
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "RUL_COLUMNS" for t in node.targets
            ):
                exec(compile(ast.Module([node], []), "app_const", "exec"), namespace)
            elif isinstance(node, ast.FunctionDef) and node.name == "validate_rul_telemetry":
                exec(compile(ast.Module([node], []), "app_fn", "exec"), namespace)
        validate_rul = namespace["validate_rul_telemetry"]
        cols = namespace["RUL_COLUMNS"]

        dup_frame = pd.DataFrame(
            [[1] + [1] + [0.1, 0.2, 100.0] + [500.0] * 21 + [500.0]],
            columns=cols + ["sensor_1"],
        )
        telemetry, error = validate_rul(dup_frame)
        self.assertIsNone(telemetry)
        self.assertIn("Duplicate required columns", error)

        big_frame = pd.DataFrame(
            [[1e20, 1, 0.1, 0.2, 100.0] + [500.0] * 21],
            columns=cols,
        )
        telemetry, error = validate_rul(big_frame)
        self.assertIsNone(telemetry)
        self.assertIn("too large", error)


if __name__ == "__main__":
    unittest.main()
