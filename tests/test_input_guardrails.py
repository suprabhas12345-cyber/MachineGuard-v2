"""Regression tests for classifier input guardrails on the Individual Assessment page."""

from pathlib import Path
import os
import tempfile
import unittest

import ast
import math

import pandas as pd
from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_DIR / "app.py"

EXPECTED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def load_app_function(name):
    """Pull one plain function out of app.py without running the Streamlit page."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    namespace = {"pd": pd, "math": math, "EXPECTED_FEATURES": EXPECTED_FEATURES}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") in ("NUMERIC_FEATURES", "PHYSICAL_MINIMUMS")
            for t in node.targets
        ):
            exec(compile(ast.Module([node], []), "app_constants", "exec"), namespace)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module([node], []), "app_function", "exec"), namespace)
            return namespace[name]
    raise AssertionError(f"{name} not found in app.py")


# Index of each number_input on the Individual Assessment page.
AIR, PROCESS, SPEED, TORQUE, WEAR = range(5)


class InputGuardrailTests(unittest.TestCase):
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

    def assess(self, index=None, value=None):
        """Open the page, optionally change one input, and click Assess Machine."""
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.sidebar.radio[0].set_value("Individual Assessment").run()
        if index is not None:
            app.number_input[index].set_value(value)
        [b for b in app.button if b.label == "Assess Machine"][0].click().run()
        return app

    def test_typical_values_have_no_range_warning(self):
        app = self.assess()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 1)
        self.assertFalse([w for w in app.warning if "outside the range" in w.value])

    def test_negative_speed_is_rejected(self):
        app = self.assess(SPEED, -500.0)
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("Rotational speed" in e.value for e in app.error))

    def test_zero_speed_is_rejected(self):
        app = self.assess(SPEED, 0.0)
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("Rotational speed" in e.value for e in app.error))

    def test_negative_torque_is_rejected(self):
        app = self.assess(TORQUE, -5.0)
        self.assertEqual(len(app.metric), 0)
        self.assertTrue(any("Torque" in e.value for e in app.error))

    def test_far_out_of_range_value_is_flagged(self):
        app = self.assess(TORQUE, 500.0)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 1)
        self.assertTrue(
            any(
                "outside the range" in w.value and "Torque" in w.value
                for w in app.warning
            )
        )

    def test_lowercase_machine_type_is_accepted(self):
        validate = load_app_function("validate_machine_data")
        features = EXPECTED_FEATURES
        row = {
            "Type": " m ",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 100.0,
        }
        data, error = validate(pd.DataFrame([row]), features)
        self.assertIsNone(error)
        self.assertEqual(data["Type"].iloc[0], "M")

    def test_batch_page_offers_example_template(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.sidebar.radio[0].set_value("Batch CSV Analysis").run()
        self.assertEqual(len(app.exception), 0)
        labels = [b.proto.label for b in app.get("download_button")]
        self.assertIn("Download example CSV template", labels)

    def test_example_template_passes_validation(self):
        validate = load_app_function("validate_machine_data")
        template = load_app_function("sample_batch_template")()
        data, error = validate(template, EXPECTED_FEATURES)
        self.assertIsNone(error)
        self.assertEqual(len(data), 3)

    def test_score_bar_is_shown_after_assessment(self):
        app = self.assess()
        self.assertEqual(len(app.get("progress")), 1)

    def test_duplicate_columns_are_rejected_cleanly(self):
        validate = load_app_function("validate_machine_data")
        frame = pd.DataFrame(
            [["L", 300.0, 310.0, 1500.0, 40.0, 100.0, 45.0]],
            columns=EXPECTED_FEATURES + ["Torque [Nm]"],
        )
        data, error = validate(frame, EXPECTED_FEATURES)
        self.assertIsNone(data)
        self.assertIn("Duplicate required columns", error)

    def test_empty_batch_csv_is_rejected_cleanly(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.sidebar.radio[0].set_value("Batch CSV Analysis").run()
        app.file_uploader[0].set_value(("empty.csv", b"", "text/csv")).run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("uploaded CSV is empty" in e.value for e in app.error))


if __name__ == "__main__":
    unittest.main()
