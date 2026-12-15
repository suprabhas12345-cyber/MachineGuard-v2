"""Streamlit regression tests for historical FD001 predicted-RUL traces."""

from pathlib import Path
import os
import tempfile
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_DIR / "app.py"
TELEMETRY_COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{number}" for number in range(1, 22)]


def make_telemetry(cycles, unit_number=701):
    """Create simple valid telemetry rows for a single engine."""
    rows = []
    for cycle in cycles:
        row = {
            "unit_number": unit_number,
            "time_in_cycles": cycle,
            "op_setting_1": 0.1,
            "op_setting_2": 0.2,
            "op_setting_3": 100.0,
        }
        row.update(
            {
                f"sensor_{number}": 500.0 + number + cycle
                for number in range(1, 22)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=TELEMETRY_COLUMNS)


class RulHistoryAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._history_test_directory = tempfile.TemporaryDirectory()
        cls._original_history_database = os.environ.get(
            "MACHINEGUARD_HISTORY_DB"
        )
        os.environ["MACHINEGUARD_HISTORY_DB"] = str(
            Path(cls._history_test_directory.name) / "app-test-history.sqlite3"
        )

    @classmethod
    def tearDownClass(cls):
        if cls._original_history_database is None:
            os.environ.pop("MACHINEGUARD_HISTORY_DB", None)
        else:
            os.environ["MACHINEGUARD_HISTORY_DB"] = cls._original_history_database
        cls._history_test_directory.cleanup()

    def setUp(self):
        self.app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
        self.assertFalse(
            self.app.exception,
            [exception.message for exception in self.app.exception],
        )
        self.app.sidebar.radio[0].set_value("Fleet Health")
        self.app.run(timeout=30)
        self.assertFalse(
            self.app.exception,
            [exception.message for exception in self.app.exception],
        )
        next(
            radio
            for radio in self.app.radio
            if radio.label == "Fleet telemetry source"
        ).set_value("Upload telemetry CSV")
        self.app.run(timeout=30)

    def rerun(self):
        self.app.run(timeout=30)
        self.assertFalse(
            self.app.exception,
            [exception.message for exception in self.app.exception],
        )

    def upload(self, data, filename="telemetry.csv"):
        self.app.file_uploader[0].set_value(
            (filename, data.to_csv(index=False).encode("utf-8"), "text/csv")
        )
        self.rerun()

    def test_unsorted_multi_cycle_history_renders_sorted_trace(self):
        self.upload(make_telemetry([8, 2, 5]))

        self.assertTrue(
            any(item.value == "Historical predicted-RUL trace" for item in self.app.subheader)
        )
        self.assertTrue(
            any(
                item.label == "Latest observed cycle" and item.value == "8"
                for item in self.app.metric
            )
        )
        self.assertEqual(len(self.app.get("vega_lite_chart")), 4)
        self.assertTrue(
            any("independent single-row prediction" in item.value for item in self.app.info)
        )
        self.assertTrue(
            any("capped at 125 cycles" in item.value for item in self.app.warning)
        )

    def test_single_observation_engine_renders_trace(self):
        self.upload(make_telemetry([4]))

        self.assertTrue(
            any(
                item.label == "Latest observed cycle" and item.value == "4"
                for item in self.app.metric
            )
        )
        self.assertTrue(
            any(item.value == "Historical predicted-RUL trace" for item in self.app.subheader)
        )
        self.assertEqual(len(self.app.get("vega_lite_chart")), 4)

    def test_missing_cycle_column_is_rejected(self):
        data = make_telemetry([1, 2]).drop(columns=["time_in_cycles"])
        self.upload(data)

        self.assertTrue(
            any("Missing required columns" in item.value for item in self.app.error)
        )

    def test_missing_cycle_value_is_rejected(self):
        data = make_telemetry([1, 2])
        data["time_in_cycles"] = data["time_in_cycles"].astype(float)
        data.loc[1, "time_in_cycles"] = float("nan")
        self.upload(data)

        self.assertTrue(
            any("Missing or non-numeric values" in item.value for item in self.app.error)
        )

    def test_duplicate_engine_cycle_is_rejected(self):
        data = make_telemetry([1, 2])
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        self.upload(data)

        self.assertTrue(
            any("Duplicate engine-cycle rows" in item.value for item in self.app.error)
        )

    def test_invalid_cycle_is_rejected(self):
        data = make_telemetry([1, 2])
        data["time_in_cycles"] = data["time_in_cycles"].astype(float)
        data.loc[1, "time_in_cycles"] = 1.5
        self.upload(data)

        self.assertTrue(
            any("whole numbers" in item.value for item in self.app.error)
        )

    def test_empty_history_is_rejected_before_engine_selection(self):
        self.app.file_uploader[0].set_value(
            ("empty.csv", b"", "text/csv")
        )
        self.rerun()

        self.assertTrue(
            any("uploaded CSV is empty" in item.value for item in self.app.error)
        )

    def test_builtin_fleet_and_existing_classifier_pages_still_render(self):
        self.app.sidebar.radio[0].set_value("Fleet Health")
        self.rerun()
        next(
            radio
            for radio in self.app.radio
            if radio.label == "Fleet telemetry source"
        ).set_value("Built-in FD001 demonstration")
        self.rerun()
        self.assertEqual(self.app.metric[0].value, "100")
        self.assertEqual(len(self.app.download_button), 2)

        self.app.sidebar.radio[0].set_value("Individual Assessment")
        self.rerun()
        self.app.button[0].click()
        self.rerun()
        self.assertTrue(
            any(item.value == "Assessment Result" for item in self.app.subheader)
        )

        self.app.sidebar.radio[0].set_value("About the Model")
        self.rerun()
        self.assertTrue(
            any(item.label == "Average Precision" for item in self.app.metric)
        )

        self.app.sidebar.radio[0].set_value("Batch CSV Analysis")
        self.rerun()
        classifier_data = pd.DataFrame(
            [
                {
                    "Type": "L",
                    "Air temperature [K]": 300.0,
                    "Process temperature [K]": 310.0,
                    "Rotational speed [rpm]": 1500.0,
                    "Torque [Nm]": 40.0,
                    "Tool wear [min]": 100.0,
                }
            ]
        )
        self.app.file_uploader[0].set_value(
            (
                "ai4i.csv",
                classifier_data.to_csv(index=False).encode("utf-8"),
                "text/csv",
            )
        )
        self.rerun()
        self.assertTrue(any(item.label == "Records" for item in self.app.metric))

        self.app.sidebar.radio[0].set_value("RUL Estimation")
        self.rerun()
        self.assertTrue(
            any(
                item.label == "Predicted remaining useful life"
                for item in self.app.metric
            )
        )


if __name__ == "__main__":
    unittest.main()
