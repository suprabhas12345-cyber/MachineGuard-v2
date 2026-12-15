"""Coverage tests for valid and edge-case classifier inputs."""

import ast
import itertools
import json
import math
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_DIR / "app.py"
MODEL_PATH = PROJECT_DIR / "models" / "machineguard_pipeline.joblib"
CONFIG_PATH = PROJECT_DIR / "models" / "model_config.json"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def load_app_functions():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    namespace = {
        "pd": pd,
        "math": math,
        "np": np,
        "EXPECTED_FEATURES": FEATURES,
    }
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", "") in ("NUMERIC_FEATURES", "PHYSICAL_MINIMUMS")
            for target in node.targets
        ):
            exec(compile(ast.Module([node], []), "app_constants", "exec"), namespace)
        if isinstance(node, ast.FunctionDef) and node.name in (
            "validate_machine_data",
            "assess_machine",
        ):
            exec(compile(ast.Module([node], []), "app_functions", "exec"), namespace)
    return namespace["validate_machine_data"], namespace["assess_machine"]


class CombinationCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        validate, assess = load_app_functions()
        cls.validate = staticmethod(validate)
        cls.assess = staticmethod(assess)
        cls.model = joblib.load(MODEL_PATH)
        cls.threshold = float(json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["threshold"])

    def test_50_valid_individual_combinations(self):
        types = ("L", "M", "H")
        air_temperatures = (296.0, 298.5, 301.0, 303.5)
        process_temperatures = (306.0, 308.5, 311.0, 313.5)
        speeds = (1200.0, 1500.0, 1800.0, 2200.0, 2800.0)
        torques = (12.0, 24.0, 40.0, 55.0, 70.0)
        wear = (0.0, 45.0, 100.0, 180.0, 250.0)

        combinations = list(itertools.product(
            types,
            air_temperatures,
            process_temperatures,
            speeds,
            torques,
            wear,
        ))
        combinations = combinations[::max(1, len(combinations) // 50)][:50]

        rows = [
            {
                "Type": machine_type,
                "Air temperature [K]": air,
                "Process temperature [K]": process,
                "Rotational speed [rpm]": speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear_value,
            }
            for machine_type, air, process, speed, torque, wear_value in combinations
        ]

        frame, error = self.validate(pd.DataFrame(rows), FEATURES)
        self.assertIsNone(error)
        scores, predictions = self.assess(self.model, self.threshold, frame)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertEqual(len(scores), 50)

    def test_repeated_identical_input_is_consistent(self):
        row = pd.DataFrame([{
            "Type": "M",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 100.0,
        }])
        first_scores, first_predictions = self.assess(self.model, self.threshold, row)
        second_scores, second_predictions = self.assess(self.model, self.threshold, row)
        np.testing.assert_array_equal(first_scores, second_scores)
        np.testing.assert_array_equal(first_predictions, second_predictions)

    def test_missing_nan_infinite_and_negative_inputs_are_rejected(self):
        base = {
            "Type": "L",
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 100.0,
        }
        cases = (
            ("missing", dict(base, **{"Torque [Nm]": None})),
            ("nan", dict(base, **{"Air temperature [K]": np.nan})),
            ("infinity", dict(base, **{"Rotational speed [rpm]": np.inf})),
            ("negative", dict(base, **{"Tool wear [min]": -1.0})),
            ("zero speed", dict(base, **{"Rotational speed [rpm]": 0.0})),
        )
        for name, row in cases:
            with self.subTest(name=name):
                frame, error = self.validate(pd.DataFrame([row]), FEATURES)
                self.assertIsNone(frame)
                self.assertIsInstance(error, str)
                self.assertTrue(error)

    def test_threshold_classification_is_a_strict_score_comparison(self):
        row = pd.DataFrame([{
            "Type": "H",
            "Air temperature [K]": 301.0,
            "Process temperature [K]": 311.0,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 45.0,
            "Tool wear [min]": 150.0,
        }])
        scores, predictions = self.assess(self.model, self.threshold, row)
        expected = (scores >= self.threshold).astype(int)
        np.testing.assert_array_equal(predictions, expected)


if __name__ == "__main__":
    unittest.main()
