"""Tests for engine-disjoint calibration and bounded RUL intervals."""

import unittest

import numpy as np

from rul_uncertainty import bounded_intervals, conformal_radius, interval_metrics, partition_engine_ids


class RulUncertaintyTests(unittest.TestCase):
    def test_engine_roles_are_disjoint_deterministic_and_expected_size(self):
        first = partition_engine_ids(list(range(1, 101)))
        second = partition_engine_ids(list(range(1, 101)))
        self.assertEqual(first, second)
        fit, validation, calibration = map(set, first)
        self.assertEqual((len(fit), len(validation), len(calibration)), (60, 20, 20))
        self.assertFalse(fit & validation)
        self.assertFalse(fit & calibration)
        self.assertFalse(validation & calibration)

    def test_conformal_finite_sample_rank_and_radius(self):
        result = conformal_radius(np.arange(1, 21), alpha=0.1, upper_bound=125)
        self.assertEqual(result["rank"], 19)
        self.assertEqual(result["radius"], 19.0)
        self.assertFalse(result["full_range_fallback"])

    def test_small_calibration_sample_falls_back_to_supported_full_range(self):
        result = conformal_radius([2.0], alpha=0.1, upper_bound=125)
        self.assertEqual(result["radius"], 125.0)
        self.assertTrue(result["full_range_fallback"])
        self.assertEqual(result["rank"], 2)

    def test_invalid_calibration_inputs_rejected(self):
        for scores, alpha in (([], 0.1), ([np.nan], 0.1), ([-1], 0.1), ([1], 1.0)):
            with self.subTest(scores=scores, alpha=alpha), self.assertRaises(ValueError):
                conformal_radius(scores, alpha=alpha)

    def test_intervals_and_points_are_clipped_to_target_support(self):
        points, lower, upper = bounded_intervals([-8, 10, 140], 20, 0, 125)
        np.testing.assert_allclose(points, [0, 10, 125])
        np.testing.assert_allclose(lower, [0, 0, 105])
        np.testing.assert_allclose(upper, [20, 30, 125])

    def test_invalid_predictions_and_radius_rejected(self):
        with self.assertRaises(ValueError):
            bounded_intervals([np.inf], 2)
        with self.assertRaises(ValueError):
            bounded_intervals([2], -1)

    def test_interval_metrics_report_capped_uncapped_coverage_and_width(self):
        result = interval_metrics([3, 130], [0, 110], [5, 125])
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["empirical_coverage_capped_target"], 1.0)
        self.assertEqual(result["empirical_coverage_uncapped_target"], 0.5)
        self.assertEqual(result["average_interval_width_cycles"], 10.0)

    def test_interval_metrics_reject_misaligned_or_invalid_bounds(self):
        with self.assertRaises(ValueError):
            interval_metrics([1, 2], [0], [3])
        with self.assertRaises(ValueError):
            interval_metrics([1], [4], [3])


if __name__ == "__main__":
    unittest.main()
