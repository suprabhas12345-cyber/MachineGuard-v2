"""Small, dependency-light helpers for capped-RUL split conformal intervals."""

import math

import numpy as np
from sklearn.model_selection import train_test_split


def partition_engine_ids(engine_ids, random_seed=42, calibration_seed=2027):
    """Return disjoint fit, model-selection, and calibration engine IDs (60/20/20 for FD001)."""
    ids = list(engine_ids)
    if len(ids) < 5 or len(set(ids)) != len(ids):
        raise ValueError("At least five unique engine IDs are required.")
    fit_and_calibration, validation = train_test_split(
        ids, test_size=0.2, random_state=random_seed
    )
    fit, calibration = train_test_split(
        fit_and_calibration, test_size=0.25, random_state=calibration_seed
    )
    groups = tuple(sorted(group) for group in (fit, validation, calibration))
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Engine roles must be disjoint.")
    return groups


def conformal_radius(absolute_residuals, alpha=0.1, upper_bound=125.0):
    """Finite-sample split-conformal quantile; fallback to full range if rank exceeds n."""
    scores = np.asarray(absolute_residuals, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Calibration residuals must be a non-empty finite vector.")
    if (scores < 0).any() or not math.isfinite(float(alpha)) or not 0 < alpha < 1:
        raise ValueError("Residuals must be non-negative and alpha must be in (0, 1).")
    if not math.isfinite(float(upper_bound)) or upper_bound <= 0:
        raise ValueError("upper_bound must be a positive finite number.")
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        return {"radius": float(upper_bound), "rank": rank, "sample_count": len(scores),
                "alpha": float(alpha), "full_range_fallback": True}
    radius = float(np.sort(scores)[rank - 1])
    return {"radius": radius, "rank": rank, "sample_count": len(scores),
            "alpha": float(alpha), "full_range_fallback": False}


def bounded_intervals(predictions, radius, lower_bound=0.0, upper_bound=125.0):
    """Clip point estimates and symmetric intervals to the supported RUL range."""
    values = np.asarray(predictions, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Predictions must be a finite one-dimensional vector.")
    if not math.isfinite(float(radius)) or radius < 0:
        raise ValueError("radius must be finite and non-negative.")
    if not math.isfinite(float(lower_bound)) or not math.isfinite(float(upper_bound)) or lower_bound >= upper_bound:
        raise ValueError("Interval bounds must be finite and increasing.")
    points = np.clip(values, lower_bound, upper_bound)
    lows = np.maximum(lower_bound, points - radius)
    highs = np.minimum(upper_bound, points + radius)
    return points, lows, highs


def interval_metrics(actual, lower, upper, target_cap=125.0):
    """Measure bounded-target and uncapped-target coverage, plus mean interval width."""
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if actual.ndim != 1 or not len(actual) or lower.shape != actual.shape or upper.shape != actual.shape:
        raise ValueError("Actual values and interval bounds must be non-empty aligned vectors.")
    if not all(np.isfinite(values).all() for values in (actual, lower, upper)):
        raise ValueError("Interval metric inputs must be finite.")
    if (actual < 0).any() or (lower < 0).any() or (upper > target_cap).any() or (lower > upper).any():
        raise ValueError("Actual RUL and interval bounds are outside the valid range.")
    covered_uncapped = (actual >= lower) & (actual <= upper)
    capped_actual = np.minimum(actual, target_cap)
    covered_capped = (capped_actual >= lower) & (capped_actual <= upper)
    return {
        "sample_count": int(len(actual)),
        "empirical_coverage_capped_target": float(np.mean(covered_capped)),
        "empirical_coverage_uncapped_target": float(np.mean(covered_uncapped)),
        "average_interval_width_cycles": float(np.mean(upper - lower)),
    }
