"""Train and evaluate a capped-RUL regression baseline on NASA C-MAPSS FD001."""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from rul_uncertainty import bounded_intervals, conformal_radius, interval_metrics, partition_engine_ids


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw" / "CMAPSSData"
MODEL_DIR = BASE_DIR / "models"
RANDOM_SEED = 42
VALIDATION_TRUNCATION_SEED = 2026
CALIBRATION_TRUNCATION_SEED = 2028
VALIDATION_TRUNCATION_FRACTION_RANGE = (0.5, 0.9)
RUL_CAP = 125
INTERVAL_ALPHA = 0.1

COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{number}" for number in range(1, 22)]
FEATURE_COLUMNS = COLUMNS[2:]
SPLIT_STRATEGY = "Distinct training engines assigned to 60% fit, 20% model-selection validation, and 20% calibration groups; no engine is shared between roles."
VALIDATION_SAMPLING_METHOD = (
    "For each validation engine, uniformly sample one available observed cycle "
    "whose fraction of that engine's final cycle is within the inclusive "
    "50%-90% range, strictly before its final cycle."
)
NASA_SCORE_DEFINITION = (
    "For error d=prediction-actual: expm1(-d/13) when d<0, otherwise "
    "expm1(d/10); reported NASA score is the sum over test engines "
    "(lower is better)."
)


def read_engine_file(path):
    """Read one headerless FD001 engine file and validate its numeric data."""
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file was not found: {path}")

    try:
        frame = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=COLUMNS,
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not parse FD001 data file {path}: {error}") from error

    if frame.empty:
        raise ValueError(f"FD001 data file is empty: {path}")

    numeric = pd.DataFrame(index=frame.index)
    for column in COLUMNS:
        converted = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & converted.isna()
        if invalid.any():
            examples = frame.loc[invalid, column].head(3).tolist()
            raise ValueError(
                f"Non-numeric values in {path.name}, column {column}: {examples}"
            )
        numeric[column] = converted

    for column in ("unit_number", "time_in_cycles"):
        if numeric[column].isna().any():
            raise ValueError(
                f"{path.name} has missing {column} values; engine grouping "
                "and cycle ordering require these values."
            )
        if (numeric[column] <= 0).any():
            raise ValueError(f"{path.name} contains non-positive {column} values.")
        if not np.equal(numeric[column], np.floor(numeric[column])).all():
            raise ValueError(f"{path.name} contains non-integer {column} values.")

    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(f"{path.name} contains infinite values.")
    if numeric.duplicated(["unit_number", "time_in_cycles"]).any():
        raise ValueError(
            f"{path.name} contains duplicate unit_number/time_in_cycles rows."
        )
    return numeric


def read_test_rul(path):
    """Read the official one-value-per-test-engine RUL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required ground-truth file was not found: {path}")

    try:
        frame = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=["RUL"],
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not parse RUL file {path}: {error}") from error

    if frame.empty:
        raise ValueError(f"RUL ground-truth file is empty: {path}")

    targets = pd.to_numeric(frame["RUL"], errors="coerce")
    if targets.isna().any() or not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name} contains missing or invalid RUL values.")
    if (targets < 0).any():
        raise ValueError(f"{path.name} contains negative RUL values.")
    if not np.equal(targets, np.floor(targets)).all():
        raise ValueError(f"{path.name} contains non-integer RUL values.")
    return targets.astype(int)


def make_regression_pipeline(regressor):
    """Impute missing sensor values using medians learned from fit data only."""
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("regressor", regressor),
        ]
    )


def make_models():
    """Return the baseline and compact forest candidates plus HistGradientBoosting."""
    return {
        "RandomForestRegressor_baseline": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "RandomForestRegressor_compact_100_depth16_leaf2": RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "RandomForestRegressor_compact_75_depth12_leaf4": RandomForestRegressor(
            n_estimators=75,
            max_depth=12,
            min_samples_leaf=4,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "RandomForestRegressor_compact_50_depth10_leaf8": RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            min_samples_leaf=8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=200,
            random_state=RANDOM_SEED,
            early_stopping=False,
        ),
    }


def nasa_score(actual, predicted):
    """Compute the asymmetric NASA score; underestimates use the 13-cycle scale."""
    errors = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    penalties = np.where(errors < 0, np.expm1(-errors / 13.0), np.expm1(errors / 10.0))
    return float(np.sum(penalties))


def package_versions():
    """Return versions of the runtime packages used by this script."""
    packages = {}
    for package in ("numpy", "pandas", "scikit-learn", "joblib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "unknown"
    return {"python": platform.python_version(), **packages}


def main():
    train_data = read_engine_file(DATA_DIR / "train_FD001.txt")
    raw_train_shape = train_data.shape
    fit_ids, validation_ids, calibration_ids = partition_engine_ids(
        sorted(train_data["unit_number"].unique().tolist()), RANDOM_SEED, 2027
    )
    last_cycles = train_data.groupby("unit_number")["time_in_cycles"].transform("max")
    train_data["RUL_capped"] = (last_cycles - train_data["time_in_cycles"]).clip(upper=RUL_CAP)
    minimum_fraction, maximum_fraction = VALIDATION_TRUNCATION_FRACTION_RANGE

    def sample_engines(engine_ids, seed, target_field):
        rng = np.random.default_rng(seed)
        indices, details = [], []
        for engine_id in engine_ids:
            rows = train_data[train_data["unit_number"] == engine_id]
            final_cycle = int(rows["time_in_cycles"].max())
            fraction = rows["time_in_cycles"] / final_cycle
            eligible = rows[(fraction >= minimum_fraction) & (fraction <= maximum_fraction)
                            & (rows["time_in_cycles"] < final_cycle)].sort_values("time_in_cycles")
            if eligible.empty:
                raise ValueError(f"Engine {engine_id} has no eligible pre-terminal sample.")
            index = int(rng.choice(eligible.index.to_numpy()))
            row = train_data.loc[index]
            cycle = int(row["time_in_cycles"])
            rul = final_cycle - cycle
            indices.append(index)
            details.append({"unit_number": int(engine_id), "selected_cycle": cycle,
                            "engine_final_cycle": final_cycle,
                            "truncation_fraction": cycle / final_cycle,
                            target_field: min(rul, RUL_CAP)})
        return (train_data.loc[indices].sort_values("unit_number").reset_index(drop=True), details)

    validation_rows, validation_samples = sample_engines(
        validation_ids, VALIDATION_TRUNCATION_SEED, "validation_rul_target_capped")
    calibration_rows, calibration_samples = sample_engines(
        calibration_ids, CALIBRATION_TRUNCATION_SEED, "calibration_rul_target_capped")
    fit_rows = train_data[train_data["unit_number"].isin(fit_ids)]
    X_fit, y_fit = fit_rows[FEATURE_COLUMNS], fit_rows["RUL_capped"]
    X_val, y_val = validation_rows[FEATURE_COLUMNS], validation_rows["RUL_capped"]

    comparisons = []
    for name, regressor in make_models().items():
        pipeline = make_regression_pipeline(regressor).fit(X_fit, y_fit)
        predictions = pipeline.predict(X_val)
        mae = float(mean_absolute_error(y_val, predictions))
        comparisons.append({"model_name": name, "validation_mae": mae,
                            "model_parameters": pipeline.named_steps["regressor"].get_params(deep=False),
                            "pipeline": pipeline})
        print(f"{name}: validation MAE = {mae:.4f} cycles")
    comparisons.sort(key=lambda item: item["validation_mae"])
    selected = comparisons[0]
    final_pipeline = selected["pipeline"]  # Retain fit-only model; no calibration-engine refit.

    cal_prediction = np.clip(final_pipeline.predict(calibration_rows[FEATURE_COLUMNS]), 0, RUL_CAP)
    cal_target = calibration_rows["RUL_capped"].to_numpy(dtype=float)
    residuals = np.abs(cal_target - cal_prediction)
    quantile = conformal_radius(residuals, INTERVAL_ALPHA, RUL_CAP)
    interval_config = {
        "method": "split conformal-style absolute residual interval",
        "nominal_coverage": 1 - INTERVAL_ALPHA,
        "alpha": INTERVAL_ALPHA,
        "radius_cycles": quantile["radius"],
        "quantile_rank_one_based": quantile["rank"],
        "calibration_sample_count": quantile["sample_count"],
        "calibration_engine_count": len(calibration_ids),
        "lower_bound_cycles": 0,
        "upper_bound_cycles": RUL_CAP,
        "full_range_fallback": quantile["full_range_fallback"],
        "score": "absolute residual on capped target using clipped point prediction",
    }

    # Official test files are intentionally untouched until fitting, selection, and calibration are frozen.
    test_data = read_engine_file(DATA_DIR / "test_FD001.txt")
    actual_rul_series = read_test_rul(DATA_DIR / "RUL_FD001.txt")
    raw_test_shape = test_data.shape
    test_ids = sorted(test_data["unit_number"].unique().tolist())
    if test_ids != list(range(1, len(test_ids) + 1)) or len(test_ids) != len(actual_rul_series):
        raise ValueError("Test engine IDs must match the official RUL label order and count.")
    test_rows = (test_data.sort_values(["unit_number", "time_in_cycles"])
                 .groupby("unit_number", sort=True, as_index=False).tail(1)
                 .sort_values("unit_number").reset_index(drop=True))
    actual = actual_rul_series.to_numpy(dtype=float)
    raw_prediction = final_pipeline.predict(test_rows[FEATURE_COLUMNS])
    prediction, lower, upper = bounded_intervals(raw_prediction, quantile["radius"], 0, RUL_CAP)
    errors = prediction - actual
    test_mae = float(mean_absolute_error(actual, prediction))
    test_rmse = float(np.sqrt(mean_squared_error(actual, prediction)))
    score = nasa_score(actual, prediction)
    interval_test = interval_metrics(actual, lower, upper, RUL_CAP)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "rul_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)
    size_bytes = model_path.stat().st_size
    comparison_report = [{key: value for key, value in item.items() if key != "pipeline"}
                         for item in comparisons]
    partitions = {"fit": fit_ids, "validation": validation_ids, "calibration": calibration_ids}
    config = {
        "dataset": "NASA C-MAPSS FD001", "target": "remaining useful life (RUL) in cycles",
        "training_target_definition": "max observed time_in_cycles for the engine minus current time_in_cycles",
        "training_target_cap_cycles": RUL_CAP,
        "test_target": "uncapped official RUL_FD001.txt value at the end of each test engine's observed sequence",
        "input_features": FEATURE_COLUMNS, "excluded_input_features": ["unit_number", "time_in_cycles"],
        "missing_value_handling": "Median imputation in each pipeline, fitted on fit engines only.",
        "split_strategy": SPLIT_STRATEGY, "random_seed": RANDOM_SEED,
        "engine_partitions": partitions,
        "validation_sampling_method": VALIDATION_SAMPLING_METHOD,
        "validation_truncation_seed": VALIDATION_TRUNCATION_SEED,
        "validation_engine_count": len(validation_ids), "validation_sample_count": len(validation_rows),
        "validation_truncation_fraction_range": {"minimum_inclusive": minimum_fraction, "maximum_inclusive": maximum_fraction},
        "validation_samples": validation_samples,
        "calibration_engine_count": len(calibration_ids), "calibration_sample_count": len(calibration_rows),
        "calibration_truncation_seed": CALIBRATION_TRUNCATION_SEED,
        "calibration_sampling_method": VALIDATION_SAMPLING_METHOD,
        "calibration_samples": calibration_samples,
        "prediction_interval": interval_config,
        "selected_model": selected["model_name"],
        "selected_model_parameters": selected["model_parameters"],
        "selected_model_validation_mae_cycles": selected["validation_mae"],
        "final_fit": "Selected pipeline trained only on fit engines; not refit on validation or calibration engines.",
    }
    evaluation = {
        "dataset": "NASA C-MAPSS FD001",
        "raw_shapes": {"training_rows": int(raw_train_shape[0]), "training_columns": int(raw_train_shape[1]),
                       "official_test_rows": int(raw_test_shape[0]), "official_test_columns": int(raw_test_shape[1]),
                       "official_test_rul_labels": len(actual), "test_engines_evaluated": len(test_ids),
                       "test_predictions": len(prediction), "input_features": len(FEATURE_COLUMNS)},
        "engine_counts": {"model_fit": len(fit_ids), "validation_split": len(validation_ids),
                          "calibration_split": len(calibration_ids), "official_test": len(test_ids)},
        "engine_split": {"fit_engine_ids": fit_ids, "validation_engine_ids": validation_ids,
                         "calibration_engine_ids": calibration_ids, "overlap_count": 0},
        "row_counts": {"training_split": len(fit_rows), "validation_split": len(validation_rows),
                       "calibration_split": len(calibration_rows), "official_training_total": len(train_data)},
        "training_target_cap_cycles": RUL_CAP, "split_strategy": SPLIT_STRATEGY,
        "random_seed": RANDOM_SEED,
        "validation_sampling": {"method": VALIDATION_SAMPLING_METHOD, "seed": VALIDATION_TRUNCATION_SEED,
                                "validation_engine_count": len(validation_ids), "sample_count": len(validation_rows),
                                "truncation_fraction_range": config["validation_truncation_fraction_range"],
                                "sampled_engines": validation_samples},
        "validation_model_comparison": comparison_report,
        "selected_model": selected["model_name"],
        "selected_model_validation_mae_cycles": selected["validation_mae"],
        "calibration": {"method": interval_config["method"], "engine_ids": calibration_ids,
                        "sampled_engines": calibration_samples, "absolute_residuals_cycles": residuals.tolist(),
                        "quantile": interval_config, "not_used_for_fit_or_model_selection": True},
        "model_artifact_size_bytes": size_bytes, "model_artifact_size_mib": size_bytes / (1024 * 1024),
        "official_test_metrics": {"mae_cycles": test_mae, "rmse_cycles": test_rmse,
                                  "nasa_score_sum": score, "nasa_score_mean_per_engine": score / len(actual),
                                  "nasa_score_definition": NASA_SCORE_DEFINITION, "nasa_score_direction": "lower is better",
                                  "mean_prediction_error_cycles": float(np.mean(errors))},
        "official_test_interval_metrics": {**interval_test, "nominal_coverage": 1 - INTERVAL_ALPHA,
            "capped_target_definition": "actual test RUL clipped at 125; check whether it lies inside bounded interval",
            "uncapped_target_definition": "official RUL without clipping; values above 125 cannot be covered",
            "interpretation": "Empirical proportions on one held-out simulated test set, not a guarantee of future or real-engine coverage."},
        "evaluation_notes": [
            "Validation engines were used for model selection only; the separate calibration engines were used only for interval calibration.",
            "Official test trajectories and labels are read only after model selection and calibration are frozen; they are used only for final evaluation.",
            "Training targets are capped at 125 cycles. Point estimates and interval endpoints are clipped to [0, 125].",
            "The calibration sample contains 20 engines, so the nominal 90% conformal-style interval is coarse and its exchangeability assumptions may not hold for test or real-world data.",
            "This is a simulated C-MAPSS FD001 benchmark and does not establish performance on real engines."],
        "package_versions": package_versions(),
    }
    (MODEL_DIR / "rul_config.json").write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")
    (MODEL_DIR / "rul_evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Selected model: {selected['model_name']} (validation MAE {selected['validation_mae']:.4f})")
    print(f"Engine partitions (fit/validation/calibration): {len(fit_ids)}/{len(validation_ids)}/{len(calibration_ids)}")
    print(f"Conformal-style interval: radius {quantile['radius']:.2f}, nominal coverage {1 - INTERVAL_ALPHA:.0%}, n={len(residuals)}")
    print(f"Test interval metrics: capped coverage {interval_test['empirical_coverage_capped_target']:.3f}, uncapped coverage {interval_test['empirical_coverage_uncapped_target']:.3f}, mean width {interval_test['average_interval_width_cycles']:.2f} cycles")
    print(f"Official test MAE {test_mae:.4f}, RMSE {test_rmse:.4f}, NASA score {score:.4f}")
    print(f"Saved model, config, and evaluation under: {MODEL_DIR}")


if __name__ == "__main__":
    main()
