"""Local Streamlit interface for the MachineGuard baseline model."""

import base64
import io
import json
import math
from pathlib import Path
import pickle
import sqlite3

import altair as alt
import fleet_history
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from rul_uncertainty import bounded_intervals


BASE_DIR = Path(__file__).resolve().parent
BACKGROUND_IMAGE_PATH = BASE_DIR / "assets" / "machines_bg.jpg"
INDUSTRIAL_LINE_IMAGE_PATH = BASE_DIR / "assets" / "industrial_line.jpg"
MACHINE_DETAIL_IMAGE_PATH = BASE_DIR / "assets" / "machine_detail.jpg"
ROTATING_MACHINERY_IMAGE_PATH = BASE_DIR / "assets" / "rotating_machinery.jpg"
MODEL_PATH = BASE_DIR / "models" / "machineguard_pipeline.joblib"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"
EVALUATION_PATH = BASE_DIR / "models" / "evaluation.json"
RUL_MODEL_PATH = BASE_DIR / "models" / "rul_pipeline.joblib"
RUL_CONFIG_PATH = BASE_DIR / "models" / "rul_config.json"
FD001_TEST_PATH = BASE_DIR / "data" / "raw" / "CMAPSSData" / "test_FD001.txt"
EXPECTED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = EXPECTED_FEATURES[1:]
# Values that cannot occur physically are rejected outright.
# Each entry is (minimum, whether the minimum itself is allowed).
PHYSICAL_MINIMUMS = {
    "Air temperature [K]": (0.0, False),
    "Process temperature [K]": (0.0, False),
    "Rotational speed [rpm]": (0.0, False),
    "Torque [Nm]": (0.0, True),
    "Tool wear [min]": (0.0, True),
}
# Approximate span of the AI4I 2020 training data, with some margin. Values
# outside it are accepted but flagged, because the model has never seen such
# inputs and its score there is an extrapolation.
PRIORITY_COLORS = {"Critical": "#d62728", "High": "#ff7f0e", "Monitor": "#2ca02c"}
PRIORITY_BADGE_COLORS = {"Critical": "red", "High": "orange", "Monitor": "green"}
PRIORITY_ICONS = {"Critical": "", "High": "", "Monitor": ""}
TYPICAL_RANGES = {
    "Air temperature [K]": (295.0, 305.0),
    "Process temperature [K]": (305.0, 314.0),
    "Rotational speed [rpm]": (1100.0, 3000.0),
    "Torque [Nm]": (3.0, 80.0),
    "Tool wear [min]": (0.0, 260.0),
}
REQUIRED_CONFIG_FIELDS = {
    "model_name",
    "threshold",
    "threshold_selection_rule",
    "dataset",
    "target",
    "input_features",
    "random_state",
    "split_strategy",
}
REQUIRED_EVALUATION_FIELDS = {
    "model_name",
    "dataset",
    "target",
    "record_counts",
    "class_distribution",
    "validation_average_precision",
    "selected_threshold",
    "threshold_selection_rule",
    "validation_f1",
    "test_metrics",
    "confusion_matrix",
    "feature_importance",
    "random_seed",
    "split_strategy",
}
RUL_COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{number}" for number in range(1, 22)]
RUL_FEATURE_COLUMNS = RUL_COLUMNS[2:]
RUL_OPERATING_COLUMNS = RUL_COLUMNS[2:5]
RUL_SENSOR_COLUMNS = RUL_COLUMNS[5:]


def validate_artifacts(model, config, evaluation):
    """Check artifact metadata and model input schema before prediction."""
    missing_config = REQUIRED_CONFIG_FIELDS - set(config)
    missing_evaluation = REQUIRED_EVALUATION_FIELDS - set(evaluation)
    if missing_config:
        raise ValueError(f"Model configuration is missing: {sorted(missing_config)}")
    if missing_evaluation:
        raise ValueError(f"Evaluation report is missing: {sorted(missing_evaluation)}")
    if config["input_features"] != EXPECTED_FEATURES:
        raise ValueError("Configured input features do not match this app's feature schema.")
    if config["model_name"] != evaluation["model_name"]:
        raise ValueError("The saved model configuration and evaluation report do not match.")
    if config["dataset"] != evaluation["dataset"]:
        raise ValueError("The dataset names in the model artifacts do not match.")
    if config["target"] != evaluation["target"]:
        raise ValueError("The target names in the model artifacts do not match.")
    if not math.isfinite(float(config["threshold"])) or not 0 <= float(config["threshold"]) <= 1:
        raise ValueError("The configured classification threshold is invalid.")
    if not math.isclose(
        float(config["threshold"]), float(evaluation["selected_threshold"]), rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("The configured threshold and evaluation report do not match.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support score output.")
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None or list(model_features) != EXPECTED_FEATURES:
        raise ValueError("The saved model input schema does not match the application.")
    required_metrics = {"precision", "recall", "f1", "roc_auc", "average_precision"}
    if required_metrics - set(evaluation["test_metrics"]):
        raise ValueError("The evaluation report is missing one or more test metrics.")


@st.cache_resource
def load_artifacts():
    missing = [path.name for path in (MODEL_PATH, CONFIG_PATH, EVALUATION_PATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required model files are missing: " + ", ".join(missing)
            + ". Run `python train_baseline.py` from the project folder first."
        )
    model = joblib.load(MODEL_PATH)
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)
    validate_artifacts(model, config, evaluation)
    return model, config, evaluation


def validate_machine_data(data, input_features):
    """Apply the same column, category, numeric, and finite-value checks to both inputs."""
    if not isinstance(data, pd.DataFrame):
        return None, "Input data could not be read as a table."
    if data.empty:
        return None, "No machine records were provided."

    missing_columns = [column for column in input_features if column not in data.columns]
    if missing_columns:
        return None, "Missing required columns: " + ", ".join(missing_columns)
    duplicate_columns = [
        column for column in dict.fromkeys(input_features) if (data.columns == column).sum() > 1
    ]
    if duplicate_columns:
        return None, "Duplicate required columns found: " + ", ".join(duplicate_columns)

    machine_data = data[input_features].copy()
    for column in NUMERIC_FEATURES:
        machine_data[column] = pd.to_numeric(machine_data[column], errors="coerce")
    machine_data["Type"] = (
        machine_data["Type"].astype("string").str.strip().str.upper()
    )

    if machine_data.isna().any().any():
        return None, "Some required values are blank or not valid numbers. Check the input and try again."
    if not machine_data["Type"].isin(["L", "M", "H"]).all():
        return None, "Machine Type must be L, M, or H."
    if not all(
        math.isfinite(float(value))
        for column in NUMERIC_FEATURES
        for value in machine_data[column]
    ):
        return None, "Numeric measurements must be finite values."

    for column, (minimum, inclusive) in PHYSICAL_MINIMUMS.items():
        values = machine_data[column]
        impossible = (values < minimum) if inclusive else (values <= minimum)
        if impossible.any():
            bound = "negative" if inclusive else "zero or negative"
            return None, f"{column} cannot be {bound}. Check the input and try again."

    return machine_data, None


def find_out_of_range_features(machine_data):
    """Return the features with values outside the approximate training range."""
    flagged = []
    for column, (low, high) in TYPICAL_RANGES.items():
        values = machine_data[column]
        if ((values < low) | (values > high)).any():
            flagged.append(f"{column} (typical {low:g}-{high:g})")
    return flagged


def range_help(column):
    low, high = TYPICAL_RANGES[column]
    return f"Typical range in the training data: about {low:g} to {high:g}."


def sample_batch_template():
    """A small example CSV showing the exact columns the Batch page expects."""
    return pd.DataFrame(
        [
            ["L", 298.1, 308.6, 1551, 42.8, 0],
            ["M", 300.4, 310.2, 1408, 46.3, 108],
            ["H", 302.0, 311.5, 1900, 28.5, 210],
        ],
        columns=EXPECTED_FEATURES,
    )


def show_out_of_range_warning(machine_data):
    flagged = find_out_of_range_features(machine_data)
    if flagged:
        st.warning(
            "Some values are outside the range the model was trained on, so the "
            "score below is an extrapolation and should not be trusted: "
            + "; ".join(flagged)
            + "."
        )


def assess_machine(model, threshold, data):
    scores = model.predict_proba(data)[:, 1]
    predictions = (scores >= threshold).astype(int)
    return scores, predictions


def validate_rul_telemetry(data):
    """Validate an engine telemetry table and return only the required fields."""
    if not isinstance(data, pd.DataFrame):
        return None, "Telemetry could not be read as a table."
    if data.empty:
        return None, "The telemetry table is empty."

    missing_columns = [column for column in RUL_COLUMNS if column not in data.columns]
    if missing_columns:
        return None, "Missing required columns: " + ", ".join(missing_columns)
    duplicate_columns = [
        column for column in dict.fromkeys(RUL_COLUMNS) if (data.columns == column).sum() > 1
    ]
    if duplicate_columns:
        return None, "Duplicate required columns found: " + ", ".join(duplicate_columns)

    telemetry = data[RUL_COLUMNS].copy()
    for column in RUL_COLUMNS:
        telemetry[column] = pd.to_numeric(telemetry[column], errors="coerce")

    missing_values = telemetry.columns[telemetry.isna().any()].tolist()
    if missing_values:
        return None, (
            "Missing or non-numeric values in required columns: "
            + ", ".join(missing_values)
        )
    if not np.isfinite(telemetry.to_numpy(dtype=float)).all():
        return None, "Telemetry values must all be finite numbers."

    identifiers = telemetry[["unit_number", "time_in_cycles"]].to_numpy(dtype=float)
    if not np.equal(identifiers, np.floor(identifiers)).all():
        return None, "Engine IDs and cycle numbers must be whole numbers."
    if (identifiers <= 0).any():
        return None, "Engine IDs and cycle numbers must be positive."
    if (identifiers > 9_000_000_000_000_000).any():
        return None, "Engine IDs and cycle numbers are too large."

    duplicate_rows = telemetry.duplicated(
        subset=["unit_number", "time_in_cycles"]
    )
    if duplicate_rows.any():
        return None, (
            "Duplicate engine-cycle rows found: "
            f"{int(duplicate_rows.sum())}. Remove duplicates and try again."
        )
    return telemetry, None


def validate_rul_artifacts(model, config):
    """Check that the saved RUL pipeline matches the telemetry feature schema."""
    required_fields = {
        "dataset",
        "input_features",
        "excluded_input_features",
        "training_target_cap_cycles",
        "selected_model",
        "prediction_interval",
    }
    missing_fields = required_fields - set(config)
    if missing_fields:
        raise ValueError(
            f"RUL configuration is missing: {sorted(missing_fields)}"
        )
    if config["dataset"] != "NASA C-MAPSS FD001":
        raise ValueError("The saved RUL model is not configured for FD001.")
    if config["input_features"] != RUL_FEATURE_COLUMNS:
        raise ValueError("RUL model features do not match the telemetry schema.")
    if config["excluded_input_features"] != ["unit_number", "time_in_cycles"]:
        raise ValueError("RUL configuration has an unexpected excluded-feature schema.")
    interval = config["prediction_interval"]
    interval_fields = {"method", "nominal_coverage", "radius_cycles", "lower_bound_cycles", "upper_bound_cycles"}
    if not isinstance(interval, dict) or interval_fields - set(interval):
        raise ValueError("RUL configuration has incomplete prediction-interval settings.")
    cap = float(config["training_target_cap_cycles"])
    if cap <= 0 or float(interval["lower_bound_cycles"]) != 0 or float(interval["upper_bound_cycles"]) != cap:
        raise ValueError("Prediction interval bounds must match the configured RUL cap.")
    if not math.isfinite(float(interval["radius_cycles"])) or float(interval["radius_cycles"]) < 0:
        raise ValueError("Configured prediction-interval radius is invalid.")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("The saved RUL pipeline does not support predictions.")

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != RUL_FEATURE_COLUMNS:
        raise ValueError("Saved RUL pipeline input columns do not match its config.")
    model_feature_count = getattr(model, "n_features_in_", None)
    if model_feature_count is not None and model_feature_count != len(RUL_FEATURE_COLUMNS):
        raise ValueError("Saved RUL pipeline expects an unexpected number of features.")


@st.cache_resource
def load_rul_artifacts():
    missing = [
        path.name
        for path in (RUL_MODEL_PATH, RUL_CONFIG_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required RUL artifacts are missing: " + ", ".join(missing)
        )

    model = joblib.load(RUL_MODEL_PATH)
    with RUL_CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    validate_rul_artifacts(model, config)
    return model, config


@st.cache_data
def load_builtin_fd001_test():
    """Load built-in test telemetry only; official RUL labels are not read."""
    if not FD001_TEST_PATH.is_file():
        raise FileNotFoundError(
            f"Built-in FD001 telemetry was not found: {FD001_TEST_PATH}"
        )
    try:
        data = pd.read_csv(
            FD001_TEST_PATH,
            sep=r"\s+",
            header=None,
            names=RUL_COLUMNS,
            on_bad_lines="error",
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not parse built-in FD001 telemetry: {error}") from error

    telemetry, error = validate_rul_telemetry(data)
    if error:
        raise ValueError(f"Built-in FD001 telemetry is invalid: {error}")
    return telemetry


@st.cache_data
def load_background_image_base64():
    """Return base64-encoded background machinery image if available."""
    if not ROTATING_MACHINERY_IMAGE_PATH.is_file():
        return None
    try:
        return base64.b64encode(ROTATING_MACHINERY_IMAGE_PATH.read_bytes()).decode("ascii")
    except OSError:
        return None


def inject_ui_theme():
    """Apply cohesive dark industrial glass styling and machine background image."""
    encoded_bg = load_background_image_base64()
    if encoded_bg:
        app_background = "background: #07130E;"
    else:
        app_background = "background: #07130E;"

    st.html(
        f"""
        <style>
        :root {{
            --mg-bg: #07130E;
            --mg-bg-secondary: #0B1C13;
            --mg-surface: #10251A;
            --mg-surface-elevated: #142D20;
            --mg-border: #264A35;
            --mg-primary: #22C55E;
            --mg-highlight: #4ADE80;
            --mg-warning: #F59E0B;
            --mg-gold: #C5A45A;
            --mg-text: #F0F5F0;
            --mg-text-secondary: #A7B8AA;
            --mg-space-1: 0.25rem;
            --mg-space-2: 0.5rem;
            --mg-space-3: 0.75rem;
            --mg-space-4: 1rem;
            --mg-space-5: 1.5rem;
            --mg-space-6: 2rem;
            --mg-radius: 16px;
            --mg-shadow: 0 10px 28px rgba(0, 0, 0, 0.24);
            --mg-font: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        [data-testid="stAppViewContainer"] {{
            {app_background}
            color: var(--mg-text);
            font-family: var(--mg-font);
        }}
        [data-testid="stHeader"] {{
            background: rgba(7, 19, 14, 0.92);
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(34, 197, 94, 0.18);
        }}
        [data-testid="stSidebar"] {{
            background: #09160F;
            border-right: 1px solid #264A35;
            width: 248px;
        }}
        [data-testid="stMainBlockContainer"],
        .block-container {{
            max-width: 1180px;
            padding-top: 2.25rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }}
        .mg-hero {{
            position: relative;
            overflow: hidden;
            min-height: 160px;
            background:
                linear-gradient(90deg, rgba(7, 19, 14, 0.98) 0%, rgba(7, 19, 14, 0.86) 58%, rgba(7, 19, 14, 0.38) 100%),
                url("data:image/jpeg;base64,{encoded_bg}") center 58% / cover no-repeat;
            border: 1px solid #264A35;
            border-radius: 8px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.24);
            animation: mg-enter 360ms ease-out both;
        }}
        .mg-hero-badge {{
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #39FF14;
            background: rgba(34, 197, 94, 0.14);
            border: 1px solid rgba(74, 222, 128, 0.35);
            border-radius: 6px;
            padding: 0.18rem 0.55rem;
            max-width: 100%;
            white-space: normal;
            line-height: 1.35;
            margin-bottom: 0.65rem;
        }}
        .mg-hero-title {{
            font-size: 1.72rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #f8fafc;
            margin: 0 0 0.35rem 0;
            line-height: 1.15;
        }}
        .mg-hero-subtitle {{
            font-size: 0.92rem;
            color: #cbd5e1;
            margin: 0 0 0.85rem 0;
            max-width: 620px;
            line-height: 1.5;
        }}
        .mg-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .mg-chip {{
            font-size: 0.78rem;
            color: #dfe7df;
            background: rgba(8, 16, 11, 0.86);
            border: 1px solid rgba(57, 255, 20, 0.18);
            border-radius: 8px;
            padding: 0.28rem 0.65rem;
        }}
        .mg-sidebar-brand {{
            background: #10251A;
            border: 1px solid #264A35;
            border-left: 3px solid #22C55E;
            border-radius: var(--mg-radius);
            padding: 0.72rem 0.8rem;
            margin-bottom: 0.8rem;
        }}
        .mg-sidebar-brand-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 0.2rem 0;
        }}
        .mg-sidebar-brand-sub {{
            font-size: 0.78rem;
            color: #94a3b8;
            margin: 0;
            line-height: 1.35;
        }}
        .mg-panel {{
            background: #10251A;
            border: 1px solid #264A35;
            border-radius: 8px;
            padding: 0.95rem 1.15rem;
            margin: 0.45rem 0 1rem 0;
            backdrop-filter: blur(10px);
        }}
        .mg-step-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.75rem;
            margin: 0.5rem 0 1rem 0;
        }}
        .mg-step-card {{
            background: #10251A;
            border: 1px solid #264A35;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            backdrop-filter: blur(8px);
        }}
        .mg-step-num {{
            font-size: 0.72rem;
            font-weight: 700;
            color: #39FF14;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }}
        .mg-step-text {{
            font-size: 0.88rem;
            color: #e2e8f0;
            margin: 0;
        }}
        [data-testid="stMetric"] {{
            position: relative;
            overflow: hidden;
            background: rgba(16, 37, 26, 0.82);
            border: 1px solid var(--mg-border);
            border-radius: var(--mg-radius);
            padding: 0.9rem 1.05rem;
            backdrop-filter: blur(10px);
            box-shadow: var(--mg-shadow);
            height: 128px;
        }}
        [data-testid="stMetric"]::before {{
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            width: 0;
            height: 2px;
            background: var(--mg-primary);
            transition: width 180ms ease;
        }}
        [data-testid="stMetric"]:hover::before {{ width: 100%; }}
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            color: #94a3b8;
            font-size: 0.85rem;
            font-weight: 600;
            white-space: normal !important;
            word-break: normal !important;
            overflow-wrap: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            line-height: 1.3;
        }}
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: #f8fafc;
            font-size: clamp(1.25rem, 1.6vw, 1.7rem);
            font-variant-numeric: tabular-nums;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }}
        [data-testid="stExpander"],
        [data-testid="stForm"],
        [data-testid="stFileUploaderDropzone"] {{
            background: #10251A;
            border: 1px solid #264A35;
            border-radius: 8px;
            backdrop-filter: blur(10px);
        }}
        [data-testid="stDataFrame"] {{
            background: rgba(16, 37, 26, 0.82);
            border: 1px solid var(--mg-border);
            border-radius: var(--mg-radius);
            padding: 0.5rem;
            overflow: hidden;
            backdrop-filter: blur(8px);
        }}
        [data-testid="stVegaLiteChart"] {{
            background: rgba(16, 37, 26, 0.82);
            border: 1px solid var(--mg-border);
            border-radius: var(--mg-radius);
            padding: 0.5rem 0 0.25rem 0;
            overflow: hidden;
            backdrop-filter: blur(8px);
        }}
        [data-testid="stVegaLiteChart"] canvas {{
            max-width: 100% !important;
        }}
        [data-testid="stAlert"] {{
            border-radius: 6px;
            backdrop-filter: blur(10px);
        }}
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] > button {{
            border-radius: 6px;
            font-weight: 600;
            transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(34, 197, 94, 0.22);
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.2rem;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label {{
            position: relative;
            min-height: 42px;
            background: transparent;
            border: 1px solid transparent;
            border-radius: 999px;
            padding: 0.55rem 0.65rem 0.55rem 2.35rem;
            margin: 0;
            transition: 180ms ease;
            font-size: 0.9rem;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label::before {{
            content: "";
            position: absolute;
            left: 0.72rem;
            top: 50%;
            width: 14px;
            height: 14px;
            transform: translateY(-50%);
            border: 1.5px solid #A7B8AA;
            border-radius: 3px;
            opacity: 0.82;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(1)::before {{ content: "01"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(2)::before {{ content: "02"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(3)::before {{ content: "03"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(4)::before {{ content: "04"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(5)::before {{ content: "05"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(6)::before {{ content: "06"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type(7)::before {{ content: "07"; border: 0; width: 16px; height: 16px; color: #A7B8AA; font-size: 0.62rem; line-height: 16px; text-align: center; }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: #10251A;
            border-color: #264A35;
            box-shadow: inset 3px 0 0 #22C55E;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: #F0F5F0;
            font-weight: 650;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::before {{
            border-color: #4ADE80;
            background: rgba(74, 222, 128, 0.16);
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            border-color: #264A35;
            background: #0B1C13;
        }}
        h2, h3 {{
            letter-spacing: 0;
            color: #F0F5F0;
        }}
        .main .block-container {{
            animation: mg-enter 420ms ease-out both;
        }}
        [data-testid="stMetric"] {{
            transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: #4ADE80;
            box-shadow: 0 10px 22px rgba(20, 83, 45, 0.22);
        }}
        [data-testid="stProgress"] > div > div {{
            transition: width 500ms ease-out;
        }}
        .mg-result-card {{
            background: rgba(16, 37, 26, 0.82);
            border: 1px solid var(--mg-border);
            border-radius: var(--mg-radius);
            padding: var(--mg-space-4);
            box-shadow: var(--mg-shadow);
        }}
        .mg-risk-scale {{
            position: relative;
            height: 28px;
            margin: 0.25rem 0 0.35rem;
        }}
        .mg-risk-track {{
            position: absolute;
            left: 0;
            right: 0;
            top: 10px;
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(90deg, #10251A 0%, #22C55E 55%, #F59E0B 100%);
        }}
        .mg-risk-marker {{
            position: absolute;
            top: 4px;
            width: 2px;
            height: 20px;
            background: #F0F5F0;
            transform: translateX(-1px);
        }}
        .mg-range-card {{
            border: 1px solid var(--mg-border);
            border-radius: var(--mg-radius);
            background: rgba(16, 37, 26, 0.82);
            padding: var(--mg-space-4);
        }}
        .mg-range-track {{
            position: relative;
            height: 12px;
            border-radius: 999px;
            background: #0B1C13;
            border: 1px solid var(--mg-border);
            margin: 0.7rem 0;
        }}
        .mg-range-fill {{
            position: absolute;
            height: 12px;
            top: -1px;
            border-radius: 999px;
            background: #22C55E;
        }}
        .mg-range-point {{
            position: absolute;
            top: -5px;
            width: 4px;
            height: 20px;
            background: #F0F5F0;
            border-radius: 2px;
            transform: translateX(-2px);
        }}
        .mg-range-labels {{
            display: flex;
            justify-content: space-between;
            color: var(--mg-text-secondary);
            font-size: 0.78rem;
            font-variant-numeric: tabular-nums;
        }}
        @keyframes mg-enter {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @media (max-width: 768px) {{
            [data-testid="stSidebar"] {{ width: 224px !important; }}
            [data-testid="stMainBlockContainer"], .block-container {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            .mg-hero {{ min-height: 196px; padding: 1rem; background-position: center; }}
            .mg-hero-title {{ font-size: 1.45rem; }}
            .mg-hero-subtitle {{ max-width: 100%; font-size: 0.86rem; }}
            [data-testid="stMetric"] {{ min-height: 112px; }}
            [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
            [data-testid="stColumn"] {{ flex: 1 1 180px !important; width: 100% !important; }}
        }}
        @media (max-width: 480px) {{
            [data-testid="stSidebar"] {{ width: 200px !important; }}
            [data-testid="stMainBlockContainer"], .block-container {{
                padding: 1rem 0.75rem 2rem 0.75rem !important;
            }}
            .mg-hero {{
                min-height: 210px;
                padding: 0.85rem;
                background-position: 68% center;
            }}
            .mg-hero-title {{ font-size: 1.32rem; }}
            .mg-hero-subtitle {{ font-size: 0.82rem; line-height: 1.42; }}
            .mg-chip {{ font-size: 0.72rem; }}
            [data-testid="stMetric"] {{
                min-height: 124px;
                padding: 0.75rem;
            }}
            [data-testid="stMetricLabel"] p {{ font-size: 0.78rem; }}
            [data-testid="stMetricValue"] div {{ font-size: 1.18rem; }}
            [data-testid="stDataFrame"] {{ overflow-x: auto; }}
            [data-testid="stVegaLiteChart"] {{ overflow-x: auto; }}
            [data-testid="stAlert"] p {{ line-height: 1.45; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .main .block-container,
            [data-testid="stMetric"] {{
                animation: none !important;
                transition: none !important;
            }}
        }}
        </style>
        """
    )


def render_sidebar_branding():
    """Render compact branding card above sidebar navigation."""
    st.sidebar.html(
        """
        <div class="mg-sidebar-brand">
            <div style="display:flex;align-items:center;gap:.65rem">
                <div style="display:grid;place-items:center;width:32px;height:32px;border:1px solid #264A35;border-radius:5px;background:#0B1C13;color:#4ADE80;font-size:.68rem;font-weight:800;letter-spacing:.04em">MG</div>
                <div>
                    <div class="mg-sidebar-brand-title">MachineGuard</div>
                    <p class="mg-sidebar-brand-sub">Predictive Maintenance</p>
                </div>
            </div>
        </div>
        """
    )


def render_hero_header():
    """Render the industrial banner header at the top of the workspace."""
    st.html(
        """
        <div class="mg-hero">
            <div class="mg-hero-badge">Predictive Diagnostics / Educational Prototype</div>
            <h1 class="mg-hero-title">MachineGuard</h1>
            <p class="mg-hero-subtitle">
                Industrial Machine Failure Assessment, Remaining Useful Life (RUL) Estimation,
                and Fleet Health Monitoring built on scikit-learn &amp; NASA C-MAPSS FD001 telemetry.
            </p>
            <div class="mg-chip-row">
                <span class="mg-chip">AI4I 2020 Classifier</span>
                <span class="mg-chip">NASA C-MAPSS RUL</span>
                <span class="mg-chip">Split-Conformal Intervals</span>
                <span class="mg-chip">Local Fleet Snapshots</span>
            </div>
        </div>
        """
    )


def build_rul_distribution(rul_values):
    """Build ordered histogram bins with strictly unique labels."""
    values = np.asarray(rul_values, dtype=float)
    if values.size == 0:
        return pd.DataFrame({"RUL range (cycles)": [], "Engine count": []})
    if np.ptp(values) < 1e-9:
        val = float(values[0])
        return pd.DataFrame(
            {
                "RUL range (cycles)": [f"{val:.1f}"],
                "Engine count": [int(values.size)],
            }
        )

    bin_count = min(10, max(1, len(values)))
    bin_counts, bin_edges = np.histogram(values, bins=bin_count)
    labels = []
    for precision in (0, 1, 2):
        candidate = [
            f"{bin_edges[index]:.{precision}f}-{bin_edges[index + 1]:.{precision}f}"
            for index in range(len(bin_counts))
        ]
        if len(set(candidate)) == len(candidate):
            labels = candidate
            break
    if not labels:
        labels = [
            f"Bin {index + 1}: {bin_edges[index]:.2f}-{bin_edges[index + 1]:.2f}"
            for index in range(len(bin_counts))
        ]
    return pd.DataFrame({"RUL range (cycles)": labels, "Engine count": bin_counts})


def with_priority_icon(label):
    """Prefix a priority label with a colour marker for on-screen tables."""
    return f"{PRIORITY_ICONS.get(str(label), '')} {label}".strip()


def render_glossary():
    """Plain-language explanation of the RUL terms used on several pages."""
    with st.expander("New to this? What the terms mean"):
        st.markdown(
            "- **Engine cycle:** one run of the engine, for example one flight. "
            "The simulated engines run until they fail.\n"
            "- **RUL (remaining useful life):** the model's estimate of how many "
            "more cycles an engine can run before it fails.\n"
            "- **125-cycle cap:** the model was trained to say \"125 or more\" "
            "for healthy engines, so it never predicts above 125.\n"
            "- **Interval:** a range around the estimate. It is based on how "
            "wrong the model was on 20 other engines, so treat it as a rough "
            "guide, not a promise for one engine.\n"
            "- **Priority (Critical / High / Monitor):** a simple label made by "
            "comparing the estimate with two thresholds you can change. It is a "
            "demonstration rule, not a safety rule."
        )


def render_about_page():
    st.header("About and Limitations")
    st.image(str(INDUSTRIAL_LINE_IMAGE_PATH), width="stretch", caption="Industrial production line monitoring")
    st.write(
        "MachineGuard is an educational prototype that explores two predictive "
        "maintenance ideas with public, simulated datasets."
    )
    st.subheader("What each page does")
    st.markdown(
        "- **Individual Assessment / Batch CSV Analysis:** classify whether a "
        "single machine record looks like a recorded failure (UCI AI4I 2020).\n"
        "- **RUL Estimation:** estimate remaining useful life for one simulated "
        "turbofan engine (NASA C-MAPSS FD001).\n"
        "- **Fleet Health:** rank all engines by estimated remaining life and "
        "save snapshots to compare over time.\n"
        "- **About the Model:** how the classifier was trained and how well it "
        "scored on held-out data."
    )
    st.subheader("What it cannot do")
    st.markdown(
        "- It does **not** predict when a real machine will fail.\n"
        "- Both datasets are **simulated**. Results say nothing certain about "
        "real industrial equipment.\n"
        "- Scores are **not probabilities**, and priority labels are "
        "**not validated safety thresholds**.\n"
        "- It must not be used for real maintenance or safety decisions."
    )
    st.subheader("Data sources")
    st.markdown(
        "- UCI AI4I 2020 Predictive Maintenance Dataset (CC BY 4.0).\n"
        "- NASA C-MAPSS turbofan engine degradation simulation, FD001 subset."
    )
    render_glossary()


def render_overview(evaluation):
    """Render a concise command-centre overview with verified artifact data."""
    st.subheader("System Overview")
    st.write(
        "Monitor the educational AI4I 2020 classifier, the simulated FD001 RUL model, "
        "and local fleet assessment workflows from one operational view."
    )
    try:
        fd001 = load_builtin_fd001_test()
        engine_count = int(fd001["unit_number"].nunique())
    except (FileNotFoundError, OSError, ValueError):
        engine_count = 0

    record_counts = evaluation["record_counts"]
    class_dist = evaluation["class_distribution"]["overall"]
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1], gap="medium")
    col1.metric("Training records", f"{int(record_counts['total']):,}")
    col2.metric("Recorded failures", f"{int(class_dist.get('1', 0)):,}")
    col3.metric("FD001 demo engines", engine_count)
    col4.metric("Model status", "Loaded")

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Failure Detection Summary")
        test_metrics = evaluation["test_metrics"]
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Test precision", f"{test_metrics['precision']:.1%}")
        metric2.metric("Test recall", f"{test_metrics['recall']:.1%}")
        metric3.metric("Test F1", f"{test_metrics['f1']:.1%}")
        st.caption(
            "These are held-out synthetic-data metrics, not guarantees for real equipment."
        )
    with right:
        st.subheader("Industrial Asset View")
        st.image(str(INDUSTRIAL_LINE_IMAGE_PATH), caption="Industrial production environment")

    st.subheader("Recent Session Activity")
    st.info("No fleet predictions or saved session history are fabricated. Use Individual Assessment, RUL Estimation, or Fleet Health to produce live results.")


def render_rul_estimation():
    """Render the independent NASA C-MAPSS FD001 estimation workflow."""
    st.header("RUL Estimation")
    st.image(str(ROTATING_MACHINERY_IMAGE_PATH), width="stretch", caption="Rotating machinery for the C-MAPSS demonstration")
    render_glossary()
    st.write(
        "Estimate remaining useful life from one engine's latest available "
        "telemetry row. Choose the built-in FD001 demonstration data or upload "
        "a CSV containing engine-cycle measurements."
    )
    st.warning(
        "This estimate comes from a model trained on the simulated NASA "
        "C-MAPSS FD001 dataset. It is not a real-world engine guarantee."
    )

    try:
        with st.spinner("Loading saved RUL model..."):
            model, config = load_rul_artifacts()
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(f"Could not load the saved FD001 RUL model: {error}")
        return

    input_method = st.radio(
        "Telemetry source",
        ["Built-in FD001 demonstration", "Upload telemetry CSV"],
        key="rul_input_method",
    )

    telemetry = None
    if input_method == "Built-in FD001 demonstration":
        try:
            telemetry = load_builtin_fd001_test()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not load built-in FD001 telemetry: {error}")
            return
        st.caption(
            "Demonstration inputs are the FD001 test telemetry rows. "
            "Official RUL labels are not loaded or used by this page."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload engine telemetry CSV",
            type=["csv"],
            key="rul_telemetry_csv",
        )
        if uploaded_file is None:
            st.info("Upload a telemetry CSV to continue.")
            return
        if not uploaded_file.getvalue():
            st.error("The uploaded CSV is empty.")
            return
        try:
            uploaded_data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            st.error(f"Could not read the uploaded file as a CSV: {error}")
            return

        telemetry, error = validate_rul_telemetry(uploaded_data)
        if error:
            st.error(error)
            return

    engine_ids = sorted(telemetry["unit_number"].astype(int).unique().tolist())
    engine_id = st.selectbox("Engine ID", engine_ids, key="rul_engine_id")
    engine_rows = (
        telemetry[telemetry["unit_number"] == engine_id]
        .sort_values("time_in_cycles")
        .reset_index(drop=True)
    )
    latest_row = engine_rows.iloc[[-1]]
    latest_cycle = int(latest_row.iloc[0]["time_in_cycles"])
    predicted_values, lower_values, upper_values = bounded_intervals(
        model.predict(latest_row[RUL_FEATURE_COLUMNS]),
        config["prediction_interval"]["radius_cycles"],
        0,
        config["training_target_cap_cycles"],
    )
    predicted_rul, lower_rul, upper_rul = map(float, (predicted_values[0], lower_values[0], upper_values[0]))

    st.subheader("Estimate")
    engine_metric, cycle_metric, rul_metric = st.columns(3)
    engine_metric.metric("Engine ID", engine_id)
    cycle_metric.metric("Latest observed cycle", latest_cycle)
    rul_metric.metric("Predicted remaining useful life", f"{predicted_rul:.1f} cycles")
    st.caption(
        f"Model: {config['selected_model']}. Training RUL labels were capped "
        f"at {config['training_target_cap_cycles']} cycles."
    )
    interval = config["prediction_interval"]
    st.metric("Conformal-style interval", f"[{lower_rul:.1f}, {upper_rul:.1f}] cycles")
    cap_rul = float(config["training_target_cap_cycles"])
    lower_position = min(max(lower_rul / cap_rul * 100.0, 0.0), 100.0)
    upper_position = min(max(upper_rul / cap_rul * 100.0, 0.0), 100.0)
    point_position = min(max(predicted_rul / cap_rul * 100.0, 0.0), 100.0)
    interval_width = max(upper_position - lower_position, 0.0)
    st.html(
        f'<div class="mg-range-card"><div class="mg-range-track">'
        f'<div class="mg-range-fill" style="left:{lower_position:.2f}%;width:{interval_width:.2f}%"></div>'
        f'<div class="mg-range-point" style="left:{point_position:.2f}%"></div></div>'
        f'<div class="mg-range-labels"><span>0 cycles</span>'
        f'<span>Estimate {predicted_rul:.1f} cycles</span>'
        f'<span>{cap_rul:.0f} cycles</span></div></div>'
    )
    st.info(
        f"Nominal {interval['nominal_coverage']:.0%} split conformal-style interval, "
        f"calibrated with {interval['calibration_engine_count']} separate training engines. "
        f"Calibration radius: ±{interval['radius_cycles']:.1f} cycles "
        f"(finite-sample rank {interval['quantile_rank_one_based']}). "
        "Coverage is an aggregate calibration target under exchangeability assumptions, "
        "not an individual-engine confidence guarantee; only 20 calibration engines are available."
    )

    readings = latest_row.iloc[0][RUL_OPERATING_COLUMNS + RUL_SENSOR_COLUMNS]
    readings_table = pd.DataFrame(
        {"Measurement": readings.index, "Latest reading": readings.values}
    )
    st.subheader("Operating settings and sensor readings")
    st.dataframe(readings_table, width="stretch", hide_index=True)

    st.subheader("Sensor trends across available cycles")
    st.line_chart(
        engine_rows.set_index("time_in_cycles")[RUL_SENSOR_COLUMNS],
        width="stretch",
        height=420,
    )
    st.caption(
        f"Showing {len(engine_rows)} available cycles for engine {engine_id}; "
        "each line represents one sensor."
    )


def assess_fleet(model, telemetry, critical_threshold, high_threshold, prediction_interval=None):
    """Return one threshold-prioritized prediction for each engine."""
    if critical_threshold < 1 or high_threshold <= critical_threshold:
        return None, "High-priority threshold must be greater than the positive critical threshold."
    if telemetry.empty:
        return None, "No engine telemetry records were provided."

    latest_rows = (
        telemetry.sort_values(["unit_number", "time_in_cycles"])
        .groupby("unit_number", sort=True, as_index=False)
        .tail(1)
        .sort_values("unit_number")
        .reset_index(drop=True)
    )
    if latest_rows.empty:
        return None, "No engines were found in the telemetry data."

    raw_predictions = np.asarray(model.predict(latest_rows[RUL_FEATURE_COLUMNS]), dtype=float)
    cap = float(prediction_interval["upper_bound_cycles"]) if prediction_interval else 125.0
    radius = float(prediction_interval["radius_cycles"]) if prediction_interval else 0.0
    predictions, lower, upper = bounded_intervals(raw_predictions, radius, 0, cap)
    if len(predictions) != len(latest_rows) or not np.isfinite(predictions).all():
        raise ValueError("The RUL model returned invalid fleet predictions.")

    assessment = pd.DataFrame(
        {
            "Engine ID": latest_rows["unit_number"].astype(int).to_numpy(),
            "Latest observed cycle": latest_rows["time_in_cycles"].astype(int).to_numpy(),
            "Predicted remaining useful life (cycles)": predictions,
            "RUL interval lower (cycles)": lower,
            "RUL interval upper (cycles)": upper,
        }
    )
    assessment["Maintenance priority"] = np.select(
        [
            assessment["Predicted remaining useful life (cycles)"]
            <= critical_threshold,
            assessment["Predicted remaining useful life (cycles)"]
            <= high_threshold,
        ],
        ["Critical", "High"],
        default="Monitor",
    )
    assessment = assessment.sort_values(
        ["Predicted remaining useful life (cycles)", "Engine ID"],
        ascending=[True, True],
    ).reset_index(drop=True)
    return assessment, None


def predict_engine_rul_history(model, engine_rows, prediction_interval=None):
    """Predict capped-training RUL independently for each validated engine row."""
    telemetry, error = validate_rul_telemetry(engine_rows)
    if error:
        return None, error
    if telemetry.empty:
        return None, "No usable telemetry history is available for this engine."
    if telemetry["unit_number"].nunique() != 1:
        return None, "Historical RUL trace requires rows from exactly one engine."

    ordered_rows = telemetry.sort_values("time_in_cycles").reset_index(drop=True)
    raw_predictions = np.asarray(model.predict(ordered_rows[RUL_FEATURE_COLUMNS]), dtype=float)
    cap = float(prediction_interval["upper_bound_cycles"]) if prediction_interval else 125.0
    radius = float(prediction_interval["radius_cycles"]) if prediction_interval else 0.0
    predictions, lower, upper = bounded_intervals(raw_predictions, radius, 0, cap)
    if len(predictions) != len(ordered_rows) or not np.isfinite(predictions).all():
        raise ValueError("The RUL model returned invalid historical predictions.")

    history = pd.DataFrame(
        {
            "Observed cycle": ordered_rows["time_in_cycles"].astype(int),
            "Predicted remaining useful life (cycles)": predictions,
            "Interval lower (cycles)": lower,
            "Interval upper (cycles)": upper,
        }
    )
    return history, None


def render_fleet_health():
    """Render fleet-wide FD001 estimates and configurable heuristic priorities."""
    st.header("Fleet Health")
    st.image(str(MACHINE_DETAIL_IMAGE_PATH), width="stretch", caption="Industrial equipment monitoring context")
    render_glossary()
    st.write(
        "Assess each engine from its latest available telemetry row using the "
        "saved NASA C-MAPSS FD001 RUL model."
    )
    st.warning(
        "Critical, High, and Monitor are configurable demonstration heuristics, "
        "not model predictions or validated maintenance/safety thresholds. "
        "All RUL estimates are based on simulated C-MAPSS FD001 data. Lower "
        "predicted RUL receives higher priority under the configured rules; "
        "this does not prescribe a maintenance action."
    )
    render_fleet_snapshot_history()

    try:
        with st.spinner("Loading fleet RUL model..."):
            model, config = load_rul_artifacts()
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(f"Could not load the saved FD001 RUL model: {error}")
        return

    input_method = st.radio(
        "Fleet telemetry source",
        ["Built-in FD001 demonstration", "Upload telemetry CSV"],
        key="fleet_input_method",
    )
    telemetry = None
    if input_method == "Built-in FD001 demonstration":
        try:
            telemetry = load_builtin_fd001_test()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not load built-in FD001 telemetry: {error}")
            return
        st.caption(
            "Uses test_FD001.txt telemetry only. Official RUL labels are not "
            "loaded or used for fleet estimates."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload fleet telemetry CSV",
            type=["csv"],
            key="fleet_telemetry_csv",
        )
        if uploaded_file is None:
            st.info("Upload a telemetry CSV to assess the fleet.")
            return
        if not uploaded_file.getvalue():
            st.error("The uploaded CSV is empty.")
            return
        try:
            uploaded_data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            st.error(f"Could not read the uploaded file as a CSV: {error}")
            return
        telemetry, error = validate_rul_telemetry(uploaded_data)
        if error:
            st.error(error)
            return

    critical_col, high_col = st.columns(2)
    critical_threshold = critical_col.number_input(
        "Critical priority: RUL at or below (cycles)",
        min_value=1,
        max_value=1000,
        value=20,
        step=1,
        key="fleet_critical_threshold",
    )
    high_threshold = high_col.number_input(
        "High priority: RUL at or below (cycles)",
        min_value=1,
        max_value=1000,
        value=50,
        step=1,
        key="fleet_high_threshold",
    )
    st.caption(
        f"Priority rules: Critical ≤ {critical_threshold}; High > "
        f"{critical_threshold} and ≤ {high_threshold}; Monitor > {high_threshold}. "
        "The High threshold must exceed the Critical threshold. These are "
        "configurable priority heuristics, distinct from the model's RUL estimate."
    )
    if high_threshold <= critical_threshold:
        st.error(
            "Invalid priority thresholds: the High threshold must be greater "
            "than the Critical threshold."
        )
        return

    try:
        assessment, error = assess_fleet(
            model,
            telemetry,
            critical_threshold,
            high_threshold,
            config["prediction_interval"],
        )
    except (ValueError, TypeError) as error:
        st.error(f"Could not generate fleet estimates: {error}")
        return
    if error:
        st.error(error)
        return

    priority_order = ["Critical", "High", "Monitor"]
    priority_counts = (
        assessment["Maintenance priority"]
        .value_counts()
        .reindex(priority_order, fill_value=0)
    )
    total_col, critical_kpi, high_kpi, monitor_kpi = st.columns(4)
    total_col.metric("Total engines assessed", len(assessment))
    critical_kpi.metric("Critical-priority engines", int(priority_counts["Critical"]))
    high_kpi.metric("High-priority engines", int(priority_counts["High"]))
    monitor_kpi.metric("Monitor-priority engines", int(priority_counts["Monitor"]))

    st.subheader("Fleet RUL distribution")
    rul_values = assessment["Predicted remaining useful life (cycles)"].to_numpy()
    distribution = build_rul_distribution(rul_values)
    rul_order = distribution["RUL range (cycles)"].tolist()
    rul_chart = (
        alt.Chart(distribution)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("RUL range (cycles):N", sort=rul_order, axis=alt.Axis(labelColor="#A7B8AA", titleColor="#A7B8AA", grid=False)),
            y=alt.Y("Engine count:Q", axis=alt.Axis(labelColor="#A7B8AA", titleColor="#A7B8AA", gridColor="#264A35")),
            color=alt.value("#22C55E"),
            tooltip=["RUL range (cycles)", "Engine count"],
        )
        .properties(height=300)
        .configure(background="transparent")
        .configure_view(stroke=None)
    )
    st.altair_chart(rul_chart, width="stretch")

    st.subheader("Engines by maintenance priority")
    priority_chart = pd.DataFrame(
        {
            "Maintenance priority": priority_order,
            "Engine count": [int(priority_counts[priority]) for priority in priority_order],
        }
    )
    priority_chart = (
        alt.Chart(priority_chart)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Maintenance priority:N", sort=priority_order, axis=alt.Axis(labelColor="#A7B8AA", titleColor="#A7B8AA", grid=False)),
            y=alt.Y("Engine count:Q", axis=alt.Axis(labelColor="#A7B8AA", titleColor="#A7B8AA", gridColor="#264A35")),
            color=alt.Color(
                "Maintenance priority:N",
                scale=alt.Scale(domain=priority_order, range=["#d62728", "#ff7f0e", "#22C55E"]),
                legend=None,
            ),
            tooltip=["Maintenance priority", "Engine count"],
        )
        .properties(height=300)
        .configure(background="transparent")
        .configure_view(stroke=None)
    )
    st.altair_chart(priority_chart, width="stretch")

    st.subheader("Full fleet assessment")
    st.caption("Ranked by predicted RUL from lowest to highest; ties are ordered by engine ID.")
    display_assessment = assessment.copy()
    for col_name in (
        "Predicted remaining useful life (cycles)",
        "RUL interval lower (cycles)",
        "RUL interval upper (cycles)",
    ):
        display_assessment[col_name] = display_assessment[col_name].round(1)
    display_assessment["Maintenance priority"] = display_assessment[
        "Maintenance priority"
    ].map(with_priority_icon)
    st.dataframe(display_assessment, width="stretch", hide_index=True)
    st.download_button(
        "Download fleet assessment CSV",
        data=assessment.to_csv(index=False).encode("utf-8"),
        file_name="machineguard_fleet_assessment.csv",
        mime="text/csv",
    )

    st.subheader("Maintenance worklist")
    priority_filter = st.selectbox(
        "Filter by priority",
        ["All", "Critical", "High", "Monitor"],
        key="fleet_priority_filter",
    )
    if priority_filter == "All":
        worklist = assessment.copy()
    else:
        worklist = assessment[
            assessment["Maintenance priority"] == priority_filter
        ].copy()

    if worklist.empty:
        st.info(f"No engines currently match the {priority_filter} filter. Adjust the priority thresholds or choose All.")
    else:
        worklist_display = worklist.copy()
        for col_name in (
            "Predicted remaining useful life (cycles)",
            "RUL interval lower (cycles)",
            "RUL interval upper (cycles)",
        ):
            worklist_display[col_name] = worklist_display[col_name].round(1)
        st.caption(
            "Filtered engines remain ranked by predicted RUL from lowest to "
            "highest; ties are ordered by engine ID."
        )
        worklist_display["Maintenance priority"] = worklist_display[
            "Maintenance priority"
        ].map(with_priority_icon)
        st.dataframe(worklist_display, width="stretch", hide_index=True)
    st.download_button(
        "Download filtered worklist CSV",
        data=worklist.to_csv(index=False).encode("utf-8"),
        file_name="machineguard_filtered_worklist.csv",
        mime="text/csv",
        key="download_filtered_worklist",
    )

    st.subheader("Investigate an engine")
    engine_ids = sorted(telemetry["unit_number"].astype(int).unique().tolist())
    selected_engine_id = st.selectbox(
        "Engine ID",
        engine_ids,
        key="fleet_engine_selector",
    )
    engine_rows = (
        telemetry[telemetry["unit_number"] == selected_engine_id]
        .sort_values("time_in_cycles")
        .reset_index(drop=True)
    )
    if engine_rows.empty:
        st.info("This engine has no usable telemetry history to investigate.")
        return
    latest_row = engine_rows.iloc[-1]
    engine_assessment = assessment.loc[
        assessment["Engine ID"] == selected_engine_id
    ].iloc[0]
    latest_cycle = int(latest_row["time_in_cycles"])

    st.info(
        f"This estimate uses engine {selected_engine_id}'s latest available "
        f"observation at cycle {latest_cycle} ({len(engine_rows)} available rows)."
    )
    rul_col, cycle_col, priority_col = st.columns(3)
    rul_col.metric(
        "Predicted remaining useful life",
        f"{engine_assessment['Predicted remaining useful life (cycles)']:.1f} cycles",
    )
    cycle_col.metric("Latest observed cycle", latest_cycle)
    priority_col.metric("Configured priority", engine_assessment["Maintenance priority"])
    st.metric(
        "Conformal-style RUL interval",
        f"[{engine_assessment['RUL interval lower (cycles)']:.1f}, "
        f"{engine_assessment['RUL interval upper (cycles)']:.1f}] cycles",
    )
    priority_value = str(engine_assessment["Maintenance priority"])
    st.badge(
        f"Priority: {priority_value}",
        color=PRIORITY_BADGE_COLORS.get(priority_value, "gray"),
    )
    st.caption(
        "The interval is calibrated on 20 separate simulated training engines; "
        "it is an aggregate estimate with substantial uncertainty, not an "
        "individual-engine confidence guarantee."
    )

    readings = latest_row[RUL_OPERATING_COLUMNS + RUL_SENSOR_COLUMNS]
    readings_table = pd.DataFrame(
        {"Measurement": readings.index, "Latest reading": readings.values}
    )
    st.subheader("Latest operating settings and sensor readings")
    st.dataframe(readings_table, width="stretch", hide_index=True)

    st.subheader("Historical predicted-RUL trace")
    rul_cap = config["training_target_cap_cycles"]
    st.warning(
        f"The model was trained with RUL targets capped at {rul_cap} cycles. "
        "Predictions are subject to this training target cap and must not be "
        "interpreted as unrestricted remaining engine life."
    )
    st.info(
        "Each plotted point is an independent single-row prediction using "
        "that cycle's operating settings and sensors. The model is not a "
        "temporal sequence model; earlier observations are not inputs to a "
        "later point's prediction."
    )
    try:
        rul_history, error = predict_engine_rul_history(
            model, engine_rows, config["prediction_interval"]
        )
    except (ValueError, TypeError) as error:
        st.error(f"Could not calculate the historical RUL trace: {error}")
        return
    if error:
        st.error(f"Could not calculate the historical RUL trace: {error}")
    else:
        st.line_chart(
            rul_history,
            x="Observed cycle",
            y=["Interval lower (cycles)", "Predicted remaining useful life (cycles)", "Interval upper (cycles)"],
            x_label="Observed cycle",
            y_label="Predicted remaining useful life (cycles)",
            width="stretch",
            height=360,
            alt=(
                "Predicted remaining useful life by observed engine cycle; "
                "each point is an independent row prediction."
            ),
        )

    st.subheader("Engine telemetry trends")
    selected_sensors = st.multiselect(
        "Sensors to plot (select a manageable subset)",
        options=RUL_SENSOR_COLUMNS,
        default=RUL_SENSOR_COLUMNS[:3],
        key="fleet_sensor_selection",
    )
    if not selected_sensors:
        st.info("Select at least one sensor to display its telemetry trend.")
    else:
        st.line_chart(
            engine_rows.set_index("time_in_cycles")[selected_sensors],
            width="stretch",
            height=420,
        )
        st.caption(
            f"Showing {len(engine_rows)} available observations for engine "
            f"{selected_engine_id}. Sensor trends are descriptive and do not "
            "identify causes of a prediction or failure."
        )
    st.caption(
        f"Model: {config['selected_model']}. Estimates are simulations-based "
        "RUL outputs, not guarantees of remaining service life."
    )

    render_fleet_snapshot_save(
        assessment,
        config,
        critical_threshold,
        high_threshold,
    )


def render_fleet_snapshot_save(assessment, config, critical_threshold, high_threshold):
    """Save an explicit snapshot of the current fleet assessment."""
    st.subheader("Save fleet snapshot")
    st.caption(
        "Snapshots save fleet-level metrics and per-engine assessment results "
        "only. Raw telemetry and sensor readings are not stored."
    )

    priority_counts = (
        assessment["Maintenance priority"]
        .value_counts()
        .reindex(["Critical", "High", "Monitor"], fill_value=0)
    )
    rul_values = assessment[
        "Predicted remaining useful life (cycles)"
    ].astype(float)
    summary_metrics = {
        "engine_count": int(len(assessment)),
        "critical_count": int(priority_counts["Critical"]),
        "high_count": int(priority_counts["High"]),
        "monitor_count": int(priority_counts["Monitor"]),
        "mean_predicted_rul_cycles": float(rul_values.mean()),
        "median_predicted_rul_cycles": float(rul_values.median()),
        "minimum_predicted_rul_cycles": float(rul_values.min()),
        "maximum_predicted_rul_cycles": float(rul_values.max()),
        "critical_threshold_cycles": int(critical_threshold),
        "high_threshold_cycles": int(high_threshold),
    }

    with st.form("fleet_snapshot_save_form"):
        fleet_name = st.text_input(
            "Fleet name or identifier",
            max_chars=100,
            placeholder="e.g. North workshop",
        )
        save_snapshot = st.form_submit_button("Save current fleet assessment")

    if save_snapshot:
        engine_records = [
            {
                "engine_id": int(row["Engine ID"]),
                "latest_cycle": int(row["Latest observed cycle"]),
                "predicted_rul_cycles": float(
                    row["Predicted remaining useful life (cycles)"]
                ),
                "priority": str(row["Maintenance priority"]),
            }
            for _, row in assessment.iterrows()
        ]
        try:
            snapshot_id = fleet_history.save_snapshot(
                fleet_name=fleet_name,
                engine_records=engine_records,
                summary_metrics=summary_metrics,
                model_name=str(config["selected_model"]),
                model_fingerprint=fleet_history.fingerprint_file(RUL_MODEL_PATH),
                config_fingerprint=fleet_history.fingerprint_configuration(
                    RUL_CONFIG_PATH,
                    {
                        "critical_priority_threshold_cycles": int(
                            critical_threshold
                        ),
                        "high_priority_threshold_cycles": int(high_threshold),
                    },
                ),
            )
        except ValueError as error:
            st.error(str(error))
        except (OSError, sqlite3.Error):
            st.error(
                "Fleet history could not be saved. Check the local database "
                "configuration and available disk permissions."
            )
        else:
            st.session_state["fleet_history_notice"] = (
                f"Saved fleet snapshot {snapshot_id}."
            )
            st.rerun()


def render_fleet_snapshot_history():
    """Display saved snapshots, per-engine details, deletion, and comparisons."""
    st.header("Persistent fleet snapshots")

    try:
        snapshots = fleet_history.list_snapshots()
    except (OSError, sqlite3.Error, ValueError):
        st.error(
            "Fleet history could not be read. The local database may be "
            "unavailable or corrupted; current fleet assessment is unaffected."
        )
        return

    history_notice = st.session_state.pop("fleet_history_notice", None)
    if history_notice:
        st.success(history_notice)

    if not snapshots:
        st.info("No snapshots saved yet. Complete a fleet assessment, enter a fleet name, and save a snapshot to begin history.")
        return

    def snapshot_label(snapshot_id):
        snapshot = next(
            item for item in snapshots if item["snapshot_id"] == snapshot_id
        )
        return (
            f"{snapshot['created_at']} — {snapshot['fleet_name']} "
            f"({snapshot['engine_count']} engines, ID {snapshot_id})"
        )

    history_rows = []
    for snapshot in snapshots:
        metrics = snapshot["summary_metrics"]
        mean_rul = metrics.get("mean_predicted_rul_cycles")
        history_rows.append(
            {
                "Snapshot ID": snapshot["snapshot_id"],
                "Saved at (UTC)": snapshot["created_at"],
                "Fleet name": snapshot["fleet_name"],
                "Engines": snapshot["engine_count"],
                "Critical": metrics.get("critical_count"),
                "High": metrics.get("high_count"),
                "Monitor": metrics.get("monitor_count"),
                "Mean predicted RUL (cycles)": (
                    round(float(mean_rul), 1)
                    if isinstance(mean_rul, (int, float))
                    else mean_rul
                ),
            }
        )
    st.subheader("Snapshot history")
    st.dataframe(
        pd.DataFrame(history_rows),
        width="stretch",
        hide_index=True,
    )

    snapshot_ids = [item["snapshot_id"] for item in snapshots]
    selected_snapshot_id = st.selectbox(
        "Inspect saved snapshot",
        snapshot_ids,
        format_func=snapshot_label,
        key="fleet_snapshot_inspect",
    )
    try:
        selected_snapshot = fleet_history.get_snapshot(selected_snapshot_id)
    except (OSError, sqlite3.Error, ValueError):
        st.error("The selected snapshot could not be read from fleet history.")
        selected_snapshot = None

    if selected_snapshot is not None:
        st.subheader(f"Engine records: {selected_snapshot['fleet_name']}")
        st.dataframe(
            pd.DataFrame(selected_snapshot["engines"]),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Model: {selected_snapshot['model_name']}; "
            f"snapshot ID: {selected_snapshot['snapshot_id']}."
        )

        confirm_delete = st.checkbox(
            f"Confirm permanent deletion of snapshot {selected_snapshot_id}",
            key=f"fleet_snapshot_confirm_delete_{selected_snapshot_id}",
        )
        if st.button(
            "Delete selected snapshot",
            key="fleet_snapshot_delete_button",
        ):
            if not confirm_delete:
                st.warning("Confirm deletion before removing this snapshot.")
            else:
                try:
                    deleted = fleet_history.delete_snapshot(selected_snapshot_id)
                except (OSError, sqlite3.Error, ValueError):
                    st.error("The selected fleet snapshot could not be deleted.")
                else:
                    if deleted:
                        st.session_state["fleet_history_notice"] = (
                            f"Deleted fleet snapshot {selected_snapshot_id}."
                        )
                        st.rerun()

    if len(snapshots) < 2:
        st.info("Save at least two snapshots to compare fleet health over time.")
        return

    st.subheader("Compare snapshots")
    older_default_index = 1
    older_snapshot_id = st.selectbox(
        "Older snapshot",
        snapshot_ids,
        index=older_default_index,
        format_func=snapshot_label,
        key="fleet_snapshot_older",
    )
    newer_snapshot_id = st.selectbox(
        "Newer snapshot",
        snapshot_ids,
        index=0,
        format_func=snapshot_label,
        key="fleet_snapshot_newer",
    )
    if older_snapshot_id == newer_snapshot_id:
        st.warning("Choose two different snapshots to compare.")
        return

    try:
        comparison = fleet_history.compare_snapshots(
            older_snapshot_id,
            newer_snapshot_id,
        )
    except (LookupError, OSError, sqlite3.Error, ValueError):
        st.error("The selected snapshots could not be compared.")
        return

    if not comparison["model_comparable"]:
        st.warning(
            "These snapshots use different model or configuration fingerprints. "
            "The values are shown for reference, but this is not a direct "
            "like-for-like model comparison."
        )
    st.caption(
        "A predicted-RUL change is a change in model output, not proof of "
        "mechanical degradation or improvement."
    )
    older = comparison["older_snapshot"]
    newer = comparison["newer_snapshot"]
    count_columns = st.columns(2)
    count_columns[0].metric(
        "Older snapshot engines",
        older["engine_count"],
    )
    count_columns[1].metric(
        "Newer snapshot engines",
        newer["engine_count"],
        delta=newer["engine_count"] - older["engine_count"],
    )

    metric_labels = {
        "critical_count": "Critical engines",
        "high_count": "High engines",
        "monitor_count": "Monitor engines",
        "mean_predicted_rul_cycles": "Mean predicted RUL (cycles)",
        "median_predicted_rul_cycles": "Median predicted RUL (cycles)",
    }
    summary_comparison = []
    for key, label in metric_labels.items():
        old_value = older["summary_metrics"].get(key)
        new_value = newer["summary_metrics"].get(key)
        if "rul_cycles" in key:
            old_display = f"{float(old_value):.1f}" if isinstance(old_value, (int, float)) else "-"
            new_display = f"{float(new_value):.1f}" if isinstance(new_value, (int, float)) else "-"
        else:
            old_display = str(int(old_value)) if isinstance(old_value, (int, float)) else "-"
            new_display = str(int(new_value)) if isinstance(new_value, (int, float)) else "-"
        summary_comparison.append(
            {
                "Fleet metric": label,
                "Older snapshot": old_display,
                "Newer snapshot": new_display,
            }
        )
    st.dataframe(
        pd.DataFrame(summary_comparison),
        width="stretch",
        hide_index=True,
    )

    engine_comparison = pd.DataFrame(comparison["engine_comparisons"]).rename(
        columns={
            "engine_id": "Engine ID",
            "status": "Change classification",
            "older_predicted_rul_cycles": "Older predicted RUL (cycles)",
            "newer_predicted_rul_cycles": "Newer predicted RUL (cycles)",
            "predicted_rul_change_cycles": "Predicted RUL change (cycles)",
            "older_priority": "Older priority",
            "newer_priority": "Newer priority",
            "priority_changed": "Priority changed",
        }
    )
    for col_name in (
        "Older predicted RUL (cycles)",
        "Newer predicted RUL (cycles)",
        "Predicted RUL change (cycles)",
    ):
        if col_name in engine_comparison.columns:
            engine_comparison[col_name] = engine_comparison[col_name].round(1)
    st.dataframe(engine_comparison, width="stretch", hide_index=True)


st.set_page_config(page_title="MachineGuard", page_icon="", layout="wide")
inject_ui_theme()
render_hero_header()
render_sidebar_branding()

page = st.sidebar.radio(
    "Navigation",
    [
        "System Overview",
        "Individual Assessment",
        "Batch CSV Analysis",
        "About the Model",
        "RUL Estimation",
        "Fleet Health",
        "About and Limitations",
    ],
)
st.sidebar.divider()
st.sidebar.caption(
    "Educational prototype using simulated data. Not for real maintenance or "
    "safety decisions."
)

if page not in ("RUL Estimation", "Fleet Health", "About and Limitations"):
    try:
        with st.spinner("Loading saved failure model..."):
            model, config, evaluation = load_artifacts()
    except (FileNotFoundError, OSError, ValueError, EOFError, pickle.UnpicklingError):
        st.error(
            "MachineGuard could not load its model files. Check that the model, "
            "configuration, and evaluation report are valid, then run "
            "`python train_baseline.py` from the project folder."
        )
        st.stop()

    threshold = float(config["threshold"])
    input_features = config["input_features"]


if page == "System Overview":
    render_overview(evaluation)

elif page == "Individual Assessment":
    st.header("Individual Machine Assessment")
    st.write("Enter the current operating measurements.")
    col1, col2 = st.columns([1.25, 1])
    with col1:
        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"],
            help="Product quality variant: L (low), M (medium) or H (high).",
        )
        air_temp = st.number_input(
            "Air Temperature (K)",
            value=300.0,
            step=0.1,
            format="%.1f",
            help=range_help("Air temperature [K]"),
        )
        process_temp = st.number_input(
            "Process Temperature (K)",
            value=310.0,
            step=0.1,
            format="%.1f",
            help=range_help("Process temperature [K]"),
        )
    with col2:
        speed = st.number_input(
            "Rotational Speed (rpm)",
            value=1500.0,
            step=10.0,
            format="%.0f",
            help=range_help("Rotational speed [rpm]"),
        )
        torque = st.number_input(
            "Torque (Nm)",
            value=40.0,
            step=0.5,
            format="%.1f",
            help=range_help("Torque [Nm]"),
        )
        tool_wear = st.number_input(
            "Tool Wear (min)",
            value=100.0,
            step=1.0,
            format="%.0f",
            help=range_help("Tool wear [min]"),
        )
    st.image(str(MACHINE_DETAIL_IMAGE_PATH), caption="Industrial motor and rotating equipment reference")

    if st.button("Assess Machine", type="primary"):
        submitted = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }])
        machine_data, error = validate_machine_data(submitted, input_features)
        if error:
            st.error(error)
        else:
            show_out_of_range_warning(machine_data)
            scores, predictions = assess_machine(model, threshold, machine_data)
            st.subheader("Assessment Result")
            st.metric("Model score (uncalibrated)", f"{scores[0]:.4f}")
            st.progress(
                min(max(float(scores[0]), 0.0), 1.0),
                text=f"Score {scores[0]:.2f} vs decision threshold {threshold:.2f}",
            )
            threshold_position = min(max(float(threshold) * 100.0, 0.0), 100.0)
            st.html(
                f'<div class="mg-result-card"><div class="mg-risk-scale">'
                f'<div class="mg-risk-track"></div>'
                f'<div class="mg-risk-marker" style="left:{threshold_position:.2f}%"></div>'
                f'</div><div class="mg-range-labels"><span>0.00</span>'
                f'<span>Decision threshold {threshold:.4f}</span><span>1.00</span></div></div>'
            )
            if predictions[0] == 1:
                st.error("Failure-associated condition detected in this record")
            else:
                st.success("No failure-associated condition detected in this record")
            st.caption(
                f"Decision threshold: {threshold:.4f}. The score is not a "
                "calibrated failure probability or a forecast of future failure."
            )

elif page == "Batch CSV Analysis":
    st.header("Batch Machine Assessment")
    st.html(
        """
        <div class="mg-step-grid">
            <div class="mg-step-card">
                <div class="mg-step-num">Step 1</div>
                <p class="mg-step-text">Download the CSV template or prepare a file with the 6 required columns.</p>
            </div>
            <div class="mg-step-card">
                <div class="mg-step-num">Step 2</div>
                <p class="mg-step-text">Upload your CSV file for automated schema and range validation.</p>
            </div>
            <div class="mg-step-card">
                <div class="mg-step-num">Step 3</div>
                <p class="mg-step-text">Inspect flagged records and download the scored assessment CSV.</p>
            </div>
        </div>
        """
    )
    st.write(
        "Upload a CSV with the six operating features listed below. "
        "Each row is assessed independently as a current-record classification."
    )
    st.code(", ".join(input_features), language="text", wrap_lines=True)
    st.download_button(
        "Download example CSV template",
        data=sample_batch_template().to_csv(index=False).encode("utf-8"),
        file_name="machineguard_template.csv",
        mime="text/csv",
        help="Three example rows in the exact format this page expects.",
    )
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        if not uploaded_file.getvalue():
            st.error("The uploaded CSV is empty.")
        else:
            try:
                uploaded_data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeDecodeError,
                ValueError,
                OSError,
            ):
                st.error("The file could not be read as a CSV. Check its format and try again.")
            else:
                results = uploaded_data.copy()
                results.insert(0, "CSV row", np.arange(2, len(results) + 2))
                results["Validation status"] = "Valid"
                results["Model score (uncalibrated)"] = ""
                results["Assessment"] = ""

                duplicate_mask = uploaded_data.duplicated(subset=input_features, keep=False)
                valid_indices = []
                invalid_count = 0
                for position, row in uploaded_data.iterrows():
                    row_data = row.to_frame().T
                    machine_data, error = validate_machine_data(row_data, input_features)
                    if error:
                        invalid_count += 1
                        results.loc[position, "Validation status"] = "Invalid"
                        results.loc[position, "Assessment"] = error
                    else:
                        valid_indices.append(position)
                        if bool(duplicate_mask.iloc[position]):
                            results.loc[position, "Validation status"] = "Valid duplicate"

                if invalid_count:
                    st.warning(
                        f"{invalid_count} invalid row(s) were excluded from scoring. "
                        "Review the Validation status and Assessment columns."
                    )

                if valid_indices:
                    valid_data = validate_machine_data(
                        uploaded_data.loc[valid_indices], input_features
                    )[0]
                    show_out_of_range_warning(valid_data)
                    scores, predictions = assess_machine(model, threshold, valid_data)
                    for position, score, prediction in zip(valid_indices, scores, predictions):
                        results.loc[position, "Model score (uncalibrated)"] = f"{score:.4f}"
                        assessment = (
                            "Failure-associated condition detected" if prediction
                            else "No failure-associated condition detected"
                        )
                        results.loc[position, "Assessment"] = assessment

                    st.caption(
                        f"Threshold: {threshold:.4f}. Scores are not calibrated "
                        "failure probabilities."
                    )
                else:
                    st.error("No valid machine records remained for scoring. Check the required columns and numeric values, then try again.")

                col1, col2, col3 = st.columns(3)
                col1.metric("Records", len(results))
                col2.metric("Valid rows", len(valid_indices))
                col3.metric("Invalid rows", invalid_count)
                st.dataframe(results, width="stretch", hide_index=True)
                st.download_button(
                    "Download assessment results",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="machineguard_results.csv",
                    mime="text/csv",
                )

elif page == "RUL Estimation":
    render_rul_estimation()

elif page == "Fleet Health":
    render_fleet_health()

elif page == "About and Limitations":
    render_about_page()

else:
    st.header("About the Model")
    st.html(
        f"""
        <div class="mg-panel">
            <strong>Selected model:</strong> {evaluation['model_name']} &nbsp;•&nbsp;
            <strong>Dataset:</strong> {evaluation['dataset']} &nbsp;•&nbsp;
            <strong>Target:</strong> {config['target']}<br/>
            <strong>Threshold rule:</strong> {evaluation['threshold_selection_rule']}
            (<strong>{threshold:.6f}</strong>)<br/>
            <strong>Split strategy:</strong> {evaluation['split_strategy']}
        </div>
        """
    )

    st.subheader("Dataset and validation summary")
    record_counts = evaluation["record_counts"]
    class_dist = evaluation["class_distribution"]
    split_rows = []
    for split_key, label in (
        ("training", "Training (70%)"),
        ("validation", "Validation (15%)"),
        ("test", "Test (15%)"),
        ("total", "Total"),
    ):
        dist_key = "overall" if split_key == "total" else split_key
        dist = class_dist.get(dist_key, {})
        no_fail = int(dist.get("0", 0))
        fail = int(dist.get("1", 0))
        total_n = int(record_counts.get(split_key, no_fail + fail))
        fail_rate = (fail / total_n * 100.0) if total_n > 0 else 0.0
        split_rows.append(
            {
                "Partition": label,
                "Records": total_n,
                "No failure (0)": no_fail,
                "Failure (1)": fail,
                "Failure rate": f"{fail_rate:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)
    st.caption(
        f"Validation Average Precision: {evaluation['validation_average_precision']:.4f} | "
        f"Validation F1 at selected threshold: {evaluation['validation_f1']:.4f}"
    )

    st.subheader("Final test performance")
    threshold_metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ]
    ranking_metrics = [
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "Average Precision"),
    ]
    threshold_cols = st.columns(len(threshold_metrics))
    for col, (key, label) in zip(threshold_cols, threshold_metrics):
        col.metric(label, f"{evaluation['test_metrics'][key]:.4f}")
    ranking_cols = st.columns(len(ranking_metrics))
    for col, (key, label) in zip(ranking_cols, ranking_metrics):
        col.metric(label, f"{evaluation['test_metrics'][key]:.4f}")
    st.caption("Precision, recall and F1 use the validation-selected threshold. ROC-AUC and Average Precision use model scores.")

    matrix_info = evaluation["confusion_matrix"]
    matrix = pd.DataFrame(
        matrix_info["rows_actual_columns_predicted"],
        index=["Actual: No failure", "Actual: Failure"],
        columns=["Predicted: No failure", "Predicted: Failure"],
    )
    st.subheader("Confusion matrix")
    st.dataframe(matrix, width="stretch")

    st.subheader("Validation model comparison")
    comparison_df = pd.DataFrame(evaluation["model_comparison"]).rename(
        columns={
            "model_name": "Model",
            "validation_average_precision": "Validation Average Precision",
        }
    )
    comparison_df["Validation Average Precision"] = comparison_df[
        "Validation Average Precision"
    ].round(4)
    st.dataframe(comparison_df, width="stretch", hide_index=True)
    if evaluation["feature_importance"]:
        st.subheader("Model feature importance")
        st.caption("Importance describes model behavior on this dataset; it does not establish physical causation.")
        importance_df = pd.DataFrame(evaluation["feature_importance"]).rename(
            columns={"feature": "Transformed feature", "importance": "Relative importance"}
        )
        importance_df["Relative importance"] = importance_df["Relative importance"].round(4)
        st.dataframe(importance_df, width="stretch", hide_index=True)

    st.warning(
        "AI4I 2020 is synthetic. MachineGuard classifies failure-associated "
        "conditions in the recorded row; it does not predict future failure "
        "timing or remaining useful life. Test results on this dataset do not "
        "establish performance on real industrial machines. This educational "
        "prototype is not a certified safety system."
    )
