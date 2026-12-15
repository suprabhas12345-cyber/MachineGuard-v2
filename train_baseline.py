"""Train and evaluate the MachineGuard AI4I baseline models."""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ai4i2020.csv"
MODEL_DIR = BASE_DIR / "models"
RANDOM_SEED = 42
DATASET_NAME = "UCI AI4I 2020 Predictive Maintenance Dataset"
TARGET_NAME = "Machine failure"
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURES = ["Type"]
INPUT_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXCLUDED_COLUMNS = [
    "UDI", "Product ID", TARGET_NAME, "TWF", "HDF", "PWF", "OSF", "RNF"
]
SPLIT_STRATEGY = (
    "Two-stage stratified random row split: 70% train, 15% validation, "
    "15% test; random_state=42. This is not a chronological holdout."
)
THRESHOLD_RULE = "Threshold maximizing validation-set F1 for the selected model"


def create_pipeline(classifier):
    """Create a leakage-safe preprocessing and classifier pipeline."""
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            CATEGORICAL_FEATURES,
        ),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def class_counts(labels):
    """Return JSON-safe class counts with stable string keys."""
    counts = labels.value_counts().sort_index()
    return {str(int(label)): int(count) for label, count in counts.items()}


def package_versions():
    names = ["pandas", "scikit-learn", "joblib", "streamlit"]
    installed = {}
    for name in names:
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = "unknown"
    return {"python": platform.python_version(), **installed}


def get_feature_importance(model):
    """Return transformed-feature importances when the estimator supports them."""
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "feature_importances_"):
        return []

    preprocessor = model.named_steps["preprocessor"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    return [
        {"feature": str(name), "importance": float(value)}
        for name, value in sorted(
            zip(transformed_names, importances),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required_columns = set(INPUT_FEATURES + EXCLUDED_COLUMNS)
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    X = df[INPUT_FEATURES].copy()
    y = df[TARGET_NAME].astype(int)

    print("Dataset shape:", df.shape)
    print("Class distribution:", class_counts(y))

    # Preserve the established 70/15/15 stratified random row split.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.17647,
        random_state=RANDOM_SEED,
        stratify=y_train_val,
    )

    print("\nTraining records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    models = {
        "Dummy Prior Baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(
            random_state=RANDOM_SEED, max_iter=1000
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_SEED, max_depth=5
        ),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_SEED, n_estimators=100
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_SEED
        ),
    }

    trained_models = {}
    comparison = []
    for name, classifier in models.items():
        pipeline = create_pipeline(classifier)
        pipeline.fit(X_train, y_train)
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        validation_ap = float(average_precision_score(y_val, val_scores))
        trained_models[name] = pipeline
        comparison.append({"model_name": name, "validation_average_precision": validation_ap})
        print(f"{name}: Validation Average Precision = {validation_ap:.4f}")

    comparison.sort(key=lambda item: item["validation_average_precision"], reverse=True)
    print("\nValidation comparison:")
    print(pd.DataFrame(comparison).to_string(index=False))

    best_name = comparison[0]["model_name"]
    best_model = trained_models[best_name]
    val_scores = best_model.predict_proba(X_val)[:, 1]

    precision_curve, recall_curve, thresholds = precision_recall_curve(y_val, val_scores)
    f1_values = (
        2 * precision_curve[:-1] * recall_curve[:-1]
        / (precision_curve[:-1] + recall_curve[:-1] + 1e-10)
    )
    best_index = int(f1_values.argmax())
    best_threshold = float(thresholds[best_index])
    validation_f1 = float(f1_values[best_index])
    validation_ap = float(average_precision_score(y_val, val_scores))

    # The test partition is used once for final reporting, never for selection.
    test_scores = best_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_scores >= best_threshold).astype(int)
    test_metrics = {
        "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "average_precision": float(average_precision_score(y_test, test_scores)),
    }
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1]).tolist()

    evaluation = {
        "model_name": best_name,
        "dataset": DATASET_NAME,
        "target": TARGET_NAME,
        "record_counts": {
            "training": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
            "total": int(len(df)),
        },
        "class_distribution": {
            "overall": class_counts(y),
            "training": class_counts(y_train),
            "validation": class_counts(y_val),
            "test": class_counts(y_test),
        },
        "validation_average_precision": validation_ap,
        "selected_threshold": best_threshold,
        "threshold_selection_rule": THRESHOLD_RULE,
        "validation_f1": validation_f1,
        "test_metrics": test_metrics,
        "confusion_matrix": {
            "labels": ["no_failure", "failure"],
            "rows_actual_columns_predicted": matrix,
        },
        "feature_importance": get_feature_importance(best_model),
        "model_comparison": comparison,
        "random_seed": RANDOM_SEED,
        "split_strategy": SPLIT_STRATEGY,
        "package_versions": package_versions(),
    }

    config = {
        "model_name": best_name,
        "threshold": best_threshold,
        "threshold_selection_rule": THRESHOLD_RULE,
        "dataset": DATASET_NAME,
        "target": TARGET_NAME,
        "input_features": INPUT_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "random_state": RANDOM_SEED,
        "split_strategy": SPLIT_STRATEGY,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "machineguard_pipeline.joblib")
    (MODEL_DIR / "model_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (MODEL_DIR / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )

    print("\nSelected model:", best_name)
    print(f"Validation Average Precision: {validation_ap:.4f}")
    print(f"Selected threshold: {best_threshold:.6f}")
    print(f"Validation F1: {validation_f1:.4f}")
    print("\n--- FINAL TEST RESULTS ---")
    for metric_name, value in test_metrics.items():
        print(f"{metric_name.replace('_', ' ').title()}: {value:.4f}")
    print("Confusion matrix (actual rows, predicted columns):")
    print(matrix)
    print("\nSaved model, config, and evaluation report in:", MODEL_DIR)


if __name__ == "__main__":
    main()
