"""
DM-08 Email Spam Detection
Reproducible experiments for baseline classification and feature-quality analysis.

Run from the repository root:
    python src/run_project.py

The script preserves the first-submission report and writes the current run summary
to report/run_summary.md.
"""

from pathlib import Path
from datetime import datetime, timezone
from contextlib import redirect_stdout
import json
import platform
import re
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "03_Datasets"
DATA_PATH = DATA_DIR / "spambase.data"
NAMES_PATH = DATA_DIR / "spambase.names"

RESULTS_DIR = ROOT / "04_Results"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = ROOT / "05_Figures"
PREDICTION_DIR = RESULTS_DIR / "predictions"
CONFIG_DIR = RESULTS_DIR / "config"
LOG_DIR = RESULTS_DIR / "logs"
REPORT_DIR = RESULTS_DIR

for folder in (
    TABLE_DIR,
    FIGURE_DIR,
    PREDICTION_DIR,
    CONFIG_DIR,
    LOG_DIR,
    REPORT_DIR,
):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
MISSING_LEVELS = [10, 30, 50]
NOISE_LEVELS = [10, 30, 50]


class Tee:
    """Write console output to both the terminal and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def load_feature_names():
    """Read the 57 feature names from the accompanying UCI names file."""
    if not NAMES_PATH.exists():
        raise FileNotFoundError(f"Feature-name file not found: {NAMES_PATH}")

    names_text = NAMES_PATH.read_text(encoding="latin-1")
    names = re.findall(
        r"^\s*([^\s:]+)\s*:\s*continuous",
        names_text,
        flags=re.MULTILINE,
    )

    if len(names) != 57:
        raise ValueError(
            f"Expected 57 feature names in {NAMES_PATH}, found {len(names)}. "
            "Please check spambase.names."
        )

    return names + ["spam"]


def load_data():
    """Load and validate the Spambase dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download and extract the UCI Spambase dataset into the dataset folder."
        )

    data = pd.read_csv(
        DATA_PATH,
        header=None,
        names=load_feature_names(),
    )
    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)

    if data.shape[1] != 58:
        raise ValueError(f"Expected 58 columns, found {data.shape[1]}.")

    if data["spam"].isna().any():
        raise ValueError("The target column contains missing or non-numeric values.")

    if not set(data["spam"].unique()).issubset({0, 1}):
        raise ValueError("Target column must contain only 0 and 1.")

    return data


def build_models():
    """Create the two baseline machine-learning pipelines."""
    logistic = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    random_forest = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=250,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": logistic,
        "Random Forest": random_forest,
    }


def calculate_metrics(
    model,
    X_test,
    y_test,
    model_name,
    experiment,
    level,
    prediction_records,
):
    """Calculate metrics and retain row-level predictions for reproducibility."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    for row_index, actual, predicted, probability in zip(
        X_test.index,
        y_test.to_numpy(),
        predictions,
        probabilities,
    ):
        prediction_records.append(
            {
                "test_row_index": int(row_index),
                "model": model_name,
                "experiment": experiment,
                "level": level,
                "actual_label": int(actual),
                "predicted_label": int(predicted),
                "spam_probability": float(probability),
            }
        )

    return {
        "model": model_name,
        "experiment": experiment,
        "level": level,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def markdown_table(dataframe):
    """Convert a DataFrame to a consistently formatted Markdown table."""
    if dataframe.empty:
        return "_No data available._"

    headers = [str(column) for column in dataframe.columns]

    def format_value(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)

    def clean(value):
        return value.replace("|", r"\|").replace("\n", " ")

    rows = [
        [clean(format_value(value)) for value in row]
        for row in dataframe.itertuples(index=False, name=None)
    ]
    header_line = "| " + " | ".join(clean(value) for value in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator] + row_lines)


def save_environment_metadata():
    """Save the runtime and package versions used for this experiment."""
    metadata = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "matplotlib_version": plt.matplotlib.__version__,
        "seaborn_version": sns.__version__,
        "scikit_learn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }

    (CONFIG_DIR / "environment.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )
    return metadata


def save_experiment_config():
    """Save the settings needed to understand and reproduce the experiments."""
    config = {
        "project": "DM-08 Email Spam Detection",
        "dataset": "UCI Spambase",
        "dataset_file": "dataset/spambase.data",
        "feature_names_file": "dataset/spambase.names",
        "target_column": "spam",
        "target_labels": {"0": "Non-spam", "1": "Spam"},
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "split": {
            "method": "train_test_split",
            "stratified": True,
            "training_fraction": 1 - TEST_SIZE,
            "test_fraction": TEST_SIZE,
        },
        "models": {
            "Logistic Regression": {
                "imputation": "median",
                "scaling": "StandardScaler",
                "max_iter": 2000,
                "random_state": RANDOM_STATE,
            },
            "Random Forest": {
                "imputation": "median",
                "n_estimators": 250,
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            },
        },
        "missing_value_experiment": {
            "levels_percent": MISSING_LEVELS,
            "corruption_scope": "random feature cells in test set only",
            "imputation": "median learned within each model pipeline from training data",
        },
        "unreliable_value_experiment": {
            "levels_percent": NOISE_LEVELS,
            "corruption_scope": "random feature cells in test set only",
            "noise_distribution": "Gaussian",
            "noise_mean": 0,
            "noise_scale": "training-set standard deviation per feature",
        },
        "metrics": [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
        ],
    }

    (CONFIG_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )


def save_dataset_analysis(df, X, y):
    """Save dataset summary, class distribution, and duplicate-record analysis."""
    missing_by_column = df.isna().sum()
    summary = pd.DataFrame(
        {
            "data_type": df.dtypes.astype(str),
            "missing_values": missing_by_column,
            "missing_percent": (
                missing_by_column / len(df) * 100
            ).round(3),
            "unique_values": df.nunique(dropna=True),
        }
    )
    summary.to_csv(
        TABLE_DIR / "dataset_feature_summary.csv",
        index=True,
    )

    class_counts = y.value_counts().sort_index()
    class_summary = pd.DataFrame(
        {
            "class": ["Non-spam (0)", "Spam (1)"],
            "count": [
                int(class_counts.get(0, 0)),
                int(class_counts.get(1, 0)),
            ],
            "percentage": [
                round(class_counts.get(0, 0) / len(y) * 100, 2),
                round(class_counts.get(1, 0) / len(y) * 100, 2),
            ],
        }
    )
    class_summary.to_csv(
        TABLE_DIR / "class_distribution.csv",
        index=False,
    )

    duplicate_count = int(df.duplicated().sum())
    duplicate_summary = pd.DataFrame(
        [
            {
                "total_records": int(len(df)),
                "duplicate_records_after_first_occurrence": duplicate_count,
                "unique_records": int(len(df) - duplicate_count),
                "duplicates_removed": 0,
                "handling": "Duplicates retained; no records were removed.",
            }
        ]
    )
    duplicate_summary.to_csv(
        TABLE_DIR / "duplicate_record_analysis.csv",
        index=False,
    )

    return class_summary, class_counts, duplicate_summary


def save_initial_figures(class_summary, X):
    """Generate dataset-level visualizations."""
    sns.set_theme()

    plt.figure(figsize=(6, 4))
    sns.barplot(data=class_summary, x="class", y="count")
    plt.title("Class Distribution")
    plt.xlabel("Email class")
    plt.ylabel("Number of emails")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "class_distribution.png",
        dpi=160,
    )
    plt.close()

    missing_counts = X.isna().sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 4))
    missing_counts.head(15).plot(kind="bar")
    plt.title("Missing Values in Features (Top 15)")
    plt.ylabel("Missing cell count")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "missing_values.png",
        dpi=160,
    )
    plt.close()


def save_split_indices(X_train, X_test):
    """Save original dataset row indices assigned to train and test partitions."""
    split_rows = []

    for row_index in X_train.index:
        split_rows.append(
            {
                "original_row_index": int(row_index),
                "partition": "train",
            }
        )

    for row_index in X_test.index:
        split_rows.append(
            {
                "original_row_index": int(row_index),
                "partition": "test",
            }
        )

    pd.DataFrame(split_rows).sort_values(
        "original_row_index"
    ).to_csv(
        TABLE_DIR / "data_split_indices.csv",
        index=False,
    )


def save_baseline_reports_and_figures(fitted_models, X_test, y_test):
    """Save classification reports and baseline confusion matrices."""
    for name, model in fitted_models.items():
        predictions = model.predict(X_test)
        safe_name = name.lower().replace(" ", "_")

        report = classification_report(
            y_test,
            predictions,
            target_names=["Non-spam", "Spam"],
            zero_division=0,
        )
        (REPORT_DIR / f"{safe_name}_classification_report.txt").write_text(
            report,
            encoding="utf-8",
        )

        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Non-spam", "Spam"],
            yticklabels=["Non-spam", "Spam"],
        )
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        plt.savefig(
            FIGURE_DIR / f"{safe_name}_confusion_matrix.png",
            dpi=160,
        )
        plt.close()


def save_feature_importance(fitted_models, feature_names):
    """Save Random Forest feature importance values and plot the top 15."""
    rf = fitted_models["Random Forest"].named_steps["model"]
    importances = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": rf.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importances.to_csv(
        TABLE_DIR / "random_forest_feature_importance.csv",
        index=False,
    )

    plt.figure(figsize=(9, 7))
    sns.barplot(
        data=importances.head(15),
        x="importance",
        y="feature",
    )
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / "top_feature_importance.png",
        dpi=160,
    )
    plt.close()


def generate_run_summary(
    df,
    X,
    class_counts,
    duplicate_summary,
    results_df,
):
    """Create a run-specific Markdown summary without overwriting first submission."""
    baseline = results_df[
        results_df["experiment"] == "Baseline"
    ].copy()
    best_row = baseline.sort_values(
        "f1",
        ascending=False,
    ).iloc[0]

    baseline_table = baseline[
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
    ].copy()
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]
    baseline_table[metric_columns] = baseline_table[metric_columns].round(4)

    all_results_table = results_df.copy()
    all_results_table[metric_columns] = all_results_table[
        metric_columns
    ].round(4)

    duplicate_count = int(
        duplicate_summary.iloc[0][
            "duplicate_records_after_first_occurrence"
        ]
    )

    report_lines = [
        "# DM-08: Email Spam Detection",
        "",
        "## 1. Project objective",
        (
            "This project classifies email messages as spam or non-spam and "
            "investigates how missing and unreliable feature values affect "
            "classification performance."
        ),
        "",
        "## 2. Dataset overview",
        "- Dataset: UCI Spambase.",
        f"- Number of records: **{len(df)}**.",
        f"- Number of input features: **{X.shape[1]}**.",
        f"- Number of columns including target: **{df.shape[1]}**.",
        f"- Original missing cells detected: **{int(df.isna().sum().sum())}**.",
        f"- Non-spam records: **{int(class_counts.get(0, 0))}**.",
        f"- Spam records: **{int(class_counts.get(1, 0))}**.",
        f"- Duplicate records after first occurrences: **{duplicate_count}**.",
        "- Target: `spam` (0 = non-spam, 1 = spam).",
        "",
        "## 3. Methodology",
        (
            "The dataset was split into training and test sets using an "
            "80/20 stratified split and random state 42. Logistic Regression "
            "uses median imputation and feature standardization. Random Forest "
            "uses median imputation and 250 trees. Imputation is fitted within "
            "each training pipeline."
        ),
        "",
        "The missing-value and unreliable-value experiments modify randomly "
        "selected feature cells in the test set only. Missing cells are handled "
        "by the fitted median imputer. Unreliable values are perturbed using "
        "Gaussian noise with mean zero and feature-specific standard deviations "
        "estimated from the training data. The percentages indicate the share "
        "of feature cells affected, not the magnitude of the noise.",
        "",
        "## 4. Baseline results",
        markdown_table(baseline_table),
        "",
        (
            f"Best baseline by F1 in this run: **{best_row['model']}** "
            f"(F1 = **{best_row['f1']:.4f}**)."
        ),
        "",
        "## 5. Experimental results",
        markdown_table(all_results_table),
        "",
        "## 6. Interpretation and limitations",
        (
            "Performance generally decreases as the proportion of missing or "
            "unreliable feature cells increases. The two models do not behave "
            "identically across all metrics and corruption levels; therefore, "
            "model comparisons should consider more than accuracy alone."
        ),
        "",
        (
            "The experiments use one stratified hold-out split and synthetic "
            "cell-level corruption. The dataset contains duplicate records, "
            "which were retained. Because a random split can place duplicate "
            "records in both partitions, the reported hold-out performance may "
            "be optimistic. Repeated or group-aware evaluation would be useful "
            "future work."
        ),
        "",
        "## 7. Generated outputs",
        "- `results/tables/model_experiment_results.csv`",
        "- `results/predictions/experiment_predictions.csv`",
        "- `results/tables/data_split_indices.csv`",
        "- `results/tables/duplicate_record_analysis.csv`",
        "- `results/config/experiment_config.json`",
        "- `results/config/environment.json`",
        "- `results/logs/run_log.txt`",
        "- `results/figures/`",
        "",
        "## 8. Dataset attribution",
        (
            "Spambase, UCI Machine Learning Repository. Hopkins, M., Reeber, "
            "E., Forman, G., and others (1999). DOI: 10.24432/C53G6X. "
            "Dataset source: https://archive.ics.uci.edu/dataset/94"
        ),
        "",
    ]

    summary_path = REPORT_DIR / "run_summary.md"
    summary_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )
    return summary_path


def run_experiment():
    print("=" * 65)
    print("DM-08 | EMAIL SPAM DETECTION")
    print("=" * 65)

    environment = save_environment_metadata()
    save_experiment_config()

    df = load_data()
    X = df.drop(columns="spam")
    y = df["spam"].astype(int)

    class_summary, class_counts, duplicate_summary = save_dataset_analysis(
        df,
        X,
        y,
    )

    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Features: {X.shape[1]}")
    print(f"Missing cells in original data: {int(df.isna().sum().sum())}")
    print("Class counts:")
    print(class_summary.to_string(index=False))
    print("Duplicate record analysis:")
    print(duplicate_summary.to_string(index=False))
    print("Environment:")
    print(json.dumps(environment, indent=2))

    save_initial_figures(class_summary, X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    save_split_indices(X_train, X_test)

    models = build_models()
    fitted_models = {}
    results = []
    prediction_records = []

    # Baseline models
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        results.append(
            calculate_metrics(
                model,
                X_test,
                y_test,
                name,
                "Baseline",
                "0%",
                prediction_records,
            )
        )
        print(f"Baseline trained: {name}")

    # Test-time missing-feature experiments.
    # Models are trained on original training data; only test feature values
    # are masked. The fitted pipeline imputes with training-set medians.
    rng = np.random.default_rng(RANDOM_STATE)

    for percent in MISSING_LEVELS:
        X_corrupted = X_test.copy()
        mask = rng.random(X_corrupted.shape) < (percent / 100)
        X_corrupted = X_corrupted.mask(mask)

        for name, model in fitted_models.items():
            results.append(
                calculate_metrics(
                    model,
                    X_corrupted,
                    y_test,
                    name,
                    "Random missing values",
                    f"{percent}%",
                    prediction_records,
                )
            )

    # Test-time unreliable-feature experiments.
    # Selected test cells receive Gaussian noise scaled by each feature's
    # standard deviation calculated from the training partition.
    train_std = X_train.std().replace(0, 1).fillna(1)

    for percent in NOISE_LEVELS:
        X_noisy = X_test.copy()
        mask = rng.random(X_noisy.shape) < (percent / 100)
        noise = rng.normal(
            loc=0,
            scale=train_std.to_numpy(),
            size=X_noisy.shape,
        )

        noisy_values = X_noisy.to_numpy(dtype=float)
        noisy_values[mask] = noisy_values[mask] + noise[mask]
        X_noisy = pd.DataFrame(
            noisy_values,
            columns=X_test.columns,
            index=X_test.index,
        )

        for name, model in fitted_models.items():
            results.append(
                calculate_metrics(
                    model,
                    X_noisy,
                    y_test,
                    name,
                    "Noisy/unreliable values",
                    f"{percent}%",
                    prediction_records,
                )
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        TABLE_DIR / "model_experiment_results.csv",
        index=False,
    )

    predictions_df = pd.DataFrame(prediction_records)
    predictions_df.to_csv(
        PREDICTION_DIR / "experiment_predictions.csv",
        index=False,
    )

    print("\nExperiment results:")
    print(results_df.round(4).to_string(index=False))
    print(
        "\nPrediction records saved: "
        f"{len(predictions_df)} rows"
    )
    print(
        "Unique experiment/model combinations: "
        f"{predictions_df[['model', 'experiment', 'level']].drop_duplicates().shape[0]}"
    )

    save_baseline_reports_and_figures(
        fitted_models,
        X_test,
        y_test,
    )
    save_feature_importance(fitted_models, X.columns)

    summary_path = generate_run_summary(
        df,
        X,
        class_counts,
        duplicate_summary,
        results_df,
    )

    print("\nCompleted successfully.")
    print(f"Report: {summary_path}")
    print(f"Tables: {TABLE_DIR}")
    print(f"Predictions: {PREDICTION_DIR}")
    print(f"Configuration: {CONFIG_DIR}")
    print(f"Logs: {LOG_DIR}")
    print(f"Figures: {FIGURE_DIR}")


def main():
    log_path = LOG_DIR / "run_log.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        tee = Tee(sys.stdout, log_file)
        with redirect_stdout(tee):
            print(f"Run started: {datetime.now(timezone.utc).isoformat()}")
            run_experiment()
            print(f"Run finished: {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()
