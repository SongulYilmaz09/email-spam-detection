"""
DM-08 Email Spam Detection
Dataset analysis, preprocessing, baseline models, missing/unreliable-feature
experiments, saved predictions/labels, tables, figures, and report.

Run from the repository root:
    python 02_Code/run_project.py
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "03_Datasets" / "spambase.data"
NAMES_PATH = ROOT / "03_Datasets" / "spambase.names"
TABLE_DIR = ROOT / "04_Results" / "tables"
PRED_DIR = ROOT / "04_Results" / "predictions"
FIGURE_DIR = ROOT / "05_Figures"
REPORT_DIR = ROOT / "01_Report"

for folder in (TABLE_DIR, PRED_DIR, FIGURE_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_feature_names():
    """Read the 57 feature names from the accompanying UCI names file."""
    text = NAMES_PATH.read_text(encoding="latin-1")
    names = re.findall(
        r"^\s*([^\s:]+)\s*:\s*continuous",
        text,
        flags=re.MULTILINE
    )
    if len(names) != 57:
        raise ValueError(
            f"Expected 57 feature names in {NAMES_PATH}, found {len(names)}. "
            "Please check spambase.names."
        )
    return names + ["spam"]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Ensure spambase.data and spambase.names are in 03_Datasets/."
        )
    columns = load_feature_names()
    data = pd.read_csv(DATA_PATH, header=None, names=columns)
    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)

    if data.shape[1] != 58:
        raise ValueError(f"Expected 58 columns, found {data.shape[1]}.")
    if not set(data["spam"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Target column must contain only 0 and 1.")
    return data


def build_models():
    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
    ])
    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=250,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])
    return {
        "Logistic Regression": logistic,
        "Random Forest": random_forest
    }


def evaluate_experiment(model, X_test, y_test, model_name, experiment, level):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics_row = {
        "model": model_name,
        "experiment": experiment,
        "level": level,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    pred_rows = pd.DataFrame({
        "sample_index": y_test.index,
        "model": model_name,
        "experiment": experiment,
        "level": level,
        "actual_label": y_test.to_numpy(),
        "predicted_label": predictions,
        "spam_probability": probabilities
    })
    return metrics_row, pred_rows


def main():
    print("=" * 65)
    print("DM-08 | EMAIL SPAM DETECTION")
    print("=" * 65)

    df = load_data()
    X = df.drop(columns="spam")
    y = df["spam"].astype(int)

    missing_by_column = df.isna().sum()
    summary = pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_values": missing_by_column,
        "missing_percent": (missing_by_column / len(df) * 100).round(3),
        "unique_values": df.nunique(dropna=True)
    })
    summary.to_csv(TABLE_DIR / "dataset_feature_summary.csv")

    class_counts = y.value_counts().sort_index()
    class_summary = pd.DataFrame({
        "class": ["Non-spam (0)", "Spam (1)"],
        "count": [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))],
        "percentage": [
            round(class_counts.get(0, 0) / len(y) * 100, 2),
            round(class_counts.get(1, 0) / len(y) * 100, 2)
        ]
    })
    class_summary.to_csv(TABLE_DIR / "class_distribution.csv", index=False)

    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Features: {X.shape[1]}")
    print(f"Missing cells in original data: {int(df.isna().sum().sum())}")
    print("Class counts:")
    print(class_summary.to_string(index=False))

    sns.set_theme()
    plt.figure(figsize=(6, 4))
    sns.barplot(data=class_summary, x="class", y="count")
    plt.title("Class Distribution")
    plt.xlabel("Email class")
    plt.ylabel("Number of emails")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "class_distribution.png", dpi=160)
    plt.close()

    missing_counts = X.isna().sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 4))
    missing_counts.head(15).plot(kind="bar")
    plt.title("Missing Values in Features (Top 15)")
    plt.ylabel("Missing cell count")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "missing_values.png", dpi=160)
    plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    models = build_models()
    fitted_models = {}
    results = []
    all_predictions = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        m_row, p_rows = evaluate_experiment(
            model, X_test, y_test, name, "Baseline", "0%"
        )
        results.append(m_row)
        all_predictions.append(p_rows)
        print(f"Baseline trained: {name}")

    rng = np.random.default_rng(RANDOM_STATE)
    missing_levels = [10, 30, 50]
    for percent in missing_levels:
        X_corrupted = X_test.copy()
        mask = rng.random(X_corrupted.shape) < (percent / 100)
        X_corrupted = X_corrupted.mask(mask)
        for name, model in fitted_models.items():
            m_row, p_rows = evaluate_experiment(
                model, X_corrupted, y_test, name, "Random missing values",
                f"{percent}%"
            )
            results.append(m_row)
            all_predictions.append(p_rows)

    noise_levels = [10, 30, 50]
    train_std = X_train.std().replace(0, 1).fillna(1)
    for percent in noise_levels:
        X_noisy = X_test.copy()
        mask = rng.random(X_noisy.shape) < (percent / 100)
        noise = rng.normal(
            loc=0,
            scale=train_std.to_numpy(),
            size=X_noisy.shape
        )
        noisy_values = X_noisy.to_numpy(dtype=float)
        noisy_values[mask] = noisy_values[mask] + noise[mask]
        X_noisy = pd.DataFrame(
            noisy_values, columns=X_test.columns, index=X_test.index
        )
        for name, model in fitted_models.items():
            m_row, p_rows = evaluate_experiment(
                model, X_noisy, y_test, name, "Noisy/unreliable values",
                f"{percent}%"
            )
            results.append(m_row)
            all_predictions.append(p_rows)

    results_df = pd.DataFrame(results)
    results_df.to_csv(TABLE_DIR / "model_experiment_results.csv", index=False)

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    predictions_df.to_csv(
        PRED_DIR / "experiment_predictions_and_labels.csv", index=False
    )

    print("\nExperiment results:")
    print(results_df.round(4).to_string(index=False))

    for name, model in fitted_models.items():
        predictions = model.predict(X_test)
        safe_name = name.lower().replace(" ", "_")
        report = classification_report(
            y_test, predictions, target_names=["Non-spam", "Spam"], zero_division=0
        )
        (REPORT_DIR / f"{safe_name}_classification_report.txt").write_text(
            report, encoding="utf-8"
        )
        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Non-spam", "Spam"],
            yticklabels=["Non-spam", "Spam"]
        )
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"{safe_name}_confusion_matrix.png", dpi=160)
        plt.close()

    rf = fitted_models["Random Forest"].named_steps["model"]
    importances = pd.DataFrame({
        "feature": X.columns,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)
    importances.to_csv(TABLE_DIR / "random_forest_feature_importance.csv", index=False)

    plt.figure(figsize=(9, 7))
    sns.barplot(
        data=importances.head(15),
        x="importance", y="feature"
    )
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "top_feature_importance.png", dpi=160)
    plt.close()

    baseline = results_df[results_df["experiment"] == "Baseline"].copy()
    best_row = baseline.sort_values("f1", ascending=False).iloc[0]
    missing_original = int(df.isna().sum().sum())
    report_lines = [
        "# DM-08: Email Spam Detection",
        "",
        "## 1. Project objective",
        "The project classifies email messages as spam or non-spam and examines "
        "how missing or unreliable feature values affect classification performance.",
        "",
        "## 2. Dataset overview",
        "- Source file: `03_Datasets/spambase.data` (UCI Spambase).",
        f"- Number of records: **{len(df)}**.",
        f"- Number of input features: **{X.shape[1]}**.",
        f"- Number of columns including target: **{df.shape[1]}**.",
        f"- Original missing cells detected: **{missing_original}**.",
        f"- Non-spam records: **{int(class_counts.get(0, 0))}**.",
        f"- Spam records: **{int(class_counts.get(1, 0))}**.",
        "- Target: `spam` (0 = non-spam, 1 = spam).",
        "",
        "## 3. Preprocessing",
        "The target column was separated from the input features. The data was "
        "split into training and test sets using an 80/20 split, a fixed random "
        "seed (42), and stratification. Median imputation is included in each "
        "model pipeline so missing feature values can be handled without "
        "calculating imputation values from the test set. Logistic Regression "
        "also uses feature standardization.",
        "",
        "## 4. Baseline models and initial results",
        "Two baseline classifiers were trained: Logistic Regression and Random "
        "Forest. The table below contains results calculated from the held-out test set.",
        "",
        baseline[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]]
        .round(4).to_string(index=False),
        "",
        f"Best baseline by F1 in this run: **{best_row['model']}** "
        f"(F1 = **{best_row['f1']:.4f}**).",
        "",
        "## 5. Missing and unreliable feature experiments",
        "For the initial robustness experiments, models were trained on the "
        "original training data. Randomly selected cells in the held-out test "
        "set were then masked at 10%, 30%, and 50%, or perturbed with Gaussian "
        "noise at the same levels. The missing-value pipelines use median "
        "imputation learned from training data. These are controlled simulations "
        "of feature degradation, not claims about naturally occurring missingness.",
        "",
        results_df[["model", "experiment", "level", "accuracy", "precision",
                    "recall", "f1", "roc_auc"]].round(4).to_string(index=False),
        "",
        "## 6. Figures and output files",
        "- `05_Figures/class_distribution.png`",
        "- `05_Figures/missing_values.png`",
        "- `05_Figures/logistic_regression_confusion_matrix.png`",
        "- `05_Figures/random_forest_confusion_matrix.png`",
        "- `05_Figures/top_feature_importance.png`",
        "- `04_Results/tables/dataset_feature_summary.csv`",
        "- `04_Results/tables/class_distribution.csv`",
        "- `04_Results/tables/model_experiment_results.csv`",
        "- `04_Results/tables/random_forest_feature_importance.csv`",
        "- `04_Results/predictions/experiment_predictions_and_labels.csv`",
        "",
        "## 7. Limitations and next steps",
        "These are initial results from one stratified hold-out split. The feature "
        "degradation experiments affect the test set only and use random cell-level "
        "corruption. Further work should compare repeated or cross-validated "
        "splits, examine selected features individually, and evaluate additional "
        "models and corruption strategies.",
        "",
        "## 8. Dataset attribution",
        "Dataset: Spambase, UCI Machine Learning Repository. "
        "Hopkins, M., Reeber, E., Forman, G., and others (1999). "
        "DOI: 10.24432/C53G6X. Dataset license: CC BY 4.0. "
        "https://archive.ics.uci.edu/dataset/94",
        ""
    ]
    (REPORT_DIR / "first_submission_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\nCompleted successfully.")
    print(f"Report: {REPORT_DIR / 'first_submission_report.md'}")
    print(f"Tables: {TABLE_DIR}")
    print(f"Predictions: {PRED_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()