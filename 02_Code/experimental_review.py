
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "04_Results" / "tables" / "model_experiment_results.csv"
OUTPUT_PATH = ROOT / "04_Results" / "tables" / "experimental_comparison.csv"

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def review_experiments():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Results file not found: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)

    required_columns = ["model", "experiment", "level"] + METRICS

    missing_columns = set(required_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Identify baseline results for each model
    baseline = data[data["experiment"] == "Baseline"].copy()

    if baseline["model"].duplicated().any():
        raise ValueError("Multiple baseline rows found for a model.")

    if baseline["model"].nunique() != data["model"].nunique():
        raise ValueError("A baseline result is missing for at least one model.")

    baseline = baseline[["model"] + METRICS].rename(
        columns={metric: f"baseline_{metric}" for metric in METRICS}
    )

    # Compare every experiment against its model's baseline
    comparison = data.merge(baseline, on="model", how="left")

    for metric in METRICS:
        baseline_col = f"baseline_{metric}"

        comparison[f"{metric}_change"] = (
            comparison[metric] - comparison[baseline_col]
        ).round(6)

        comparison[f"{metric}_relative_change_pct"] = (
            (comparison[metric] - comparison[baseline_col])
            / comparison[baseline_col] * 100
        ).round(2)

    # Identify the best model under each experimental condition
    comparison["best_f1_model"] = comparison.groupby(
        ["experiment", "level"]
    )["f1"].transform(
        lambda scores: (
            comparison.loc[scores.index, "model"]
            if False else ""
        )
    )

    best_models = (
        comparison.loc[
            comparison.groupby(["experiment", "level"])["f1"].idxmax(),
            ["experiment", "level", "model"]
        ]
        .rename(columns={"model": "best_f1_model"})
    )

    comparison = comparison.drop(columns=["best_f1_model"]).merge(
        best_models,
        on=["experiment", "level"],
        how="left"
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)

    print("=" * 65)
    print("EXPERIMENTAL PERFORMANCE REVIEW")
    print("=" * 65)

    print("\nBaseline Performance:")
    print(
        data[data["experiment"] == "Baseline"][
            ["model"] + METRICS
        ].to_string(index=False)
    )

    print("\nPerformance Changes:")
    print(
        comparison[
            ["model", "experiment", "level", "f1", "f1_change", "roc_auc_change"]
        ].to_string(index=False)
    )

    print(f"\nComparison results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    review_experiments()
