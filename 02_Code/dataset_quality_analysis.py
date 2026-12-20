
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "03_Datasets" / "spambase.data"
OUTPUT_PATH = ROOT / "04_Results" / "tables" / "dataset_quality_audit.csv"


def analyze_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # Load dataset
    data = pd.read_csv(DATA_PATH, header=None)

    if data.shape[1] != 58:
        raise ValueError("Expected 58 columns in Spambase dataset.")

    target = data.iloc[:, -1]

    if not set(target.dropna().unique()).issubset({0, 1}):
        raise ValueError("Unexpected target class values.")

    total_records = len(data)
    total_columns = data.shape[1]
    feature_count = total_columns - 1

    # Data quality checks
    missing_cells = int(data.isna().sum().sum())
    duplicate_count = int(data.duplicated().sum())
    unique_records = int(len(data.drop_duplicates()))

    # Class distribution
    class_counts = target.value_counts().to_dict()

    # Duplicate occurrences by class
    duplicate_rows = data[data.duplicated(keep="first")]
    duplicate_classes = duplicate_rows.iloc[:, -1].value_counts().to_dict()

    # Build audit results
    results = [
        ("total_records", total_records),
        ("total_columns", total_columns),
        ("input_features", feature_count),
        ("missing_cells", missing_cells),
        ("duplicate_occurrences", duplicate_count),
        ("unique_records", unique_records),
        ("duplicate_percentage",
         round(duplicate_count / total_records * 100, 2)),
        ("non_spam_records", int(class_counts.get(0, 0))),
        ("spam_records", int(class_counts.get(1, 0))),
        ("non_spam_percentage",
         round(class_counts.get(0, 0) / total_records * 100, 2)),
        ("spam_percentage",
         round(class_counts.get(1, 0) / total_records * 100, 2)),
        ("duplicate_non_spam",
         int(duplicate_classes.get(0, 0))),
        ("duplicate_spam",
         int(duplicate_classes.get(1, 0)))
    ]

    audit = pd.DataFrame(results, columns=["metric", "value"])

    # Save results
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(OUTPUT_PATH, index=False)

    print("=" * 50)
    print("DATASET QUALITY ANALYSIS")
    print("=" * 50)
    print(audit.to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    analyze_dataset()
