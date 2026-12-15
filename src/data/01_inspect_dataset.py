
import os
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FOLDER = (
    PROJECT_ROOT / "dataset" / "MachineLearningCVE"
)

files = sorted(DATASET_FOLDER.glob("*.csv"))

print("=" * 65)
print("CICIDS2017 DATASET INSPECTION")
print("=" * 65)

print(f"\nTotal CSV files found: {len(files)}")

if not files:
    raise FileNotFoundError("No CSV files found in the dataset folder.")

all_labels = {}
reference_columns = None

for file in files:
    print("\n" + "-" * 65)
    print("File:", file.name)
    print(f"Size: {file.stat().st_size / (1024**2):.2f} MB")

    # Read only the header first
    header = pd.read_csv(file, nrows=0, encoding="utf-8-sig")
    original_columns = list(header.columns)

    # Remove whitespace and BOM from column names
    cleaned_columns = [
        str(col).replace("\ufeff", "").strip()
        for col in original_columns
    ]

    print("Number of columns:", len(cleaned_columns))

    if reference_columns is None:
        reference_columns = cleaned_columns
    elif cleaned_columns != reference_columns:
        print("WARNING: Column names/order differ from first file.")

    # Identify the original label column
    label_candidates = [
        col for col in original_columns
        if str(col).replace("\ufeff", "").strip() == "Label"
    ]

    if len(label_candidates) != 1:
        print("WARNING: Could not identify exactly one Label column.")
        print("Label candidates:", label_candidates)
        continue

    label_column = label_candidates[0]

    # Read only the label column to reduce memory use
    labels = pd.read_csv(
        file,
        usecols=[label_column],
        encoding="utf-8-sig"
    )

    labels[label_column] = labels[label_column].astype(str).str.strip()

    counts = labels[label_column].value_counts()

    print("\nRows:", len(labels))
    print("Labels:")
    print(counts.to_string())

    for label, count in counts.items():
        all_labels[label] = all_labels.get(label, 0) + int(count)

print("\n" + "=" * 65)
print("COMBINED LABEL COUNTS")
print("=" * 65)

for label, count in sorted(all_labels.items()):
    print(f"{label}: {count:,}")

print("\nTotal rows across files:", sum(all_labels.values()))
print("Unique attack/traffic labels:", len(all_labels))
print("\nInspection completed.")
