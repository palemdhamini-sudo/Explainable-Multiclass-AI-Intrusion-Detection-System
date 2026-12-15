
import os
import glob
import json
import pandas as pd
import numpy as np
from pathlib import Path
# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
DATASET_FOLDER = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "MachineLearningCVE"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed"
)

REPORT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "reports"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER,
    "cicids2017_clean.parquet"
)

# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 100_000

# --------------------------------------------------
# 3. FIND DATASET FILES
# --------------------------------------------------

csv_files = sorted(
    glob.glob(os.path.join(DATASET_FOLDER, "*.csv"))
)

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in: {DATASET_FOLDER}"
    )

print("=" * 65)
print("CICIDS2017 DATA CLEANING")
print("=" * 65)

print("CSV files found:", len(csv_files))

# --------------------------------------------------
# 4. DATA COLLECTION
# --------------------------------------------------

cleaned_chunks = []

total_rows_read = 0
total_rows_invalid = 0

observed_labels = set()
encoding_replacement_labels = set()

expected_feature_columns = None

# --------------------------------------------------
# 5. READ AND CLEAN EACH CSV
# --------------------------------------------------

for file_number, file_path in enumerate(csv_files, start=1):

    print("\n" + "-" * 65)
    print(f"Processing file {file_number}/{len(csv_files)}")
    print(os.path.basename(file_path))

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace"
    ):

        total_rows_read += len(chunk)

        # Standardize column names
        chunk.columns = (
            chunk.columns.astype(str).str.strip()
        )

        # Check label column
        if "Label" not in chunk.columns:
            raise ValueError(
                f"Label column missing in {file_path}"
            )

        # Remove accidental duplicate column names
        if chunk.columns.duplicated().any():
            raise ValueError(
                f"Duplicate column names found in {file_path}"
            )

        # Identify feature columns
        feature_columns = [
            col for col in chunk.columns
            if col != "Label"
        ]

        # Verify consistent feature columns
        if expected_feature_columns is None:
            expected_feature_columns = feature_columns

        elif feature_columns != expected_feature_columns:
            raise ValueError(
                f"Feature columns/order mismatch in {file_path}"
            )

        # Clean label values
        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
        )

        # Record labels containing replacement characters
        damaged_labels = labels[
            labels.str.contains(
                "\uFFFD",
                regex=False,
                na=False
            )
        ]

        encoding_replacement_labels.update(
            damaged_labels.dropna().unique().tolist()
        )


        # Normalize the already-corrupted replacement character.
        #  This standardizes the label name; it does not recover
        #  the original missing character.
        labels = labels.str.replace(
            "\uFFFD",
            " - ",
            regex=False
        )
        labels = (
            labels.str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        # Standardize Web Attack label formatting
        label_mapping = {
            "Web Attack - Brute Force": "Web Attack - Brute Force",
            "Web Attack - XSS": "Web Attack - XSS",
            "Web Attack - Sql Injection": "Web Attack - Sql Injection"
        }
        labels = labels.replace(label_mapping)
        chunk["Label"] = labels

        observed_labels.update(
            labels.dropna().unique().tolist()
        )

        # Convert features to numeric
        for col in feature_columns:

            chunk[col] = pd.to_numeric(
                chunk[col],
                errors="coerce"
            )

        # Replace infinite values
        chunk[feature_columns] = (
            chunk[feature_columns]
            .replace([np.inf, -np.inf], np.nan)
        )

        # Remove invalid records
        before = len(chunk)

        chunk = chunk.dropna(
            subset=feature_columns + ["Label"]
        )

        total_rows_invalid += before - len(chunk)

        # Keep only valid labels
        chunk = chunk[
            chunk["Label"].str.len() > 0
        ]

        if not chunk.empty:
            cleaned_chunks.append(chunk)

        print(
            "Chunk processed:",
            f"{len(chunk):,} valid rows"
        )

# --------------------------------------------------
# 6. COMBINE CLEANED DATA
# --------------------------------------------------

print("\nCombining cleaned chunks...")

if not cleaned_chunks:
    raise ValueError("No valid data remains after cleaning.")

cleaned_df = pd.concat(
    cleaned_chunks,
    ignore_index=True
)

del cleaned_chunks

print("Rows before duplicate removal:", len(cleaned_df))

# --------------------------------------------------
# 7. REMOVE DUPLICATES
# --------------------------------------------------

before_duplicates = len(cleaned_df)

cleaned_df = cleaned_df.drop_duplicates(
    ignore_index=True
)

duplicates_removed = (
    before_duplicates - len(cleaned_df)
)

print("Duplicates removed:", duplicates_removed)

# --------------------------------------------------
# 8. VERIFY DATA
# --------------------------------------------------

if cleaned_df.isna().any().any():
    raise ValueError("Missing values remain in cleaned dataset.")

if not np.isfinite(
    cleaned_df[expected_feature_columns].to_numpy(
        dtype=np.float64
    )
).all():
    raise ValueError("Infinite feature values remain.")

# --------------------------------------------------
# 9. LABEL DISTRIBUTION
# --------------------------------------------------

label_counts = (
    cleaned_df["Label"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\nFinal dataset shape:", cleaned_df.shape)

print("\nFinal label distribution:")
print(label_counts.to_string())

# --------------------------------------------------
# 10. SAVE CLEANED DATASET
# --------------------------------------------------

print("\nSaving Parquet dataset...")

cleaned_df.to_parquet(
    OUTPUT_FILE,
    index=False,
    compression="snappy"
)

# --------------------------------------------------
# 11. SAVE REPORTS
# --------------------------------------------------

label_counts.to_csv(
    os.path.join(
        REPORT_FOLDER,
        "cleaned_label_distribution.csv"
    ),
    header=["Count"]
)

summary = {
    "files_processed": len(csv_files),
    "total_rows_read": int(total_rows_read),
    "invalid_rows_removed": int(total_rows_invalid),
    "duplicates_removed": int(duplicates_removed),
    "final_rows": int(len(cleaned_df)),
    "final_columns": int(len(cleaned_df.columns)),
    "number_of_classes": int(cleaned_df["Label"].nunique()),
    "feature_count": int(len(expected_feature_columns)),
    "encoding_replacement_labels": sorted(
        encoding_replacement_labels
    ),
    "final_labels": sorted(
        cleaned_df["Label"].unique().tolist()
    )
}

with open(
    os.path.join(
        REPORT_FOLDER,
        "cleaning_summary.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

# --------------------------------------------------
# 12. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 65)
print("DATA CLEANING COMPLETED")
print("=" * 65)

print("Output:", OUTPUT_FILE)

print("Final rows:", f"{len(cleaned_df):,}")
print("Features:", len(expected_feature_columns))
print("Classes:", cleaned_df["Label"].nunique())

print("\nEncoding replacement labels:")
print(encoding_replacement_labels)

print("\nReports saved in:", REPORT_FOLDER)
