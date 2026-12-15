
import os
import json
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])

INPUT_FILE = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed",
    "cicids2017_clean.parquet"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed",
    "splits"
)

MODEL_FOLDER = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models"
)

REPORT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "reports"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

FEATURE_DTYPE = np.float32


# --------------------------------------------------
# 3. LOAD CLEANED DATASET
# --------------------------------------------------

print("=" * 65)
print("CICIDS2017 DATASET SPLITTING")
print("=" * 65)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_parquet(INPUT_FILE)

print("\nLoaded dataset:", df.shape)

if "Label" not in df.columns:
    raise ValueError("Label column not found.")

feature_columns = [
    col for col in df.columns
    if col != "Label"
]

print("Feature count:", len(feature_columns))


# --------------------------------------------------
# 4. VALIDATE FEATURES
# --------------------------------------------------

print("\nValidating feature data...")

for col in feature_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="raise"
    ).astype(FEATURE_DTYPE)

if not np.isfinite(
    df[feature_columns].to_numpy()
).all():
    raise ValueError(
        "Non-finite values found in features."
    )

if df["Label"].isna().any():
    raise ValueError("Missing labels found.")

print("Feature validation completed.")


# --------------------------------------------------
# 5. ENCODE LABELS
# --------------------------------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(
    df["Label"].astype(str)
)

print("\nClass mapping:")

for class_id, class_name in enumerate(encoder.classes_):
    print(f"{class_id}: {class_name}")

# Save the encoder for this new 15-class pipeline
joblib.dump(
    encoder,
    os.path.join(
        MODEL_FOLDER,
        "cicids2017_label_encoder.pkl"
    )
)

# --------------------------------------------------
# 6. CHECK CLASS COUNTS
# --------------------------------------------------

class_counts = pd.Series(
    y
).value_counts().sort_index()

class_count_report = pd.DataFrame({
    "Class_ID": np.arange(len(encoder.classes_)),
    "Class_Name": encoder.classes_,
    "Count": class_counts.reindex(
        range(len(encoder.classes_))
    ).values
})

print("\nClass distribution:")
print(class_count_report.to_string(index=False))

if class_counts.min() < 3:
    raise ValueError(
        "At least one class has fewer than 3 records. "
        "Three-way stratification is not possible."
    )


# --------------------------------------------------
# 7. CREATE INDICES
# --------------------------------------------------

indices = np.arange(len(df))

print("\nCreating stratified splits...")


# First: 70% training and 30% remaining
train_indices, remaining_indices = train_test_split(
    indices,
    test_size=VALIDATION_SIZE + TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# Second: divide remaining 30% equally
remaining_labels = y[remaining_indices]

validation_indices, test_indices = train_test_split(
    remaining_indices,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=remaining_labels
)


# --------------------------------------------------
# 8. VERIFY SPLIT SIZES
# --------------------------------------------------

print("\nSplit sizes:")

print("Training:", len(train_indices))
print("Validation:", len(validation_indices))
print("Testing:", len(test_indices))

assert (
    len(train_indices)
    + len(validation_indices)
    + len(test_indices)
    == len(df)
)

assert len(
    np.intersect1d(train_indices, validation_indices)
) == 0

assert len(
    np.intersect1d(train_indices, test_indices)
) == 0

assert len(
    np.intersect1d(validation_indices, test_indices)
) == 0


# --------------------------------------------------
# 9. SAVE SPLIT DATASETS
# --------------------------------------------------

print("\nSaving split datasets...")

split_definitions = {
    "train": train_indices,
    "validation": validation_indices,
    "test": test_indices
}

for split_name, split_indices in split_definitions.items():

    split_df = df.iloc[split_indices].copy()

    split_df["Label_ID"] = y[split_indices]

    output_file = os.path.join(
        OUTPUT_FOLDER,
        f"{split_name}.parquet"
    )

    split_df.to_parquet(
        output_file,
        index=False,
        compression="snappy"
    )

    print(
        f"{split_name} saved:",
        len(split_df),
        "records"
    )

    del split_df
    gc.collect()


# --------------------------------------------------
# 10. SAVE SPLIT DISTRIBUTION REPORT
# --------------------------------------------------

distribution_rows = []

for split_name, split_indices in split_definitions.items():

    counts = pd.Series(
        y[split_indices]
    ).value_counts()

    for class_id, class_name in enumerate(encoder.classes_):

        distribution_rows.append({
            "Split": split_name,
            "Class_ID": class_id,
            "Class_Name": class_name,
            "Count": int(counts.get(class_id, 0))
        })

distribution_df = pd.DataFrame(distribution_rows)

distribution_file = os.path.join(
    REPORT_FOLDER,
    "split_class_distribution.csv"
)

distribution_df.to_csv(
    distribution_file,
    index=False
)


# --------------------------------------------------
# 11. SAVE FEATURE NAMES
# --------------------------------------------------

joblib.dump(
    feature_columns,
    os.path.join(
        MODEL_FOLDER,
        "cicids2017_feature_columns.pkl"
    )
)


# --------------------------------------------------
# 12. SAVE EXPERIMENT CONFIGURATION
# --------------------------------------------------

configuration = {
    "dataset": "CICIDS2017",
    "total_records": int(len(df)),
    "feature_count": int(len(feature_columns)),
    "class_count": int(len(encoder.classes_)),
    "class_names": encoder.classes_.tolist(),
    "train_records": int(len(train_indices)),
    "validation_records": int(len(validation_indices)),
    "test_records": int(len(test_indices)),
    "random_state": RANDOM_STATE,
    "split_ratio": {
        "train": TRAIN_SIZE,
        "validation": VALIDATION_SIZE,
        "test": TEST_SIZE
    },
    "feature_dtype": "float32",
    "scaling": "Not applied; tree-based models"
}

with open(
    os.path.join(
        REPORT_FOLDER,
        "experiment_configuration.json"
    ),
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 65)
print("DATASET SPLITTING COMPLETED")
print("=" * 65)

print("Training:", len(train_indices))
print("Validation:", len(validation_indices))
print("Testing:", len(test_indices))

print("\nEncoder saved.")
print("Feature names saved.")
print("Split distribution saved.")

print("\nOutput folder:")
print(OUTPUT_FOLDER)
