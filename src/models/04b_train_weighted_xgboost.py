
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "dataset/processed/splits/train.parquet"
VAL_PATH = ROOT / "dataset/processed/splits/validation.parquet"

MODEL_DIR = ROOT / "outputs/models"
REPORT_DIR = ROOT / "outputs/reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ENCODER_PATH = MODEL_DIR / "cicids2017_label_encoder.pkl"
FEATURE_PATH = MODEL_DIR / "cicids2017_feature_columns.pkl"

MODEL_PATH = MODEL_DIR / "xgboost_weighted_multiclass.pkl"

RANDOM_STATE = 42
N_JOBS = 4
MAX_SAMPLE_WEIGHT = 10.0

# --------------------------------------------------
# 2. LOAD DATA AND ARTIFACTS
# --------------------------------------------------

print("=" * 65)
print("CLASS-WEIGHTED XGBOOST EXPERIMENT")
print("=" * 65)

print("\nLoading training data...")
train_df = pd.read_parquet(TRAIN_PATH)

print("Training shape:", train_df.shape)

print("\nLoading validation data...")
val_df = pd.read_parquet(VAL_PATH)

print("Validation shape:", val_df.shape)

feature_columns = joblib.load(FEATURE_PATH)
label_encoder = joblib.load(ENCODER_PATH)

X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
y_train = train_df["Label_ID"].to_numpy(dtype=np.int32)

X_val = val_df[feature_columns].to_numpy(dtype=np.float32)
y_val = val_df["Label_ID"].to_numpy(dtype=np.int32)

class_names = label_encoder.classes_
num_classes = len(class_names)

print("\nFeatures:", len(feature_columns))
print("Classes:", num_classes)

# --------------------------------------------------
# 3. CALCULATE CLASS WEIGHTS
# --------------------------------------------------

print("\nCalculating class weights...")

class_counts = np.bincount(y_train, minlength=num_classes)

# Square-root inverse-frequency weighting.
raw_weights = np.sqrt(
    len(y_train) / (num_classes * class_counts)
)

# Prevent extremely large weights for tiny classes.
class_weights = np.minimum(
    raw_weights,
    MAX_SAMPLE_WEIGHT
)

# Assign a weight to every training sample.
sample_weights = class_weights[y_train]

# Normalize average sample weight to 1.
sample_weights = sample_weights / sample_weights.mean()

weight_table = pd.DataFrame({
    "Class_ID": np.arange(num_classes),
    "Class_Name": class_names,
    "Training_Count": class_counts,
    "Class_Weight_Before_Normalization": class_weights,
})

print("\nClass weights:")
print(weight_table.to_string(index=False))

weight_table.to_csv(
    REPORT_DIR / "weighted_xgboost_class_weights.csv",
    index=False
)

# --------------------------------------------------
# 4. CREATE XGBOOST MODEL
# --------------------------------------------------

print("\nCreating XGBoost model...")

model = XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    n_estimators=300,
    learning_rate=0.1,
    max_depth=8,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    max_bin=256,
    eval_metric="mlogloss",
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
    verbosity=1,
)

# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining class-weighted XGBoost...")
print("This may take some time.")

start_time = time.time()

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

training_time = time.time() - start_time

print(f"\nTraining completed in {training_time:.2f} seconds.")

# --------------------------------------------------
# 6. VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nPredicting validation data...")

start_time = time.time()

y_pred = model.predict(X_val)

prediction_time = time.time() - start_time

# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_val, y_pred)

macro_precision = precision_score(
    y_val, y_pred, average="macro", zero_division=0
)

macro_recall = recall_score(
    y_val, y_pred, average="macro", zero_division=0
)

macro_f1 = f1_score(
    y_val, y_pred, average="macro", zero_division=0
)

weighted_f1 = f1_score(
    y_val, y_pred, average="weighted", zero_division=0
)

balanced_acc = balanced_accuracy_score(y_val, y_pred)

print("\nVALIDATION RESULTS")
print("-" * 45)
print(f"Accuracy:          {accuracy:.6f}")
print(f"Macro Precision:   {macro_precision:.6f}")
print(f"Macro Recall:      {macro_recall:.6f}")
print(f"Macro F1:          {macro_f1:.6f}")
print(f"Weighted F1:       {weighted_f1:.6f}")
print(f"Balanced Accuracy: {balanced_acc:.6f}")
print(f"Training time:     {training_time:.2f} seconds")
print(f"Prediction time:   {prediction_time:.2f} seconds")

# --------------------------------------------------
# 8. CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_val,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_DIR / "xgboost_weighted_validation_report.csv"
)

print("\nCLASS-WISE VALIDATION REPORT")
print(report_df.to_string())

# --------------------------------------------------
# 9. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=np.arange(num_classes)
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names,
)

cm_df.to_csv(
    REPORT_DIR / "xgboost_weighted_validation_confusion_matrix.csv"
)

# --------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------

joblib.dump(model, MODEL_PATH, compress=3)

print("\nWeighted model saved:")
print(MODEL_PATH)

# --------------------------------------------------
# 11. SAVE EXPERIMENT CONFIGURATION
# --------------------------------------------------

configuration = {
    "dataset": "CICIDS2017",
    "task": "15-class multiclass classification",
    "experiment": "Square-root inverse-frequency sample weighting",
    "training_records": int(len(y_train)),
    "validation_records": int(len(y_val)),
    "number_of_features": int(len(feature_columns)),
    "number_of_classes": int(num_classes),
    "random_state": RANDOM_STATE,
    "weighting_method": "sqrt(N / (K * class_count))",
    "maximum_class_weight_before_normalization": MAX_SAMPLE_WEIGHT,
    "xgboost_estimators": 300,
    "xgboost_tree_method": "hist",
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "accuracy": accuracy,
    "macro_precision": macro_precision,
    "macro_recall": macro_recall,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "balanced_accuracy": balanced_acc,
}

with open(
    REPORT_DIR / "xgboost_weighted_configuration.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(configuration, file, indent=4)

print("\n" + "=" * 65)
print("WEIGHTED XGBOOST EXPERIMENT COMPLETED")
print("=" * 65)

print("\nGenerated files:")
print("Model:", MODEL_PATH)
print("Report:", REPORT_DIR / "xgboost_weighted_validation_report.csv")
print("Confusion matrix:", REPORT_DIR / "xgboost_weighted_validation_confusion_matrix.csv")
print("Class weights:", REPORT_DIR / "weighted_xgboost_class_weights.csv")
print("Configuration:", REPORT_DIR / "xgboost_weighted_configuration.json")
