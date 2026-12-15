
import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "dataset" / "processed" / "splits" / "test.parquet"

MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports" / "multiclass_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_PATH = os.path.join(
    MODEL_DIR,
    "cicids2017_feature_columns.pkl"
)

ENCODER_PATH = os.path.join(
    MODEL_DIR,
    "cicids2017_label_encoder.pkl"
)

MODELS = {
    "Decision_Tree": "decision_tree_multiclass.pkl",
    "Random_Forest": "random_forest_multiclass.pkl",
    "XGBoost_Baseline": "xgboost_multiclass.pkl",
    "XGBoost_Weighted": "xgboost_weighted_multiclass.pkl"
}

# --------------------------------------------------
# LOAD TEST DATA AND ARTIFACTS
# --------------------------------------------------

print("Loading test dataset...")

test_df = pd.read_parquet(TEST_PATH)

feature_columns = joblib.load(FEATURE_PATH)
label_encoder = joblib.load(ENCODER_PATH)

X_test = test_df[feature_columns]
y_test = test_df["Label_ID"].to_numpy(dtype=int)

class_ids = np.arange(len(label_encoder.classes_))
class_names = label_encoder.classes_.astype(str).tolist()

print("Test shape:", test_df.shape)
print("Feature count:", len(feature_columns))
print("Number of classes:", len(class_names))

print("\nTest class distribution:")
print(test_df["Label"].value_counts())

if not np.isfinite(X_test.to_numpy(dtype=np.float64)).all():
    raise ValueError("Non-finite test features detected.")

if set(np.unique(y_test)) != set(class_ids):
    raise ValueError(
        "Test labels do not contain the expected class IDs."
    )

# --------------------------------------------------
# EVALUATE MODELS
# --------------------------------------------------

comparison_results = []

for model_name, filename in MODELS.items():

    model_path = os.path.join(MODEL_DIR, filename)

    print("\n" + "=" * 70)
    print("Evaluating:", model_name)
    print("=" * 70)

    model = joblib.load(model_path)

    y_pred = np.asarray(model.predict(X_test)).astype(int)

    if not np.isin(y_pred, class_ids).all():
        raise ValueError(
            f"Unexpected predicted class IDs from {model_name}"
        )

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)

    macro_precision = precision_score(
        y_test,
        y_pred,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=class_ids,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        labels=class_ids,
        average="weighted",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        y_pred
    )

    print(f"Accuracy          : {accuracy:.6f}")
    print(f"Macro Precision   : {macro_precision:.6f}")
    print(f"Macro Recall      : {macro_recall:.6f}")
    print(f"Macro F1          : {macro_f1:.6f}")
    print(f"Weighted F1       : {weighted_f1:.6f}")
    print(f"Balanced Accuracy : {balanced_accuracy:.6f}")

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = os.path.join(
        OUTPUT_DIR,
        f"{model_name.lower()}_test_report.csv"
    )

    report_df.to_csv(report_path)

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_ids
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_path = os.path.join(
        OUTPUT_DIR,
        f"{model_name.lower()}_test_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_path)

    comparison_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Balanced_Accuracy": balanced_accuracy
    })

# --------------------------------------------------
# SAVE FINAL COMPARISON
# --------------------------------------------------

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="Macro_F1",
    ascending=False
)

comparison_path = os.path.join(
    OUTPUT_DIR,
    "multiclass_test_model_comparison.csv"
)

comparison_df.to_csv(comparison_path, index=False)

print("\n" + "=" * 70)
print("MULTICLASS TEST MODEL COMPARISON")
print("=" * 70)

print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nEvaluation completed.")
print("Reports saved in:", OUTPUT_DIR)
print("Comparison saved:", comparison_path)
