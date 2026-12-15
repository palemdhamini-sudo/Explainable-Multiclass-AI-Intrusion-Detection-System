
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from pathlib import Path

# ============================================================
# XSS VS BRUTE FORCE: PAIRWISE SHAP MARGIN ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"
TRAIN_PATH = ROOT / "dataset/processed/splits/train.parquet"
TEST_PATH = ROOT / "dataset/processed/splits/test.parquet"
FEATURE_PATH = ROOT / "outputs/models/cicids2017_feature_columns.pkl"

OUTPUT_DIR = ROOT / "outputs/reports/shap_xss_error_analysis"
GRAPH_DIR = ROOT / "outputs/graphs/shap_xss_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BACKGROUND_SIZE = 100

XSS_ID = 14
BRUTE_FORCE_ID = 12

print("=" * 70)
print("PAIRWISE SHAP MARGIN ANALYSIS: XSS VS BRUTE FORCE")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD MODEL AND DATA
# ------------------------------------------------------------

print("\nLoading model and artifacts...")

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

train_df = pd.read_parquet(TRAIN_PATH)
test_df = pd.read_parquet(TEST_PATH)

print("Model loaded.")
print("Feature count:", len(feature_columns))

if len(feature_columns) != 78:
    raise ValueError("Expected 78 features. Check feature artifact.")

if model.n_features_in_ != len(feature_columns):
    raise ValueError("Model feature count does not match feature artifact.")

X_train = train_df[feature_columns].astype(np.float32)
X_test = test_df[feature_columns].astype(np.float32)

y_test = test_df["Label_ID"].to_numpy()

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Training features contain non-finite values.")

if not np.isfinite(X_test.to_numpy()).all():
    raise ValueError("Test features contain non-finite values.")

# ------------------------------------------------------------
# 2. SELECT ACTUAL XSS TEST RECORDS
# ------------------------------------------------------------

xss_mask = y_test == XSS_ID

X_xss = X_test.loc[xss_mask].copy()
y_xss = y_test[xss_mask]

print("\nActual XSS records:", len(X_xss))

if len(X_xss) == 0:
    raise ValueError("No actual XSS records found.")

# ------------------------------------------------------------
# 3. PREDICT THE XSS RECORDS
# ------------------------------------------------------------

print("\nPredicting XSS records...")

predictions = model.predict(X_xss).astype(int)

correct_mask = predictions == XSS_ID
error_bf_mask = predictions == BRUTE_FORCE_ID
other_mask = ~(correct_mask | error_bf_mask)

print("Correct XSS:", int(correct_mask.sum()))
print("Predicted as Brute Force:", int(error_bf_mask.sum()))
print("Predicted as other classes:", int(other_mask.sum()))

if correct_mask.sum() == 0 or error_bf_mask.sum() == 0:
    raise ValueError("One of the comparison groups is empty.")

# ------------------------------------------------------------
# 4. CREATE A TRAINING BACKGROUND SAMPLE
# ------------------------------------------------------------

print("\nCreating SHAP background sample...")

background = X_train.sample(
    n=min(BACKGROUND_SIZE, len(X_train)),
    random_state=RANDOM_STATE
)

# ------------------------------------------------------------
# 5. CALCULATE MULTICLASS SHAP VALUES
# ------------------------------------------------------------

print("\nInitializing interventional TreeExplainer...")

explainer = shap.TreeExplainer(
    model,
    data=background,
    feature_perturbation="interventional",
    model_output="raw"
)

print("Explainer initialized.")
print("\nCalculating SHAP values for actual XSS records...")
print("This may take several minutes.")

start_time = time.time()

raw_shap = explainer.shap_values(
    X_xss,
    check_additivity=False
)

elapsed = time.time() - start_time

print(f"SHAP calculation time: {elapsed:.2f} seconds")

# ------------------------------------------------------------
# 6. NORMALIZE SHAP ARRAY DIMENSIONS
# ------------------------------------------------------------

if isinstance(raw_shap, list):
    shap_array = np.stack(raw_shap, axis=-1)
else:
    shap_array = np.asarray(raw_shap)

expected_shape = (
    len(X_xss),
    len(feature_columns),
    15
)

if shap_array.shape == expected_shape:
    pass
elif shap_array.shape == (15, len(X_xss), len(feature_columns)):
    shap_array = np.transpose(shap_array, (1, 2, 0))
else:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_array.shape}. "
        f"Expected {expected_shape}."
    )

print("Normalized SHAP shape:", shap_array.shape)

# ------------------------------------------------------------
# 7. CALCULATE PAIRWISE SHAP MARGIN
# ------------------------------------------------------------

print("\nCalculating XSS-versus-Brute-Force SHAP margin...")

# Positive values support XSS over Brute Force.
# Negative values support Brute Force over XSS.

pairwise_shap = (
    shap_array[:, :, XSS_ID]
    - shap_array[:, :, BRUTE_FORCE_ID]
)

correct_values = pairwise_shap[correct_mask]
error_values = pairwise_shap[error_bf_mask]

# ------------------------------------------------------------
# 8. CALCULATE GROUP-WISE FEATURE CONTRIBUTIONS
# ------------------------------------------------------------

correct_signed = np.mean(correct_values, axis=0)
error_signed = np.mean(error_values, axis=0)

correct_absolute = np.mean(np.abs(correct_values), axis=0)
error_absolute = np.mean(np.abs(error_values), axis=0)

comparison = pd.DataFrame({
    "Feature": feature_columns,

    "Correct_XSS_Mean_Signed_Margin_SHAP":
        correct_signed,

    "XSS_to_Brute_Force_Mean_Signed_Margin_SHAP":
        error_signed,

    "Signed_Difference_Error_Minus_Correct":
        error_signed - correct_signed,

    "Correct_XSS_Mean_Absolute_Margin_SHAP":
        correct_absolute,

    "XSS_to_Brute_Force_Mean_Absolute_Margin_SHAP":
        error_absolute,

    "Absolute_Importance_Difference":
        error_absolute - correct_absolute
})

comparison["Absolute_Signed_Difference"] = (
    comparison["Signed_Difference_Error_Minus_Correct"].abs()
)

comparison = comparison.sort_values(
    "Absolute_Signed_Difference",
    ascending=False
)

comparison_path = (
    OUTPUT_DIR / "xss_pairwise_margin_shap_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

# ------------------------------------------------------------
# 9. SAVE PER-RECORD SHAP VALUES
# ------------------------------------------------------------

np.savez_compressed(
    OUTPUT_DIR / "xss_pairwise_margin_shap_values.npz",
    pairwise_shap=pairwise_shap,
    predictions=predictions,
    actual_labels=y_xss,
    feature_names=np.array(feature_columns),
    correct_mask=correct_mask,
    error_bf_mask=error_bf_mask
)

# ------------------------------------------------------------
# 10. SAVE RECORD-LEVEL PREDICTION DETAILS
# ------------------------------------------------------------

prediction_details = pd.DataFrame({
    "Original_Test_Index": X_xss.index,
    "Actual_Class_ID": y_xss,
    "Predicted_Class_ID": predictions,
    "Prediction_Group": np.where(
        correct_mask,
        "Correct_XSS",
        np.where(
            error_bf_mask,
            "XSS_to_Brute_Force",
            "Other_Error"
        )
    )
})

prediction_details.to_csv(
    OUTPUT_DIR / "xss_pairwise_prediction_groups.csv",
    index=False
)

# ------------------------------------------------------------
# 11. CREATE SIGNED CONTRIBUTION COMPARISON GRAPH
# ------------------------------------------------------------

top_features = comparison.head(15).copy()
top_features = top_features.sort_values(
    "Absolute_Signed_Difference"
)

positions = np.arange(len(top_features))
height = 0.36

plt.figure(figsize=(13, 9))

plt.barh(
    positions - height / 2,
    top_features["Correct_XSS_Mean_Signed_Margin_SHAP"],
    height,
    label="Correct XSS"
)

plt.barh(
    positions + height / 2,
    top_features["XSS_to_Brute_Force_Mean_Signed_Margin_SHAP"],
    height,
    label="XSS predicted as Brute Force"
)

plt.axvline(0, linewidth=0.8)

plt.yticks(positions, top_features["Feature"])
plt.xlabel("Mean Signed Pairwise SHAP Contribution")
plt.ylabel("Feature")

plt.title(
    "XSS vs Brute Force: Pairwise SHAP Contribution Comparison"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "xss_pairwise_signed_margin_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ------------------------------------------------------------
# 12. PRINT TOP RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TOP FEATURES: DIFFERENCE IN SIGNED PAIRWISE CONTRIBUTIONS")
print("=" * 70)

print(
    comparison[
        [
            "Feature",
            "Correct_XSS_Mean_Signed_Margin_SHAP",
            "XSS_to_Brute_Force_Mean_Signed_Margin_SHAP",
            "Signed_Difference_Error_Minus_Correct"
        ]
    ].head(15).to_string(index=False)
)

print("\n" + "=" * 70)
print("INTERPRETATION GUIDE")
print("=" * 70)

print(
    "Positive signed SHAP: pushes the XSS-vs-Brute-Force margin "
    "toward XSS."
)

print(
    "Negative signed SHAP: pushes the margin toward Brute Force."
)

print(
    "Negative error-minus-correct difference: the feature contributes "
    "more toward Brute Force (or less toward XSS) in the error group."
)

print("\nSaved comparison:", comparison_path)
print(
    "Saved graph:",
    GRAPH_DIR / "xss_pairwise_signed_margin_comparison.png"
)
print(
    "Saved per-record SHAP values:",
    OUTPUT_DIR / "xss_pairwise_margin_shap_values.npz"
)

summary = {
    "actual_xss_records": int(len(X_xss)),
    "correct_xss": int(correct_mask.sum()),
    "predicted_as_brute_force": int(error_bf_mask.sum()),
    "predicted_as_other": int(other_mask.sum()),
    "background_samples": int(len(background)),
    "shap_shape": list(shap_array.shape),
    "shap_calculation_seconds": round(elapsed, 2),
    "xss_class_id": XSS_ID,
    "brute_force_class_id": BRUTE_FORCE_ID,
    "model": "xgboost_weighted_multiclass.pkl"
}

with open(
    OUTPUT_DIR / "xss_pairwise_margin_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nPAIRWISE SHAP ANALYSIS COMPLETED.")
