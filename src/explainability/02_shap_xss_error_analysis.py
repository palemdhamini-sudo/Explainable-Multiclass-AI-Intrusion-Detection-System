
import os
import json
import time
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "outputs/models/xgboost_weighted_multiclass.pkl"

FEATURE_PATH = "outputs/models/cicids2017_feature_columns.pkl"

ENCODER_PATH = "outputs/models/cicids2017_label_encoder.pkl"

TRAIN_PATH = "dataset/processed/splits/train.parquet"

TEST_PATH = "dataset/processed/splits/test.parquet"

OUTPUT_DIR = "outputs/graphs/shap_xss_error_analysis"

REPORT_DIR = "outputs/reports/shap_xss_error_analysis"

BACKGROUND_SIZE = 100

RANDOM_STATE = 42

XSS_CLASS = "Web Attack - XSS"

BRUTE_FORCE_CLASS = "Web Attack - Brute Force"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD MODEL AND ARTIFACTS
# ============================================================

print("=" * 70)
print("XSS CORRECT VS MISCLASSIFIED SHAP ANALYSIS")
print("=" * 70)

print("\nLoading model and artifacts...")

model = joblib.load(MODEL_PATH)

feature_columns = joblib.load(FEATURE_PATH)

label_encoder = joblib.load(ENCODER_PATH)

class_names = label_encoder.classes_.astype(str).tolist()

if XSS_CLASS not in class_names:
    raise ValueError("XSS class not found in label encoder.")

if BRUTE_FORCE_CLASS not in class_names:
    raise ValueError("Brute Force class not found in label encoder.")

xss_id = class_names.index(XSS_CLASS)

brute_force_id = class_names.index(BRUTE_FORCE_CLASS)

print("Model loaded.")
print("Features:", len(feature_columns))
print("Classes:", len(class_names))
print("XSS class ID:", xss_id)
print("Brute Force class ID:", brute_force_id)

if hasattr(model, "n_features_in_"):
    if model.n_features_in_ != len(feature_columns):
        raise ValueError("Model and feature count mismatch.")

if hasattr(model, "classes_"):
    expected_classes = np.arange(len(class_names))

    if not np.array_equal(
        np.asarray(model.classes_),
        expected_classes
    ):
        raise ValueError(
            "Model class order does not match LabelEncoder."
        )


# ============================================================
# 3. LOAD TRAINING AND TEST DATA
# ============================================================

print("\nLoading training and test datasets...")

train_df = pd.read_parquet(TRAIN_PATH)

test_df = pd.read_parquet(TEST_PATH)

for col in feature_columns:

    if col not in train_df.columns:
        raise ValueError(
            f"Feature missing from training data: {col}"
        )

    if col not in test_df.columns:
        raise ValueError(
            f"Feature missing from test data: {col}"
        )

if "Label_ID" not in test_df.columns:
    raise ValueError("Label_ID missing from test dataset.")

rng = np.random.default_rng(RANDOM_STATE)

background_size = min(
    BACKGROUND_SIZE,
    len(train_df)
)

background_indices = rng.choice(
    len(train_df),
    size=background_size,
    replace=False
)

X_background = (
    train_df.iloc[background_indices][feature_columns]
    .astype(np.float32)
    .reset_index(drop=True)
)

# ============================================================
# 4. IDENTIFY ACTUAL XSS TEST RECORDS
# ============================================================

print("\nIdentifying actual XSS test records...")

X_test_all = (
    test_df[feature_columns]
    .astype(np.float32)
)

y_test_all = test_df["Label_ID"].to_numpy(dtype=int)

xss_mask = y_test_all == xss_id

X_xss = (
    X_test_all.loc[xss_mask]
    .reset_index(drop=True)
)

xss_test_positions = np.flatnonzero(xss_mask)

y_xss = y_test_all[xss_mask]

print("Actual XSS test records:", len(X_xss))

if len(X_xss) == 0:
    raise ValueError("No actual XSS records found in test set.")

if not np.isfinite(X_background.to_numpy()).all():
    raise ValueError("Background contains invalid values.")

if not np.isfinite(X_xss.to_numpy()).all():
    raise ValueError("XSS test data contains invalid values.")


# ============================================================
# 5. PREDICT XSS RECORDS
# ============================================================

print("\nPredicting XSS test records...")

predicted_ids = np.asarray(
    model.predict(X_xss)
).astype(int).reshape(-1)

probabilities = np.asarray(
    model.predict_proba(X_xss)
)

predicted_names = [
    class_names[index]
    for index in predicted_ids
]

true_names = [
    class_names[index]
    for index in y_xss
]

# Determine the comparison groups.
correct_mask = predicted_ids == xss_id

brute_force_error_mask = (
    predicted_ids == brute_force_id
)

other_error_mask = ~(
    correct_mask | brute_force_error_mask
)

print("\nXSS prediction breakdown:")

print("Correctly predicted XSS:", int(correct_mask.sum()))

print(
    "XSS predicted as Brute Force:",
    int(brute_force_error_mask.sum())
)

print(
    "XSS predicted as other classes:",
    int(other_error_mask.sum())
)

# Save prediction-level information.
prediction_rows = []

for i in range(len(X_xss)):

    prediction_rows.append({

        "Test_Row_Position": int(
            xss_test_positions[i]
        ),

        "True_Class": true_names[i],

        "Predicted_Class": predicted_names[i],

        "Prediction_Correct": bool(
            predicted_ids[i] == xss_id
        ),

        "Prediction_Group": (
            "Correct_XSS"
            if correct_mask[i]
            else (
                "XSS_to_Brute_Force"
                if brute_force_error_mask[i]
                else "XSS_to_Other_Class"
            )
        ),

        "XSS_Output_Score": float(
            probabilities[i, xss_id]
        ),

        "Brute_Force_Output_Score": float(
            probabilities[i, brute_force_id]
        ),

        "Predicted_Class_Score": float(
            probabilities[i, predicted_ids[i]]
        )

    })

prediction_df = pd.DataFrame(prediction_rows)

prediction_path = os.path.join(
    REPORT_DIR,
    "xss_test_prediction_groups.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("Prediction details saved:", prediction_path)


# ============================================================
# 6. CHECK GROUP SIZES
# ============================================================

correct_count = int(correct_mask.sum())

brute_force_error_count = int(
    brute_force_error_mask.sum()
)

other_error_count = int(other_error_mask.sum())

if correct_count == 0:
    raise ValueError(
        "No correctly predicted XSS records. "
        "Cannot perform the requested group comparison."
    )

if brute_force_error_count == 0:
    raise ValueError(
        "No XSS-to-Brute-Force errors found. "
        "Cannot perform the requested group comparison."
    )

# ============================================================
# 7. CREATE INTERVENTIONAL TREE EXPLAINER
# ============================================================

print("\nCreating interventional TreeExplainer...")

start_time = time.time()

explainer = shap.TreeExplainer(
    model,
    data=X_background,
    feature_perturbation="interventional"
)

print(
    "Explainer initialization time:",
    round(time.time() - start_time, 2),
    "seconds"
)


# ============================================================
# 8. CALCULATE SHAP VALUES FOR ACTUAL XSS RECORDS
# ============================================================

print("\nCalculating SHAP values for actual XSS records...")

print(
    "This calculation may take several minutes."
)

start_time = time.time()

shap_values = explainer.shap_values(
    X_xss,
    check_additivity=False
)

shap_time = time.time() - start_time

print(
    "SHAP calculation completed in",
    round(shap_time, 2),
    "seconds"
)

if isinstance(shap_values, list):

    shap_array = np.stack(
        shap_values,
        axis=-1
    )

else:

    shap_array = np.asarray(shap_values)

expected_shape = (
    len(X_xss),
    len(feature_columns),
    len(class_names)
)

print("SHAP shape:", shap_array.shape)

if shap_array.shape != expected_shape:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_array.shape}; "
        f"expected {expected_shape}"
    )

if not np.isfinite(shap_array).all():
    raise ValueError("SHAP array contains invalid values.")


# ============================================================
# 9. EXTRACT GROUPS AND OUTPUT CLASSES
# ============================================================

groups = {

    "Correct_XSS": correct_mask,

    "XSS_to_Brute_Force": brute_force_error_mask

}

outputs_to_analyze = {

    "XSS": xss_id,

    "Brute_Force": brute_force_id

}

group_importance_rows = []

comparison_rows = []

print("\nCalculating group-specific SHAP importance...")


# ============================================================
# 10. GROUP-SPECIFIC FEATURE IMPORTANCE
# ============================================================

for group_name, group_mask in groups.items():

    group_count = int(group_mask.sum())

    print(
        f"\nGroup: {group_name} | Records: {group_count}"
    )

    X_group = X_xss.loc[group_mask].reset_index(drop=True)

    for output_name, output_id in outputs_to_analyze.items():

        group_shap = shap_array[
            group_mask,
            :,
            output_id
        ]

        mean_absolute = np.mean(
            np.abs(group_shap),
            axis=0
        )

        mean_signed = np.mean(
            group_shap,
            axis=0
        )

        for feature_index, feature in enumerate(feature_columns):

            group_importance_rows.append({

                "Prediction_Group": group_name,

                "Output_Class": output_name,

                "Feature": feature,

                "Mean_Absolute_SHAP": float(
                    mean_absolute[feature_index]
                ),

                "Mean_Signed_SHAP": float(
                    mean_signed[feature_index]
                ),

                "Record_Count": group_count

            })

        # Create beeswarm plot.
        print(
            "Creating beeswarm:",
            group_name,
            output_name
        )

        plt.figure(figsize=(12, 8))

        shap.summary_plot(
            group_shap,
            X_group,
            feature_names=feature_columns,
            max_display=20,
            plot_type="dot",
            show=False
        )

        plt.title(
            f"{output_name} Output SHAP - {group_name}"
        )

        plt.tight_layout()

        plot_path = os.path.join(
            OUTPUT_DIR,
            f"shap_{group_name.lower()}_{output_name.lower()}.png"
        )

        plt.savefig(
            plot_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", plot_path)


# ============================================================
# 11. SAVE GROUP IMPORTANCE REPORT
# ============================================================

group_importance_df = pd.DataFrame(
    group_importance_rows
)

group_importance_path = os.path.join(
    REPORT_DIR,
    "xss_group_shap_feature_importance.csv"
)

group_importance_df.to_csv(
    group_importance_path,
    index=False
)

print("\nGroup importance report saved.")


# ============================================================
# 12. COMPARE CORRECT VS BRUTE FORCE ERROR GROUPS
# ============================================================

print("\nComparing correct and misclassified groups...")

for output_name in outputs_to_analyze:

    correct_data = group_importance_df[
        (
            group_importance_df["Prediction_Group"]
            == "Correct_XSS"
        )
        &
        (
            group_importance_df["Output_Class"]
            == output_name
        )
    ].copy()

    error_data = group_importance_df[
        (
            group_importance_df["Prediction_Group"]
            == "XSS_to_Brute_Force"
        )
        &
        (
            group_importance_df["Output_Class"]
            == output_name
        )
    ].copy()

    merged = correct_data.merge(
        error_data,
        on=["Feature", "Output_Class"],
        suffixes=("_Correct", "_Error")
    )

    merged["Difference_Mean_Absolute_SHAP"] = (
        merged["Mean_Absolute_SHAP_Correct"]
        -
        merged["Mean_Absolute_SHAP_Error"]
    )

    merged["Difference_Mean_Signed_SHAP"] = (
        merged["Mean_Signed_SHAP_Correct"]
        -
        merged["Mean_Signed_SHAP_Error"]
    )

    merged["Absolute_Importance_Gap"] = (
        merged["Difference_Mean_Absolute_SHAP"].abs()
    )

    merged = merged.sort_values(
        "Absolute_Importance_Gap",
        ascending=False
    )

    for _, row in merged.iterrows():

        comparison_rows.append({

            "Output_Class": output_name,

            "Feature": row["Feature"],

            "Correct_Mean_Absolute_SHAP": (
                row["Mean_Absolute_SHAP_Correct"]
            ),

            "Brute_Force_Error_Mean_Absolute_SHAP": (
                row["Mean_Absolute_SHAP_Error"]
            ),

            "Difference_Mean_Absolute_SHAP": (
                row["Difference_Mean_Absolute_SHAP"]
            ),

            "Correct_Mean_Signed_SHAP": (
                row["Mean_Signed_SHAP_Correct"]
            ),

            "Brute_Force_Error_Mean_Signed_SHAP": (
                row["Mean_Signed_SHAP_Error"]
            ),

            "Difference_Mean_Signed_SHAP": (
                row["Difference_Mean_Signed_SHAP"]
            )

        })

    # Plot the 15 largest absolute importance gaps.
    top_comparison = merged.head(15).copy()

    top_comparison = top_comparison.sort_values(
        "Absolute_Importance_Gap",
        ascending=True
    )

    positions = np.arange(len(top_comparison))

    height = 0.38

    plt.figure(figsize=(12, 9))

    plt.barh(
        positions - height / 2,
        top_comparison["Mean_Absolute_SHAP_Correct"],
        height,
        label="Correct XSS"
    )

    plt.barh(
        positions + height / 2,
        top_comparison["Mean_Absolute_SHAP_Error"],
        height,
        label="XSS predicted as Brute Force"
    )

    plt.yticks(
        positions,
        top_comparison["Feature"]
    )

    plt.xlabel("Mean Absolute SHAP Value")

    plt.ylabel("Feature")

    plt.title(
        f"SHAP Importance Comparison - {output_name} Output"
    )

    plt.legend()

    plt.tight_layout()

    comparison_plot_path = os.path.join(
        OUTPUT_DIR,
        f"comparison_{output_name.lower()}_output.png"
    )

    plt.savefig(
        comparison_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", comparison_plot_path)


comparison_df = pd.DataFrame(comparison_rows)

comparison_path = os.path.join(
    REPORT_DIR,
    "xss_correct_vs_bruteforce_shap_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)


# ============================================================
# 13. SAVE SUMMARY AND METADATA
# ============================================================

summary = {

    "model": "Weighted XGBoost Multiclass",

    "dataset": "CICIDS2017",

    "analysis": (
        "Correct XSS predictions versus XSS "
        "misclassified as Brute Force"
    ),

    "total_actual_xss_records": len(X_xss),

    "correct_xss_records": correct_count,

    "xss_to_brute_force_records": brute_force_error_count,

    "xss_to_other_class_records": other_error_count,

    "correct_xss_recall_within_selected_records": (
        correct_count / len(X_xss)
    ),

    "background_samples": len(X_background),

    "feature_count": len(feature_columns),

    "class_count": len(class_names),

    "shap_version": shap.__version__,

    "explainer": "Interventional TreeExplainer",

    "feature_perturbation": "interventional",

    "output_scale": "raw model output",

    "random_state": RANDOM_STATE,

    "shap_array_shape": list(shap_array.shape),

    "shap_calculation_time_seconds": round(
        shap_time,
        2
    )

}

summary_path = os.path.join(
    REPORT_DIR,
    "xss_error_analysis_summary.json"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 14. PRINT TOP FEATURE DIFFERENCES
# ============================================================

print("\n" + "=" * 70)
print("TOP SHAP DIFFERENCES: XSS OUTPUT")
print("=" * 70)

xss_comparison = comparison_df[
    comparison_df["Output_Class"] == "XSS"
].copy()

print(
    xss_comparison.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 70)
print("TOP SHAP DIFFERENCES: BRUTE FORCE OUTPUT")
print("=" * 70)

bf_comparison = comparison_df[
    comparison_df["Output_Class"] == "Brute_Force"
].copy()

print(
    bf_comparison.head(15).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 15. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("XSS SHAP ERROR ANALYSIS COMPLETED")
print("=" * 70)

print("\nRecord counts:")

print("Actual XSS:", len(X_xss))

print("Correct XSS:", correct_count)

print("XSS predicted as Brute Force:", brute_force_error_count)

print("XSS predicted as other classes:", other_error_count)

print("\nGenerated reports:")

print(prediction_path)

print(group_importance_path)

print(comparison_path)

print(summary_path)

print("\nGenerated graphs:")

for filename in os.listdir(OUTPUT_DIR):
    if filename.endswith(".png"):
        print(os.path.join(OUTPUT_DIR, filename))

print("\nFinal SHAP array shape:", shap_array.shape)
