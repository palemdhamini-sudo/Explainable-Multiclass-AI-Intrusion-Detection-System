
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

FEATURE_PATH = (
    "outputs/models/cicids2017_feature_columns.pkl"
)

ENCODER_PATH = (
    "outputs/models/cicids2017_label_encoder.pkl"
)

TRAIN_PATH = "dataset/processed/splits/train.parquet"
TEST_PATH = "dataset/processed/splits/test.parquet"

OUTPUT_DIR = "outputs/graphs/shap_global"
REPORT_DIR = "outputs/reports/shap_global"

# Interventional SHAP can be computationally expensive.
BACKGROUND_SIZE = 100
EXPLANATION_SIZE = 300

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD MODEL AND ARTIFACTS
# ============================================================

print("=" * 70)
print("GLOBAL AND CLASS-SPECIFIC SHAP EXPLAINABILITY")
print("=" * 70)

print("\nLoading model and artifacts...")

model = joblib.load(MODEL_PATH)

feature_columns = joblib.load(FEATURE_PATH)

label_encoder = joblib.load(ENCODER_PATH)

class_names = label_encoder.classes_.astype(str).tolist()

print("Model loaded successfully.")
print("Feature count:", len(feature_columns))
print("Number of classes:", len(class_names))

# Validate the number of features expected by the model.
if hasattr(model, "n_features_in_"):
    if model.n_features_in_ != len(feature_columns):
        raise ValueError(
            "Feature count mismatch between model and feature artifact."
        )

# Validate class mapping.
if hasattr(model, "classes_"):
    model_classes = np.asarray(model.classes_)

    expected_classes = np.arange(len(class_names))

    if not np.array_equal(model_classes, expected_classes):
        raise ValueError(
            "Model class order does not match LabelEncoder class order."
        )


# ============================================================
# 3. LOAD TRAINING AND TEST DATA
# ============================================================

print("\nLoading training and test datasets...")

train_df = pd.read_parquet(TRAIN_PATH)

test_df = pd.read_parquet(TEST_PATH)

# Check that all expected features exist.
missing_train = [
    col for col in feature_columns
    if col not in train_df.columns
]

missing_test = [
    col for col in feature_columns
    if col not in test_df.columns
]

if missing_train or missing_test:
    raise ValueError(
        f"Missing training features: {missing_train}\n"
        f"Missing test features: {missing_test}"
    )

rng = np.random.default_rng(RANDOM_STATE)

background_size = min(
    BACKGROUND_SIZE,
    len(train_df)
)

explanation_size = min(
    EXPLANATION_SIZE,
    len(test_df)
)

background_indices = rng.choice(
    len(train_df),
    size=background_size,
    replace=False
)

explanation_indices = rng.choice(
    len(test_df),
    size=explanation_size,
    replace=False
)

X_background = (
    train_df.iloc[background_indices][feature_columns]
    .astype(np.float32)
    .reset_index(drop=True)
)

X_explain = (
    test_df.iloc[explanation_indices][feature_columns]
    .astype(np.float32)
    .reset_index(drop=True)
)

print("\nDataset samples:")
print("Background shape:", X_background.shape)
print("Explanation shape:", X_explain.shape)

# Check for invalid values.
if not np.isfinite(X_background.to_numpy()).all():
    raise ValueError(
        "Background data contains NaN or infinite values."
    )

if not np.isfinite(X_explain.to_numpy()).all():
    raise ValueError(
        "Explanation data contains NaN or infinite values."
    )


# ============================================================
# 4. CREATE INTERVENTIONAL TREE EXPLAINER
# ============================================================

print("\nCreating interventional TreeExplainer...")

start_time = time.time()

explainer = shap.TreeExplainer(
    model,
    data=X_background,
    feature_perturbation="interventional"
)

explainer_time = time.time() - start_time

print(
    "Explainer initialized in",
    round(explainer_time, 2),
    "seconds"
)


# ============================================================
# 5. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

print(
    "This may take some time because interventional "
    "SHAP uses background records."
)

start_time = time.time()

shap_values = explainer.shap_values(
    X_explain,
    check_additivity=False
)

shap_calculation_time = time.time() - start_time

print(
    "\nSHAP calculation completed in",
    round(shap_calculation_time, 2),
    "seconds"
)


# ============================================================
# 6. NORMALIZE MULTICLASS SHAP OUTPUT
# ============================================================

print("\nProcessing multiclass SHAP values...")

# Depending on SHAP version, output can be:
# 1. List of arrays: one array per class.
# 2. NumPy array: samples x features x classes.

if isinstance(shap_values, list):

    shap_array = np.stack(
        shap_values,
        axis=-1
    )

else:

    shap_array = np.asarray(shap_values)

print("SHAP array shape:", shap_array.shape)

expected_shape = (
    len(X_explain),
    len(feature_columns),
    len(class_names)
)

if shap_array.shape != expected_shape:

    raise ValueError(
        "\nUnexpected SHAP output shape.\n"
        f"Received: {shap_array.shape}\n"
        f"Expected: {expected_shape}"
    )

if not np.isfinite(shap_array).all():
    raise ValueError(
        "SHAP values contain NaN or infinite values."
    )

print("Multiclass SHAP shape validated successfully.")


# ============================================================
# 7. GLOBAL SHAP FEATURE IMPORTANCE
# ============================================================

print("\nCalculating global feature importance...")

# Average absolute SHAP contribution across:
# - All explanation samples
# - All 15 output classes

mean_abs_shap = np.mean(
    np.abs(shap_array),
    axis=(0, 2)
)

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_Absolute_SHAP": mean_abs_shap
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

importance_df.insert(
    0,
    "Rank",
    np.arange(1, len(importance_df) + 1)
)

importance_path = os.path.join(
    REPORT_DIR,
    "global_shap_feature_importance.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

print("\nTop 20 Global SHAP Features:")

print(
    importance_df.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# 8. CLASS-SPECIFIC FEATURE IMPORTANCE
# ============================================================

print("\nCalculating class-specific feature importance...")

class_importance_rows = []

for class_index, class_name in enumerate(class_names):

    class_shap = shap_array[:, :, class_index]

    class_mean_abs = np.mean(
        np.abs(class_shap),
        axis=0
    )

    for feature, importance in zip(
        feature_columns,
        class_mean_abs
    ):

        class_importance_rows.append({
            "Class": class_name,
            "Feature": feature,
            "Mean_Absolute_SHAP": importance
        })


class_importance_df = pd.DataFrame(
    class_importance_rows
)

class_importance_df = class_importance_df.sort_values(
    by=["Class", "Mean_Absolute_SHAP"],
    ascending=[True, False]
)

class_importance_path = os.path.join(
    REPORT_DIR,
    "class_specific_shap_importance.csv"
)

class_importance_df.to_csv(
    class_importance_path,
    index=False
)

print("Class-specific feature importance saved.")


# ============================================================
# 9. GLOBAL SHAP BAR PLOT
# ============================================================

print("\nGenerating global SHAP bar plot...")

top_features = (
    importance_df.head(20)
    .sort_values(
        by="Mean_Absolute_SHAP",
        ascending=True
    )
)

plt.figure(figsize=(12, 9))

plt.barh(
    top_features["Feature"],
    top_features["Mean_Absolute_SHAP"]
)

plt.xlabel("Mean Absolute SHAP Value")

plt.ylabel("Feature")

plt.title(
    "Global SHAP Feature Importance - Weighted XGBoost IDS"
)

plt.tight_layout()

global_bar_path = os.path.join(
    OUTPUT_DIR,
    "global_shap_feature_importance.png"
)

plt.savefig(
    global_bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", global_bar_path)


# ============================================================
# 10. CLASS-SPECIFIC SHAP BEESWARM PLOTS
# ============================================================

print("\nGenerating class-specific SHAP summary plots...")

selected_classes = [
    "BENIGN",
    "Bot",
    "Web Attack - Brute Force",
    "Web Attack - XSS"
]

for class_name in selected_classes:

    if class_name not in class_names:

        print("Class not found:", class_name)

        continue

    class_index = class_names.index(class_name)

    # Select SHAP values for only this output class.
    class_shap_values = shap_array[:, :, class_index]

    safe_name = (
        class_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    print("\nGenerating SHAP plot for:", class_name)

    # Generate a two-dimensional beeswarm plot.
    shap.summary_plot(
        class_shap_values,
        X_explain,
        feature_names=feature_columns,
        max_display=20,
        plot_type="dot",
        show=False
    )

    plt.gcf().set_size_inches(12, 8)

    plt.title(
        f"SHAP Summary Plot - {class_name}"
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"shap_summary_{safe_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# ============================================================
# 11. SAVE CONFIGURATION AND METADATA
# ============================================================

print("\nSaving experiment metadata...")

metadata = {

    "model": "Weighted XGBoost Multiclass",

    "shap_version": shap.__version__,

    "explainer_method": "Interventional TreeExplainer",

    "background_method": (
        "Random sample from training split"
    ),

    "background_samples_used": len(X_background),

    "explanation_samples": len(X_explain),

    "feature_count": len(feature_columns),

    "class_count": len(class_names),

    "class_names": class_names,

    "random_state": RANDOM_STATE,

    "shap_array_shape": list(shap_array.shape),

    "aggregation": (
        "Mean absolute SHAP across explanation "
        "samples and output classes"
    ),

    "summary_plot_type": (
        "Separate two-dimensional class-specific beeswarm plots"
    ),

    "shap_calculation_time_seconds": round(
        shap_calculation_time,
        2
    ),

    "explainer_initialization_time_seconds": round(
        explainer_time,
        2
    ),

    "feature_perturbation": "interventional",

    "model_output": "raw model output"
}

metadata_path = os.path.join(
    REPORT_DIR,
    "shap_configuration.json"
)

with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

print("Saved:", metadata_path)


# ============================================================
# 12. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("SHAP EXPLAINABILITY COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated reports:")

print("1.", importance_path)

print("2.", class_importance_path)

print("3.", metadata_path)

print("\nGenerated graphs:")

print("1.", global_bar_path)

for class_name in selected_classes:

    safe_name = (
        class_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    print(
        "2.",
        os.path.join(
            OUTPUT_DIR,
            f"shap_summary_{safe_name}.png"
        )
    )

print("\nFinal SHAP array shape:", shap_array.shape)

print("Background samples:", len(X_background))

print("Explanation samples:", len(X_explain))

print("\nAll SHAP outputs have been saved.")
