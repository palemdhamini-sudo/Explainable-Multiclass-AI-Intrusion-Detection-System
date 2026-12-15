
"""
BOT FALSE-NEGATIVE FEATURE ANALYSIS
AI-Based Intrusion Detection System

Purpose:
Compare correctly classified Bot records with Bot records
incorrectly classified as BENIGN.

This is a descriptive test-set error analysis.
It does not retrain the model or tune decision thresholds.
"""

import json
import pickle
import warnings
import zlib
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "dataset/processed/splits/test.parquet"

MODEL_PATH = (
    ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"
)

ENCODER_PATH = (
    ROOT / "outputs/models/cicids2017_label_encoder.pkl"
)

FEATURE_PATH = (
    ROOT / "outputs/models/cicids2017_feature_columns.pkl"
)

OUTPUT_DIR = (
    ROOT / "outputs/reports/atrs_multiclass/bot_error_analysis"
)

GRAPH_DIR = (
    ROOT / "outputs/graphs/atrs_multiclass/bot_error_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = sorted_p * n / np.arange(1, n + 1)

    # Enforce monotonicity
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n, dtype=float)

    result[order] = adjusted

    return result


# ============================================================
# 3. LOAD MODEL AND ARTIFACTS
# ============================================================

print("=" * 70)
print("BOT FALSE-NEGATIVE FEATURE ANALYSIS")
print("=" * 70)

print("\nLoading model and artifacts...")


print("\nLoading compressed XGBoost model...")

with open(MODEL_PATH, "rb") as f:
    compressed_data = f.read()

decompressed_data = zlib.decompress(compressed_data)

model = pickle.loads(decompressed_data)

print("Model loaded successfully.")
print("Model type:", type(model).__name__)
print("Number of classes:", len(model.classes_))
print("Number of features:", model.n_features_in_)


encoder = joblib.load(ENCODER_PATH)

print("Label encoder loaded successfully.")
print("Encoder type:", type(encoder).__name__)
print("Number of classes:", len(encoder.classes_))
print("Classes:", encoder.classes_)

with open(FEATURE_PATH, "rb") as f:
    feature_columns = pickle.load(f)

print("Model loaded successfully.")
print("Number of model features:", len(feature_columns))


# ============================================================
# 4. LOAD TEST DATA AND SELECT BOT RECORDS
# ============================================================

print("\nLoading test dataset...")

test_df = pd.read_parquet(TEST_PATH)

test_df["Label"] = (
    test_df["Label"].astype(str).str.strip()
)

bot_df = test_df.loc[
    test_df["Label"] == "Bot"
].copy()

print("Test dataset shape:", test_df.shape)
print("Total Bot records:", len(bot_df))

if len(bot_df) == 0:
    raise ValueError("No Bot records found in test dataset.")

missing_features = [
    col for col in feature_columns
    if col not in bot_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X_bot = bot_df[feature_columns].copy()

X_bot = X_bot.replace(
    [np.inf, -np.inf], np.nan
)

if X_bot.isnull().any().any():
    raise ValueError(
        "Missing or infinite values found in Bot features."
    )

X_bot = X_bot.astype(np.float32)


# ============================================================
# 5. PREDICT BOT RECORDS
# ============================================================

print("\nPredicting Bot records...")

probabilities = model.predict_proba(X_bot)

predicted_ids = np.argmax(
    probabilities, axis=1
)

predicted_labels = encoder.inverse_transform(
    predicted_ids
)

bot_id = int(
    np.where(encoder.classes_ == "Bot")[0][0]
)

benign_id = int(
    np.where(encoder.classes_ == "BENIGN")[0][0]
)

bot_probability = probabilities[:, bot_id]

benign_probability = probabilities[:, benign_id]

attack_probability = 1.0 - benign_probability

# Three mutually exclusive groups
correct_mask = predicted_ids == bot_id

missed_benign_mask = predicted_ids == benign_id

other_error_mask = (
    (~correct_mask) & (~missed_benign_mask)
)

print("\nBOT PREDICTION DISTRIBUTION")
print("-" * 45)

print("Correctly predicted Bot:", int(correct_mask.sum()))
print("Predicted as BENIGN:", int(missed_benign_mask.sum()))
print("Predicted as other attack:", int(other_error_mask.sum()))

# ============================================================
# 6. SAVE RECORD-LEVEL PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "TestRowIndex": bot_df.index.to_numpy(),
    "ActualClass": "Bot",
    "PredictedClass": predicted_labels,
    "BotProbability": bot_probability,
    "BenignProbability": benign_probability,
    "AttackProbability": attack_probability,
    "AttackLikelihoodScore": attack_probability * 100
})

prediction_df["PredictionGroup"] = np.select(
    [
        correct_mask,
        missed_benign_mask,
        other_error_mask
    ],
    [
        "Correct_Bot",
        "Missed_As_BENIGN",
        "Other_Attack_Error"
    ],
    default="Unknown"
)

prediction_df.to_csv(
    OUTPUT_DIR / "bot_record_predictions.csv",
    index=False
)


# ============================================================
# 7. FEATURE GROUP COMPARISON
# ============================================================

print("\nComparing feature distributions...")

correct_data = X_bot.loc[correct_mask].reset_index(drop=True)

missed_data = X_bot.loc[
    missed_benign_mask
].reset_index(drop=True)

if len(correct_data) < 2 or len(missed_data) < 2:
    raise ValueError(
        "Insufficient records for feature comparison."
    )

results = []

for feature in feature_columns:

    correct_values = correct_data[feature].to_numpy(
        dtype=np.float64
    )

    missed_values = missed_data[feature].to_numpy(
        dtype=np.float64
    )

    correct_mean = float(np.mean(correct_values))
    missed_mean = float(np.mean(missed_values))

    correct_median = float(np.median(correct_values))
    missed_median = float(np.median(missed_values))

    correct_std = float(np.std(correct_values, ddof=1))
    missed_std = float(np.std(missed_values, ddof=1))

    # Pooled standard deviation
    n1 = len(correct_values)
    n2 = len(missed_values)

    pooled_variance = (
        ((n1 - 1) * correct_std ** 2)
        + ((n2 - 1) * missed_std ** 2)
    ) / (n1 + n2 - 2)

    pooled_std = np.sqrt(pooled_variance)

    if pooled_std > 1e-12:
        standardized_difference = (
            missed_mean - correct_mean
        ) / pooled_std
    else:
        standardized_difference = 0.0

    try:
        test_result = mannwhitneyu(
            missed_values,
            correct_values,
            alternative="two-sided",
            method="asymptotic"
        )

        p_value = float(test_result.pvalue)

    except ValueError:
        p_value = 1.0

    results.append({
        "Feature": feature,

        "CorrectBot_Mean": correct_mean,
        "MissedBot_Mean": missed_mean,
        "MeanDifference": missed_mean - correct_mean,

        "CorrectBot_Median": correct_median,
        "MissedBot_Median": missed_median,
        "MedianDifference": missed_median - correct_median,

        "CorrectBot_Std": correct_std,
        "MissedBot_Std": missed_std,

        "StandardizedMeanDifference": standardized_difference,

        "AbsoluteEffectSize": abs(
            standardized_difference
        ),

        "MannWhitney_PValue": p_value
    })


# ============================================================
# 8. MULTIPLE TESTING CORRECTION
# ============================================================

results_df = pd.DataFrame(results)

results_df["MannWhitney_BH_QValue"] = (
    benjamini_hochberg(
        results_df["MannWhitney_PValue"].to_numpy()
    )
)

results_df["BH_Significant_0.05"] = (
    results_df["MannWhitney_BH_QValue"] < 0.05
)

results_df = results_df.sort_values(
    "AbsoluteEffectSize",
    ascending=False
).reset_index(drop=True)

results_df.insert(
    0,
    "EffectSizeRank",
    np.arange(1, len(results_df) + 1)
)

results_df.to_csv(
    OUTPUT_DIR / "bot_feature_comparison.csv",
    index=False
)


# ============================================================
# 9. SUMMARY STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("BOT FEATURE ANALYSIS RESULTS")
print("=" * 70)

print("\nPrediction groups:")
print("Correct Bot:", len(correct_data))
print("Missed as BENIGN:", len(missed_data))
print("Other attack errors:", int(other_error_mask.sum()))

print("\nTOP 15 FEATURES BY ABSOLUTE STANDARDIZED DIFFERENCE")

display_columns = [
    "Feature",
    "CorrectBot_Median",
    "MissedBot_Median",
    "StandardizedMeanDifference",
    "MannWhitney_BH_QValue"
]

print(
    results_df[display_columns]
    .head(15)
    .to_string(index=False)
)

significant_count = int(
    results_df["BH_Significant_0.05"].sum()
)

print("\nFeatures significant after BH correction:", significant_count)

# ============================================================
# 10. SAVE SUMMARY JSON
# ============================================================

summary = {
    "analysis": "Bot false-negative feature comparison",

    "test_bot_records": int(len(bot_df)),

    "correctly_predicted_bot": int(correct_mask.sum()),

    "predicted_as_benign": int(
        missed_benign_mask.sum()
    ),

    "predicted_as_other_attack": int(
        other_error_mask.sum()
    ),

    "features_compared": int(len(feature_columns)),

    "mann_whitney_bh_significant_features": significant_count,

    "ranking_method": (
        "Absolute standardized mean difference"
    ),

    "statistical_test": (
        "Two-sided Mann-Whitney U test"
    ),

    "multiple_testing_correction": (
        "Benjamini-Hochberg"
    ),

    "interpretation_warning": (
        "Exploratory test-set analysis. "
        "The missed group is small. "
        "Feature associations are not causal, "
        "and p-values do not establish generalization."
    )
}

with open(
    OUTPUT_DIR / "bot_error_analysis_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# 11. FEATURE EFFECT SIZE GRAPH
# ============================================================

top_features = results_df.head(15).copy()

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["Feature"][::-1],
    top_features["StandardizedMeanDifference"][::-1]
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=1
)

plt.xlabel(
    "Standardized Mean Difference "
    "(Missed Bot - Correct Bot)"
)

plt.ylabel("Feature")

plt.title(
    "Bot False-Negative Feature Differences"
)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "bot_feature_effect_sizes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. FEATURE DISTRIBUTION BOXPLOTS
# ============================================================

box_features = results_df.head(6)["Feature"].tolist()

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 9)
)

for ax, feature in zip(
    axes.flatten(),
    box_features
):

    ax.boxplot(
        [
            correct_data[feature].to_numpy(),
            missed_data[feature].to_numpy()
        ],
        tick_labels=[
            f"Correct Bot\n(n={len(correct_data)})",
            f"Missed Bot\n(n={len(missed_data)})"
        ],
        showfliers=False
    )

    ax.set_title(feature, fontsize=9)

    ax.set_ylabel("Feature value")

    ax.tick_params(axis="x", labelsize=8)

fig.suptitle(
    "Top Feature Distributions: Correct vs Missed Bot",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "bot_feature_distribution_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\nSaved reports:")
print(OUTPUT_DIR)

print("\nSaved graphs:")
print(GRAPH_DIR)

print("\nGenerated files:")
print("- bot_record_predictions.csv")
print("- bot_feature_comparison.csv")
print("- bot_error_analysis_summary.json")
print("- bot_feature_effect_sizes.png")
print("- bot_feature_distribution_boxplots.png")

print("\n" + "=" * 70)
print("BOT FALSE-NEGATIVE ANALYSIS COMPLETED")
print("=" * 70)
