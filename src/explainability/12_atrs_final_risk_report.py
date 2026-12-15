
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "outputs/reports/atrs_multiclass/"
    / "multiclass_attack_likelihood_test.csv"
)

REPORT_DIR = (
    ROOT
    / "outputs/reports/atrs_multiclass/"
    / "final_risk_report"
)

GRAPH_DIR = (
    ROOT
    / "outputs/graphs/atrs_multiclass/"
    / "final_risk_report"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# Fixed attack-likelihood bands.
# These are descriptive probability bands, not severity labels.
RISK_BINS = [-0.001, 25, 50, 75, 100]
RISK_LABELS = [
    "Low",
    "Moderate",
    "High",
    "Critical"
]

# Operational alert threshold selected provisionally
# using validation results.
ALERT_THRESHOLD = 0.35


# ============================================================
# LOAD EXISTING TEST PREDICTIONS
# ============================================================

print("=" * 70)
print("FINAL MULTICLASS ATRS RISK REPORT")
print("=" * 70)

print("\nLoading existing test predictions...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input report not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "ActualClassID",
    "ActualClass",
    "PredictedClassID",
    "PredictedClass",
    "AttackProbability",
    "AttackLikelihoodScore",
    "BenignProbability"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

print("Records loaded:", len(df))


# ============================================================
# VALIDATE PROBABILITY VALUES
# ============================================================

probability = pd.to_numeric(
    df["AttackProbability"],
    errors="coerce"
)

score = pd.to_numeric(
    df["AttackLikelihoodScore"],
    errors="coerce"
)

if probability.isna().any() or score.isna().any():
    raise ValueError(
        "Missing or invalid attack probability values found."
    )

if not probability.between(0, 1).all():
    raise ValueError(
        "Attack probabilities must be between 0 and 1."
    )

if not score.between(0, 100).all():
    raise ValueError(
        "Attack likelihood scores must be between 0 and 100."
    )

# Verify that score and probability are consistent.
if not np.allclose(
    score.to_numpy(),
    probability.to_numpy() * 100,
    atol=0.001
):
    raise ValueError(
        "AttackLikelihoodScore does not match "
        "AttackProbability multiplied by 100."
    )


# ============================================================
# ASSIGN ATTACK-LIKELIHOOD LEVELS
# ============================================================

print("\nAssigning attack-likelihood categories...")

df["AttackLikelihoodLevel"] = pd.cut(
    score,
    bins=RISK_BINS,
    labels=RISK_LABELS,
    right=True
)

df["AttackAlert"] = np.where(
    probability >= ALERT_THRESHOLD,
    "Alert",
    "No Alert"
)

df["AttackAlertThreshold"] = ALERT_THRESHOLD

df["PredictionCorrect"] = (
    df["ActualClassID"] == df["PredictedClassID"]
)


# ============================================================
# SAVE COMPLETE PER-RECORD REPORT
# ============================================================

record_file = REPORT_DIR / "atrs_final_record_level_report.csv"

df.to_csv(record_file, index=False)

print("Record-level report saved:", record_file)


# ============================================================
# CATEGORY SUMMARY
# ============================================================

print("\nCalculating attack-likelihood category summary...")

category_summary = (
    df.groupby(
        "AttackLikelihoodLevel",
        observed=False
    )
    .agg(
        RecordCount=("AttackProbability", "size"),
        MeanAttackProbability=("AttackProbability", "mean"),
        MeanAttackLikelihoodScore=("AttackLikelihoodScore", "mean"),
        MinimumScore=("AttackLikelihoodScore", "min"),
        MaximumScore=("AttackLikelihoodScore", "max"),
        ActualAttackRecords=(
            "ActualClass",
            lambda x: (x != "BENIGN").sum()
        ),
        ActualBenignRecords=(
            "ActualClass",
            lambda x: (x == "BENIGN").sum()
        ),
        CorrectPredictions=("PredictionCorrect", "sum")
    )
    .reset_index()
)

category_summary["RecordPercentage"] = (
    category_summary["RecordCount"]
    / len(df) * 100
)

category_summary["AttackShareWithinCategory"] = np.where(
    category_summary["RecordCount"] > 0,
    category_summary["ActualAttackRecords"]
    / category_summary["RecordCount"] * 100,
    0
)

category_file = REPORT_DIR / "atrs_category_summary.csv"

category_summary.to_csv(
    category_file,
    index=False
)


# ============================================================
# TRAFFIC-CLASS-WISE SUMMARY
# ============================================================

print("Calculating traffic-class-wise summary...")

class_summary = (
    df.groupby(
        "ActualClass",
        observed=False
    )
    .agg(
        RecordCount=("AttackProbability", "size"),
        MeanAttackProbability=("AttackProbability", "mean"),
        MeanAttackLikelihoodScore=("AttackLikelihoodScore", "mean"),
        MedianAttackLikelihoodScore=("AttackLikelihoodScore", "median"),
        MinimumScore=("AttackLikelihoodScore", "min"),
        MaximumScore=("AttackLikelihoodScore", "max"),
        Alerts=("AttackAlert", lambda x: (x == "Alert").sum()),
        CorrectPredictions=("PredictionCorrect", "sum")
    )
    .reset_index()
)

class_summary["AlertRecall"] = np.where(
    class_summary["RecordCount"] > 0,
    class_summary["Alerts"] / class_summary["RecordCount"],
    0
)

class_summary["PredictionAccuracy"] = np.where(
    class_summary["RecordCount"] > 0,
    class_summary["CorrectPredictions"]
    / class_summary["RecordCount"],
    0
)

class_file = REPORT_DIR / "atrs_class_wise_summary.csv"

class_summary.to_csv(
    class_file,
    index=False
)


# ============================================================
# RISK CATEGORY VS ACTUAL CLASS
# ============================================================

category_class = pd.crosstab(
    df["ActualClass"],
    df["AttackLikelihoodLevel"],
    dropna=False
)

category_class_file = (
    REPORT_DIR / "atrs_category_by_actual_class.csv"
)

category_class.to_csv(category_class_file)


# ============================================================
# ALERT SUMMARY
# ============================================================

alert_summary = (
    df.groupby("AttackAlert")
    .agg(
        RecordCount=("AttackProbability", "size"),
        ActualAttackRecords=(
            "ActualClass",
            lambda x: (x != "BENIGN").sum()
        ),
        ActualBenignRecords=(
            "ActualClass",
            lambda x: (x == "BENIGN").sum()
        )
    )
    .reset_index()
)

alert_file = REPORT_DIR / "atrs_alert_summary.csv"

alert_summary.to_csv(alert_file, index=False)


# ============================================================
# OVERALL METRICS
# ============================================================

attack_mask = df["ActualClass"] != "BENIGN"
benign_mask = ~attack_mask
alert_mask = df["AttackProbability"] >= ALERT_THRESHOLD

tp = int((alert_mask & attack_mask).sum())
fp = int((alert_mask & benign_mask).sum())
fn = int((~alert_mask & attack_mask).sum())
tn = int((~alert_mask & benign_mask).sum())

precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

benign_fpr = (
    fp / (fp + tn)
    if (fp + tn) else 0
)

metrics = {
    "dataset": "CICIDS2017",
    "evaluation_split": "Untouched test set",
    "total_records": int(len(df)),
    "actual_attack_records": int(attack_mask.sum()),
    "actual_benign_records": int(benign_mask.sum()),
    "attack_alert_threshold": ALERT_THRESHOLD,
    "true_positive": tp,
    "false_positive": fp,
    "false_negative": fn,
    "true_negative": tn,
    "attack_precision": precision,
    "attack_recall": recall,
    "attack_f1": f1,
    "benign_false_positive_rate": benign_fpr,
    "category_definitions": {
        "Low": "0 to 25",
        "Moderate": "Greater than 25 to 50",
        "High": "Greater than 50 to 75",
        "Critical": "Greater than 75 to 100"
    },
    "interpretation": (
        "Categories represent model-estimated attack likelihood, "
        "not real-world attack severity."
    )
}

metrics_file = REPORT_DIR / "atrs_final_metrics.json"

with open(metrics_file, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)


# ============================================================
# GRAPH 1: CATEGORY DISTRIBUTION
# ============================================================

print("\nGenerating publication-ready graphs...")

counts = (
    df["AttackLikelihoodLevel"]
    .value_counts(sort=False)
    .reindex(RISK_LABELS, fill_value=0)
)

plt.figure(figsize=(9, 5))

plt.bar(
    counts.index.astype(str),
    counts.values
)

plt.title("Distribution of ATRS Attack-Likelihood Levels")
plt.xlabel("Attack-Likelihood Level")
plt.ylabel("Number of Records")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "atrs_category_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# GRAPH 2: ACTUAL CLASS-WISE MEAN SCORE
# ============================================================

plot_df = class_summary.sort_values(
    "MeanAttackLikelihoodScore",
    ascending=True
)

plt.figure(figsize=(11, 8))

plt.barh(
    plot_df["ActualClass"],
    plot_df["MeanAttackLikelihoodScore"]
)

plt.title("Mean ATRS Attack-Likelihood Score by Traffic Class")
plt.xlabel("Mean Attack-Likelihood Score")
plt.ylabel("Actual Traffic Class")
plt.xlim(0, 100)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "atrs_class_wise_mean_score.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# GRAPH 3: ATTACK SCORE DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 5))

plt.hist(
    df.loc[benign_mask, "AttackLikelihoodScore"],
    bins=50,
    alpha=0.7,
    label="BENIGN"
)

plt.hist(
    df.loc[attack_mask, "AttackLikelihoodScore"],
    bins=50,
    alpha=0.7,
    label="ATTACK"
)

plt.title("ATRS Score Distribution: Benign vs Attack Traffic")
plt.xlabel("Attack-Likelihood Score")
plt.ylabel("Number of Records")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "atrs_benign_vs_attack_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# GRAPH 4: ALERT CONFUSION MATRIX
# ============================================================

confusion = np.array([
    [tn, fp],
    [fn, tp]
])

plt.figure(figsize=(7, 6))

plt.imshow(confusion)

plt.title(
    f"ATRS Attack Alert Confusion Matrix "
    f"(Threshold = {ALERT_THRESHOLD})"
)

plt.xticks(
    [0, 1],
    ["No Alert", "Alert"]
)

plt.yticks(
    [0, 1],
    ["BENIGN", "ATTACK"]
)

plt.xlabel("Predicted Alert")
plt.ylabel("Actual Traffic")

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            f"{confusion[i, j]:,}",
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "atrs_alert_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL ATRS CATEGORY SUMMARY")
print("=" * 70)

print(
    category_summary[
        [
            "AttackLikelihoodLevel",
            "RecordCount",
            "RecordPercentage",
            "ActualAttackRecords",
            "ActualBenignRecords"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 70)
print("FINAL ALERT PERFORMANCE")
print("=" * 70)

print(f"Threshold:        {ALERT_THRESHOLD:.2f}")
print(f"Precision:        {precision:.6f}")
print(f"Recall:           {recall:.6f}")
print(f"F1 Score:         {f1:.6f}")
print(f"Benign FPR:       {benign_fpr:.6f}")
print(f"True Positives:   {tp}")
print(f"False Positives:  {fp}")
print(f"False Negatives:  {fn}")
print(f"True Negatives:   {tn}")

print("\nReports saved to:")
print(REPORT_DIR)

print("\nGraphs saved to:")
print(GRAPH_DIR)

print("\n" + "=" * 70)
print("FINAL ATRS REPORT COMPLETED")
print("=" * 70)
