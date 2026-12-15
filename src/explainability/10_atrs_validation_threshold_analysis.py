
from pathlib import Path
import json
import pickle
import zlib

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"
ENCODER_PATH = ROOT / "outputs/models/cicids2017_label_encoder.pkl"
FEATURE_PATH = ROOT / "outputs/models/cicids2017_feature_columns.pkl"

VALIDATION_PATH = (
    ROOT / "dataset/processed/splits/validation.parquet"
)

OUTPUT_DIR = (
    ROOT / "outputs/reports/atrs_multiclass/"
    "validation_threshold_analysis"
)

GRAPH_DIR = (
    ROOT / "outputs/graphs/atrs_multiclass/"
    "validation_threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


# Thresholds to compare
THRESHOLDS = [0.50, 0.45, 0.40, 0.35, 0.30, 0.25]


# ============================================================
# LOAD MODEL AND ARTIFACTS
# ============================================================

def load_artifacts():

    print("\nLoading model and artifacts...")

    # Model is zlib-compressed pickle
    with open(MODEL_PATH, "rb") as f:
        compressed_data = f.read()

    model = pickle.loads(zlib.decompress(compressed_data))

    # Encoder was saved using Joblib
    encoder = joblib.load(ENCODER_PATH)

    # Feature columns were saved using standard pickle
    with open(FEATURE_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    assert len(model.classes_) == 15
    assert len(encoder.classes_) == 15
    assert model.n_features_in_ == len(feature_columns) == 78

    assert list(model.classes_) == list(range(15))

    print("Model loaded:", type(model).__name__)
    print("Number of classes:", len(encoder.classes_))
    print("Number of features:", len(feature_columns))

    return model, encoder, feature_columns


# ============================================================
# EVALUATE A SINGLE THRESHOLD
# ============================================================

def evaluate_threshold(
    threshold,
    y_attack,
    attack_probabilities,
    actual_labels,
    predicted_class_ids,
    benign_id,
    bot_id
):

    predictions = (
        attack_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_attack,
        predictions,
        labels=[0, 1]
    ).ravel()

    benign_mask = actual_labels == benign_id
    bot_mask = actual_labels == bot_id

    bot_count = int(bot_mask.sum())

    # Attack-level detection of actual Bot records
    bot_detected = int(
        predictions[bot_mask].sum()
    )

    bot_attack_recall = (
        bot_detected / bot_count
        if bot_count else 0.0
    )

    # Original multiclass Bot classification recall.
    # This does not change when the ATRS threshold changes.
    bot_multiclass_correct = int(
        (
            predicted_class_ids[bot_mask] == bot_id
        ).sum()
    )

    bot_multiclass_recall = (
        bot_multiclass_correct / bot_count
        if bot_count else 0.0
    )

    benign_count = int(benign_mask.sum())

    benign_false_positive_rate = (
        fp / benign_count
        if benign_count else 0.0
    )

    return {
        "Threshold": float(threshold),

        "TrueNegatives": int(tn),
        "FalsePositives": int(fp),
        "FalseNegatives": int(fn),
        "TruePositives": int(tp),

        "AttackPrecision": float(
            precision_score(
                y_attack,
                predictions,
                zero_division=0
            )
        ),

        "AttackRecall": float(
            recall_score(
                y_attack,
                predictions,
                zero_division=0
            )
        ),

        "AttackF1": float(
            f1_score(
                y_attack,
                predictions,
                zero_division=0
            )
        ),

        "BenignFalsePositiveRate": float(
            benign_false_positive_rate
        ),

        "BotTotal": bot_count,
        "BotDetectedAsAttack": bot_detected,

        "BotAttackDetectionRecall": float(
            bot_attack_recall
        ),

        "BotCorrectlyClassifiedAsBot": (
            bot_multiclass_correct
        ),

        "BotMulticlassRecall": float(
            bot_multiclass_recall
        ),

        "TotalAlerts": int(predictions.sum())
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ATRS VALIDATION THRESHOLD ANALYSIS")
    print("=" * 70)

    model, encoder, feature_columns = load_artifacts()

    # --------------------------------------------------------
    # 1. Load validation dataset
    # --------------------------------------------------------

    print("\nLoading validation dataset...")

    validation_df = pd.read_parquet(VALIDATION_PATH)

    print("Validation shape:", validation_df.shape)

    X_val = validation_df[feature_columns].copy()

    if not np.isfinite(
        X_val.to_numpy(dtype=np.float32)
    ).all():
        raise ValueError(
            "Non-finite values found in validation features."
        )

    # Encode actual class labels
    if pd.api.types.is_numeric_dtype(validation_df["Label"]):

        y_class = validation_df["Label"].to_numpy(
            dtype=np.int32
        )

    else:

        y_class = encoder.transform(
            validation_df["Label"].astype(str).str.strip()
        ).astype(np.int32)

    benign_id = int(encoder.transform(["BENIGN"])[0])
    bot_id = int(encoder.transform(["Bot"])[0])

    y_attack = (y_class != benign_id).astype(int)

    print("Total validation records:", len(validation_df))
    print("Actual attacks:", int(y_attack.sum()))
    print("Actual benign:", int((y_attack == 0).sum()))
    print("Actual Bot records:", int((y_class == bot_id).sum()))

    # --------------------------------------------------------
    # 2. Generate probabilities
    # --------------------------------------------------------

    print("\nGenerating validation probabilities...")

    probabilities = model.predict_proba(X_val)

    # Locate BENIGN probability using model class IDs
    benign_positions = np.where(
        model.classes_ == benign_id
    )[0]

    if len(benign_positions) != 1:
        raise ValueError(
            "Could not uniquely locate BENIGN model probability."
        )

    benign_probability = probabilities[
        :, benign_positions[0]
    ]

    attack_probability = 1.0 - benign_probability

    if not np.isfinite(attack_probability).all():
        raise ValueError("Non-finite attack probabilities found.")

    if (
        (attack_probability < 0).any()
        or (attack_probability > 1).any()
    ):
        raise ValueError("Invalid attack probabilities found.")

    # Original multiclass predictions
    predicted_class_ids = model.classes_[
        np.argmax(probabilities, axis=1)
    ].astype(np.int32)

    print("Probability generation completed.")

    # --------------------------------------------------------
    # 3. Evaluate thresholds
    # --------------------------------------------------------

    print("\nEvaluating thresholds...")

    results = []

    for threshold in THRESHOLDS:

        result = evaluate_threshold(
            threshold=threshold,
            y_attack=y_attack,
            attack_probabilities=attack_probability,
            actual_labels=y_class,
            predicted_class_ids=predicted_class_ids,
            benign_id=benign_id,
            bot_id=bot_id
        )

        results.append(result)

        print(
            f"Threshold: {threshold:.2f} | "
            f"Precision: {result['AttackPrecision']:.6f} | "
            f"Recall: {result['AttackRecall']:.6f} | "
            f"F1: {result['AttackF1']:.6f} | "
            f"Benign FPR: {result['BenignFalsePositiveRate']:.6f} | "
            f"Bot detection recall: "
            f"{result['BotAttackDetectionRecall']:.6f}"
        )

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # 4. Save threshold comparison
    # --------------------------------------------------------

    results_path = OUTPUT_DIR / "validation_threshold_comparison.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    # --------------------------------------------------------
    # 5. Save probability summary
    # --------------------------------------------------------

    bot_mask = y_class == bot_id
    benign_mask = y_class == benign_id

    probability_summary = {
        "dataset": "CICIDS2017 validation",
        "total_records": int(len(validation_df)),
        "total_attack_records": int(y_attack.sum()),
        "total_benign_records": int(benign_mask.sum()),
        "total_bot_records": int(bot_mask.sum()),

        "mean_attack_probability": float(
            attack_probability.mean()
        ),

        "bot_attack_probability": {
            "mean": float(attack_probability[bot_mask].mean()),
            "median": float(np.median(attack_probability[bot_mask])),
            "minimum": float(attack_probability[bot_mask].min()),
            "maximum": float(attack_probability[bot_mask].max())
        },

        "thresholds_evaluated": THRESHOLDS,

        "note": (
            "Thresholds are evaluated on validation data only. "
            "Attack detection recall for Bot is distinct from "
            "multiclass Bot classification recall."
        )
    }

    with open(
        OUTPUT_DIR / "validation_probability_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            probability_summary,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # 6. Plot precision and recall
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        results_df["Threshold"],
        results_df["AttackPrecision"],
        marker="o",
        label="Attack Precision"
    )

    plt.plot(
        results_df["Threshold"],
        results_df["AttackRecall"],
        marker="s",
        label="Attack Recall"
    )

    plt.plot(
        results_df["Threshold"],
        results_df["BotAttackDetectionRecall"],
        marker="^",
        label="Bot Attack Detection Recall"
    )

    plt.xlabel("ATRS Threshold")
    plt.ylabel("Metric Value")
    plt.title("ATRS Threshold Performance on Validation Data")

    plt.xticks(THRESHOLDS)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "atrs_validation_threshold_metrics.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 7. Plot benign false-positive rate
    # --------------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.plot(
        results_df["Threshold"],
        results_df["BenignFalsePositiveRate"],
        marker="o"
    )

    plt.xlabel("ATRS Threshold")
    plt.ylabel("Benign False-Positive Rate")
    plt.title("Benign False-Positive Rate Across ATRS Thresholds")

    plt.xticks(THRESHOLDS)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "atrs_validation_benign_fpr.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # 8. Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("VALIDATION THRESHOLD COMPARISON")
    print("=" * 70)

    display_columns = [
        "Threshold",
        "AttackPrecision",
        "AttackRecall",
        "AttackF1",
        "BenignFalsePositiveRate",
        "BotAttackDetectionRecall",
        "BotMulticlassRecall",
        "TotalAlerts"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSaved reports:")
    print(OUTPUT_DIR)

    print("\nSaved graphs:")
    print(GRAPH_DIR)

    print("\n" + "=" * 70)
    print("ATRS VALIDATION THRESHOLD ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
