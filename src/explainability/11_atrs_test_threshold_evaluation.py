
from pathlib import Path
import json
import pickle
import zlib

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"
ENCODER_PATH = ROOT / "outputs/models/cicids2017_label_encoder.pkl"
FEATURE_PATH = ROOT / "outputs/models/cicids2017_feature_columns.pkl"

TEST_PATH = ROOT / "dataset/processed/splits/test.parquet"

OUTPUT_DIR = (
    ROOT / "outputs/reports/atrs_multiclass/"
    "test_threshold_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.50, 0.35, 0.25]


def main():

    print("=" * 70)
    print("ATRS FINAL TEST THRESHOLD EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load artifacts
    # --------------------------------------------------------

    print("\nLoading model and artifacts...")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.loads(zlib.decompress(f.read()))

    encoder = joblib.load(ENCODER_PATH)

    with open(FEATURE_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    assert len(model.classes_) == 15
    assert len(feature_columns) == 78

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # 2. Load untouched test dataset
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    df = pd.read_parquet(TEST_PATH)

    X_test = df[feature_columns].copy()

    if not np.isfinite(
        X_test.to_numpy(dtype=np.float32)
    ).all():
        raise ValueError("Non-finite test features found.")

    if pd.api.types.is_numeric_dtype(df["Label"]):

        y_class = df["Label"].to_numpy(dtype=np.int32)

    else:

        y_class = encoder.transform(
            df["Label"].astype(str).str.strip()
        ).astype(np.int32)

    benign_id = int(encoder.transform(["BENIGN"])[0])
    bot_id = int(encoder.transform(["Bot"])[0])

    y_attack = (y_class != benign_id).astype(int)

    print("Test records:", len(df))
    print("Attack records:", int(y_attack.sum()))
    print("Benign records:", int((y_attack == 0).sum()))
    print("Bot records:", int((y_class == bot_id).sum()))

    # --------------------------------------------------------
    # 3. Generate probabilities
    # --------------------------------------------------------

    print("\nGenerating test probabilities...")

    probabilities = model.predict_proba(X_test)

    benign_position = np.where(
        model.classes_ == benign_id
    )[0]

    if len(benign_position) != 1:
        raise ValueError("BENIGN probability not found.")

    benign_probability = probabilities[:, benign_position[0]]

    attack_probability = 1.0 - benign_probability

    predicted_class_ids = model.classes_[
        np.argmax(probabilities, axis=1)
    ].astype(np.int32)

    # --------------------------------------------------------
    # 4. Evaluate fixed thresholds
    # --------------------------------------------------------

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            attack_probability >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_attack,
            predictions,
            labels=[0, 1]
        ).ravel()

        benign_mask = y_class == benign_id
        bot_mask = y_class == bot_id

        bot_count = int(bot_mask.sum())

        bot_alerts = int(
            predictions[bot_mask].sum()
        )

        bot_correct_multiclass = int(
            (predicted_class_ids[bot_mask] == bot_id).sum()
        )

        benign_count = int(benign_mask.sum())

        result = {
            "Threshold": threshold,

            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),

            "AttackPrecision": float(
                precision_score(
                    y_attack, predictions, zero_division=0
                )
            ),

            "AttackRecall": float(
                recall_score(
                    y_attack, predictions, zero_division=0
                )
            ),

            "AttackF1": float(
                f1_score(
                    y_attack, predictions, zero_division=0
                )
            ),

            "BenignFPR": float(
                fp / benign_count
            ),

            "BotTotal": bot_count,
            "BotDetectedAsAttack": bot_alerts,

            "BotAttackDetectionRecall": float(
                bot_alerts / bot_count
            ),

            "BotCorrectlyClassified": bot_correct_multiclass,

            "BotMulticlassRecall": float(
                bot_correct_multiclass / bot_count
            ),

            "TotalAlerts": int(predictions.sum()),

            "ROC_AUC": float(
                roc_auc_score(y_attack, attack_probability)
            ),

            "AveragePrecision": float(
                average_precision_score(
                    y_attack, attack_probability
                )
            ),

            "BrierScore": float(
                brier_score_loss(
                    y_attack, attack_probability
                )
            )
        }

        results.append(result)

        print(
            f"\nThreshold: {threshold:.2f}\n"
            f"Attack Precision: {result['AttackPrecision']:.6f}\n"
            f"Attack Recall: {result['AttackRecall']:.6f}\n"
            f"Attack F1: {result['AttackF1']:.6f}\n"
            f"Benign FPR: {result['BenignFPR']:.6f}\n"
            f"Bot Attack Detection Recall: "
            f"{result['BotAttackDetectionRecall']:.6f}\n"
            f"Bot Multiclass Recall: "
            f"{result['BotMulticlassRecall']:.6f}"
        )

    # --------------------------------------------------------
    # 5. Save results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "test_threshold_comparison.csv",
        index=False
    )

    summary = {
        "dataset": "CICIDS2017 untouched test split",
        "total_records": int(len(df)),
        "thresholds": THRESHOLDS,
        "results": results,
        "note": (
            "Thresholds were selected for comparison using "
            "validation results. Test results were not used "
            "for threshold selection."
        )
    }

    with open(
        OUTPUT_DIR / "test_threshold_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    # --------------------------------------------------------
    # 6. Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TEST THRESHOLD COMPARISON")
    print("=" * 70)

    columns = [
        "Threshold",
        "AttackPrecision",
        "AttackRecall",
        "AttackF1",
        "BenignFPR",
        "BotAttackDetectionRecall",
        "BotMulticlassRecall",
        "TotalAlerts"
    ]

    print(
        results_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nReports saved:")
    print(OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("TEST THRESHOLD EVALUATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
