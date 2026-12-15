
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# MULTICLASS ATTACK LIKELIHOOD BASELINE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"
ENCODER_PATH = ROOT / "outputs/models/cicids2017_label_encoder.pkl"
FEATURE_PATH = ROOT / "outputs/models/cicids2017_feature_columns.pkl"
TEST_PATH = ROOT / "dataset/processed/splits/test.parquet"

OUTPUT_DIR = ROOT / "outputs/reports/atrs_multiclass"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_name(name):
    """Create a safe column name from a class label."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_")


def main():

    print("=" * 70)
    print("MULTICLASS ATTACK LIKELIHOOD BASELINE")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load model and supporting artifacts
    # --------------------------------------------------------

    print("\nLoading model and artifacts...")

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    print("Model loaded:", type(model).__name__)
    print("Number of model classes:", model.n_classes_)
    print("Number of features:", len(feature_columns))

    if model.n_classes_ != len(encoder.classes_):
        raise ValueError("Model and label encoder class counts do not match.")

    if list(model.classes_) != list(range(len(encoder.classes_))):
        raise ValueError("Unexpected model class ordering.")

    # --------------------------------------------------------
    # 2. Load untouched test dataset
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    test_df = pd.read_parquet(TEST_PATH)

    if "Label" not in test_df.columns:
        raise ValueError("Label column is missing from test dataset.")

    missing = set(feature_columns) - set(test_df.columns)

    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")

    X_test = test_df[feature_columns].astype(np.float32)
    if pd.api.types.is_numeric_dtype(test_df["Label"]):
        y_test = test_df["Label"].to_numpy(dtype=np.int32)
    else:
        y_test = encoder.transform(
            test_df["Label"].astype(str).str.strip()
        ).astype(np.int32)
    print("Test records:", len(X_test))
    print("Feature shape:", X_test.shape)

    # --------------------------------------------------------
    # 3. Generate multiclass probabilities
    # --------------------------------------------------------

    print("\nGenerating predictions and probabilities...")

    probabilities = model.predict_proba(X_test)

    if probabilities.shape[1] != len(encoder.classes_):
        raise ValueError("Probability output does not match class count.")

    predicted_ids = model.classes_[np.argmax(probabilities, axis=1)]

    predicted_confidence = np.max(probabilities, axis=1)

    benign_id = int(encoder.transform(["BENIGN"])[0])

    benign_probability = probabilities[:, benign_id]

    # Probability of belonging to any attack class.
    attack_probability = 1.0 - benign_probability

    # Transparent 0-100 likelihood component.
    attack_likelihood_score = 100.0 * attack_probability

    # --------------------------------------------------------
    # 4. Decode class predictions
    # --------------------------------------------------------

    actual_names = encoder.inverse_transform(y_test)
    predicted_names = encoder.inverse_transform(predicted_ids)

    predicted_class_probability = probabilities[
        np.arange(len(predicted_ids)),
        predicted_ids
    ]

    # --------------------------------------------------------
    # 5. Create detailed scoring report
    # --------------------------------------------------------

    results = pd.DataFrame({
        "ActualClassID": y_test,
        "ActualClass": actual_names,
        "PredictedClassID": predicted_ids,
        "PredictedClass": predicted_names,
        "PredictedClassConfidence": predicted_confidence,
        "PredictedClassProbability": predicted_class_probability,
        "BenignProbability": benign_probability,
        "AttackProbability": attack_probability,
        "AttackLikelihoodScore": attack_likelihood_score
    })

    # Preserve all 15 class probabilities for further analysis.
    for class_id, class_name in enumerate(encoder.classes_):
        column = "Probability_" + safe_name(class_name)
        results[column] = probabilities[:, class_id]

    output_csv = OUTPUT_DIR / "multiclass_attack_likelihood_test.csv"
    results.to_csv(output_csv, index=False)

    print("\nSaved scoring report:")
    print(output_csv)

    # --------------------------------------------------------
    # 6. Evaluate attack vs benign likelihood
    # --------------------------------------------------------

    print("\nEvaluating attack likelihood component...")

    actual_attack = (y_test != benign_id).astype(int)
    predicted_attack = (predicted_ids != benign_id).astype(int)

    metrics = {
        "experiment": "Multiclass attack likelihood baseline",
        "model": "xgboost_weighted_multiclass.pkl",
        "dataset": "CICIDS2017 untouched test split",
        "test_records": int(len(y_test)),
        "number_of_classes": int(len(encoder.classes_)),
        "number_of_features": int(len(feature_columns)),
        "formula": "100 * (1 - P(BENIGN))",
        "attack_probability_auc": float(
            roc_auc_score(actual_attack, attack_probability)
        ),
        "attack_probability_average_precision": float(
            average_precision_score(actual_attack, attack_probability)
        ),
        "attack_probability_brier_score": float(
            brier_score_loss(actual_attack, attack_probability)
        ),
        "binary_attack_precision_at_0_5": float(
            precision_score(actual_attack, predicted_attack, zero_division=0)
        ),
        "binary_attack_recall_at_0_5": float(
            recall_score(actual_attack, predicted_attack, zero_division=0)
        ),
        "binary_attack_f1_at_0_5": float(
            f1_score(actual_attack, predicted_attack, zero_division=0)
        ),
        "mean_attack_probability": float(np.mean(attack_probability)),
        "mean_attack_likelihood_score": float(
            np.mean(attack_likelihood_score)
        )
    }

    metrics_path = OUTPUT_DIR / "attack_likelihood_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("\nEvaluation metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    # --------------------------------------------------------
    # 7. Class-wise score analysis
    # --------------------------------------------------------

    class_summary = (
        results.groupby("ActualClass")
        .agg(
            RecordCount=("AttackLikelihoodScore", "size"),
            MeanAttackProbability=("AttackProbability", "mean"),
            MeanLikelihoodScore=("AttackLikelihoodScore", "mean"),
            MeanPredictionConfidence=("PredictedClassConfidence", "mean"),
            PredictedBenignCount=(
                "PredictedClassID",
                lambda x: int((x == benign_id).sum())
            )
        )
        .reset_index()
    )

    class_summary["PredictedAttackCount"] = (
        class_summary["RecordCount"] -
        class_summary["PredictedBenignCount"]
    )

    class_summary_path = (
        OUTPUT_DIR / "attack_likelihood_class_summary.csv"
    )

    class_summary.to_csv(class_summary_path, index=False)

    print("\nClass-wise summary:")
    print(class_summary.to_string(index=False))

    print("\nSaved class summary:")
    print(class_summary_path)

    print("\n" + "=" * 70)
    print("ATTACK LIKELIHOOD BASELINE COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
