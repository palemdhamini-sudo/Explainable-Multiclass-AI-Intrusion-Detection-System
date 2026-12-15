
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.calibration import calibration_curve


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "outputs/reports/atrs_multiclass/"
    "multiclass_attack_likelihood_test.csv"
)

OUTPUT_DIR = ROOT / "outputs/reports/atrs_multiclass/calibration"
GRAPH_DIR = ROOT / "outputs/graphs/atrs_multiclass"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def calculate_ece(y_true, probabilities, n_bins=10):

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    rows = []

    for i in range(n_bins):

        if i == n_bins - 1:
            mask = (
                (probabilities >= bin_edges[i]) &
                (probabilities <= bin_edges[i + 1])
            )
        else:
            mask = (
                (probabilities >= bin_edges[i]) &
                (probabilities < bin_edges[i + 1])
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_probability = float(probabilities[mask].mean())
        observed_frequency = float(y_true[mask].mean())

        ece += (
            count / len(y_true)
        ) * abs(mean_probability - observed_frequency)

        rows.append({
            "Bin": i + 1,
            "LowerBound": bin_edges[i],
            "UpperBound": bin_edges[i + 1],
            "RecordCount": count,
            "MeanPredictedProbability": mean_probability,
            "ObservedAttackFrequency": observed_frequency,
            "AbsoluteCalibrationError": abs(
                mean_probability - observed_frequency
            )
        })

    return ece, pd.DataFrame(rows)


def main():

    print("=" * 70)
    print("ATRS PROBABILITY CALIBRATION ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    y_true = (df["ActualClass"] != "BENIGN").astype(int).to_numpy()

    probabilities = df["AttackProbability"].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities found.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    # ----------------------------------------------------
    # 1. Correct threshold-based evaluation
    # ----------------------------------------------------

    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    threshold_metrics = {
        "threshold": 0.5,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        )
    }

    print("\nTHRESHOLD-BASED METRICS")
    print(json.dumps(threshold_metrics, indent=4))

    # ----------------------------------------------------
    # 2. Calibration and ECE
    # ----------------------------------------------------

    ece, calibration_df = calculate_ece(
        y_true, probabilities, n_bins=10
    )

    calibration_df.to_csv(
        OUTPUT_DIR / "calibration_bins.csv",
        index=False
    )

    threshold_metrics["expected_calibration_error_10_bins"] = float(ece)

    print("\nEXPECTED CALIBRATION ERROR:", ece)

    # ----------------------------------------------------
    # 3. Reliability diagram
    # ----------------------------------------------------

    observed, predicted = calibration_curve(
        y_true,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        predicted,
        observed,
        marker="o",
        label="Model calibration"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean predicted attack probability")
    plt.ylabel("Observed attack frequency")
    plt.title("Attack Probability Reliability Diagram")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "atrs_reliability_diagram.png",
        dpi=300
    )
    plt.close()

    # ----------------------------------------------------
    # 4. Find false positives and false negatives
    # ----------------------------------------------------

    df["ActualTrafficType"] = np.where(
        y_true == 1, "ATTACK", "BENIGN"
    )

    df["ThresholdPrediction"] = np.where(
        predictions == 1, "ATTACK", "BENIGN"
    )

    false_positives = df[
        (y_true == 0) & (predictions == 1)
    ].copy()

    false_negatives = df[
        (y_true == 1) & (predictions == 0)
    ].copy()

    false_positives.sort_values(
        "AttackProbability",
        ascending=False
    ).to_csv(
        OUTPUT_DIR / "high_risk_false_positives.csv",
        index=False
    )

    false_negatives.sort_values(
        "AttackProbability",
        ascending=True
    ).to_csv(
        OUTPUT_DIR / "low_score_false_negatives.csv",
        index=False
    )

    print("\nFALSE POSITIVES:", len(false_positives))
    print("FALSE NEGATIVES:", len(false_negatives))

    # ----------------------------------------------------
    # 5. Score distributions by actual traffic type
    # ----------------------------------------------------

    plt.figure(figsize=(9, 6))

    plt.hist(
        df.loc[y_true == 0, "AttackLikelihoodScore"],
        bins=50,
        alpha=0.6,
        label="BENIGN"
    )

    plt.hist(
        df.loc[y_true == 1, "AttackLikelihoodScore"],
        bins=50,
        alpha=0.6,
        label="ATTACK"
    )

    plt.xlabel("Attack Likelihood Score")
    plt.ylabel("Number of records")
    plt.title("Attack Likelihood Score Distribution")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "atrs_score_distribution.png",
        dpi=300
    )
    plt.close()

    # ----------------------------------------------------
    # 6. Save evaluation summary
    # ----------------------------------------------------

    with open(
        OUTPUT_DIR / "calibration_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(threshold_metrics, f, indent=4)

    print("\nSaved files:")
    print(OUTPUT_DIR)
    print(GRAPH_DIR)

    print("\n" + "=" * 70)
    print("CALIBRATION ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
