
import os
import time
import joblib
import shap
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import spearmanr

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"

TRAIN_PATH = ROOT / "dataset/processed/splits/train.parquet"
TEST_PATH = ROOT / "dataset/processed/splits/test.parquet"

FEATURE_PATH = ROOT / "outputs/models/cicids2017_feature_columns.pkl"

PREVIOUS_SHAP_PATH = (
    ROOT / "outputs/reports/shap_xss_error_analysis/"
    "xss_pairwise_margin_shap_values.npz"
)

OUTPUT_DIR = ROOT / "outputs/reports/shap_xss_error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

XSS_ID = 14
BRUTE_FORCE_ID = 12

BACKGROUND_SIZE = 100

BACKGROUND_SEEDS = [42, 123, 2026]

TOP_K = 15

PREVIOUS_ROBUST_FEATURES = [
    "min_seg_size_forward",
    "Init_Win_bytes_backward",
    "Destination Port",
    "Flow IAT Min",
    "Flow IAT Mean",
    "Total Fwd Packets",
    "Init_Win_bytes_forward",
    "Max Packet Length",
    "Fwd Packet Length Std",
    "Packet Length Variance",
    "Flow IAT Max",
    "Fwd IAT Max"
]

# ============================================================
# SHAP ARRAY NORMALIZATION
# ============================================================

def normalize_shap_array(
    raw_shap,
    sample_count,
    feature_count,
    class_count
):

    if isinstance(raw_shap, list):

        shap_array = np.stack(raw_shap, axis=-1)

    else:

        shap_array = np.asarray(raw_shap)

    expected_shape = (
        sample_count,
        feature_count,
        class_count
    )

    if shap_array.shape == expected_shape:

        return shap_array

    if shap_array.shape == (
        class_count,
        sample_count,
        feature_count
    ):

        return np.transpose(
            shap_array,
            (1, 2, 0)
        )

    raise ValueError(
        f"Unexpected SHAP shape: {shap_array.shape}. "
        f"Expected {expected_shape}."
    )

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("SHAP BACKGROUND SENSITIVITY ANALYSIS")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD MODEL AND DATA
    # --------------------------------------------------------

    print("\nLoading model and datasets...")

    model = joblib.load(MODEL_PATH)

    feature_columns = joblib.load(FEATURE_PATH)

    train_df = pd.read_parquet(TRAIN_PATH)

    test_df = pd.read_parquet(TEST_PATH)

    X_train = train_df[feature_columns].astype(np.float32)

    X_test = test_df[feature_columns].astype(np.float32)

    y_test = test_df["Label_ID"].to_numpy()

    if len(feature_columns) != 78:

        raise ValueError("Expected 78 features.")

    if model.n_features_in_ != len(feature_columns):

        raise ValueError("Model and feature count mismatch.")

    # --------------------------------------------------------
    # 2. LOAD ORIGINAL SHAP GROUP INFORMATION
    # --------------------------------------------------------

    print("\nLoading previous SHAP analysis...")

    previous_data = np.load(PREVIOUS_SHAP_PATH)

    previous_predictions = previous_data["predictions"]

    previous_correct_mask = previous_data["correct_mask"]

    previous_error_mask = previous_data["error_bf_mask"]

    previous_features = previous_data["feature_names"]

    if not np.array_equal(
        previous_features,
        np.asarray(feature_columns)
    ):

        raise ValueError(
            "Feature ordering differs from previous SHAP analysis."
        )

    # --------------------------------------------------------
    # 3. SELECT THE SAME ACTUAL XSS RECORDS
    # --------------------------------------------------------

    xss_mask = y_test == XSS_ID

    X_xss = X_test.loc[xss_mask].copy()

    y_xss = y_test[xss_mask]

    print("Actual XSS records:", len(X_xss))

    if len(X_xss) != 98:

        raise ValueError(
            "Unexpected XSS record count. "
            "Check the test dataset."
        )

    # --------------------------------------------------------
    # 4. VERIFY PREDICTIONS AND GROUPS
    # --------------------------------------------------------

    print("\nVerifying original prediction groups...")

    predictions = model.predict(X_xss).astype(int)

    correct_mask = predictions == XSS_ID

    error_mask = predictions == BRUTE_FORCE_ID

    if not np.array_equal(
        predictions,
        previous_predictions
    ):

        raise ValueError(
            "Predictions differ from previous SHAP analysis."
        )

    if not np.array_equal(
        correct_mask,
        previous_correct_mask
    ):

        raise ValueError(
            "Correct prediction group mismatch."
        )

    if not np.array_equal(
        error_mask,
        previous_error_mask
    ):

        raise ValueError(
            "Brute Force error group mismatch."
        )

    print("Prediction verification passed.")

    print("Correct XSS:", int(correct_mask.sum()))

    print("XSS predicted as Brute Force:", int(error_mask.sum()))

    # --------------------------------------------------------
    # 5. CHECK DATA
    # --------------------------------------------------------

    if not np.isfinite(X_train.to_numpy()).all():

        raise ValueError("Training features contain invalid values.")

    if not np.isfinite(X_xss.to_numpy()).all():

        raise ValueError("XSS test features contain invalid values.")

    # --------------------------------------------------------
    # 6. CALCULATE SHAP FOR MULTIPLE BACKGROUNDS
    # --------------------------------------------------------

    all_pairwise_shap = []

    background_results = []

    feature_results = []

    total_start = time.time()

    print("\nStarting background sensitivity experiments...")

    for run_number, seed in enumerate(
        BACKGROUND_SEEDS,
        start=1
    ):

        print("\n" + "=" * 70)

        print(
            f"BACKGROUND EXPERIMENT {run_number}/"
            f"{len(BACKGROUND_SEEDS)}"
        )

        print("Random seed:", seed)

        # ----------------------------------------------------
        # CREATE BACKGROUND
        # ----------------------------------------------------

        background = X_train.sample(
            n=min(BACKGROUND_SIZE, len(X_train)),
            random_state=seed
        )

        print("Background shape:", background.shape)

        # ----------------------------------------------------
        # INITIALIZE EXPLAINER
        # ----------------------------------------------------

        print("Initializing TreeExplainer...")

        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation="interventional",
            model_output="raw"
        )

        # ----------------------------------------------------
        # CALCULATE SHAP
        # ----------------------------------------------------

        print("Calculating SHAP values...")

        start_time = time.time()

        raw_shap = explainer.shap_values(
            X_xss,
            check_additivity=False
        )

        elapsed = time.time() - start_time

        print(
            f"SHAP calculation time: {elapsed:.2f} seconds"
        )

        shap_array = normalize_shap_array(
            raw_shap,
            len(X_xss),
            len(feature_columns),
            15
        )

        # ----------------------------------------------------
        # PAIRWISE SHAP MARGIN
        # ----------------------------------------------------

        pairwise_shap = (
            shap_array[:, :, XSS_ID]
            - shap_array[:, :, BRUTE_FORCE_ID]
        )

        if not np.isfinite(pairwise_shap).all():

            raise ValueError(
                f"Non-finite SHAP values for seed {seed}."
            )

        all_pairwise_shap.append(pairwise_shap)

        # ----------------------------------------------------
        # GROUP-WISE CONTRIBUTIONS
        # ----------------------------------------------------

        correct_values = pairwise_shap[correct_mask]

        error_values = pairwise_shap[error_mask]

        correct_mean = correct_values.mean(axis=0)

        error_mean = error_values.mean(axis=0)

        signed_difference = error_mean - correct_mean

        absolute_difference = np.abs(signed_difference)

        # Rank features by absolute signed difference.
        ranking = np.argsort(
            absolute_difference
        )[::-1]

        ranks = np.empty(len(feature_columns), dtype=int)

        ranks[ranking] = np.arange(
            1,
            len(feature_columns) + 1
        )

        top_features = [
            feature_columns[index]
            for index in ranking[:TOP_K]
        ]

        # ----------------------------------------------------
        # SAVE FEATURE RESULTS
        # ----------------------------------------------------

        for i, feature in enumerate(feature_columns):

            feature_results.append({

                "Seed": seed,

                "Feature": feature,

                "Correct_Mean_SHAP":
                    correct_mean[i],

                "Error_Mean_SHAP":
                    error_mean[i],

                "Signed_Difference_Error_Minus_Correct":
                    signed_difference[i],

                "Absolute_Signed_Difference":
                    absolute_difference[i],

                "Feature_Rank":
                    ranks[i],

                "In_Top_15":
                    feature in top_features

            })

        background_results.append({

            "Seed": seed,

            "Background_Size": len(background),

            "SHAP_Time_Seconds": elapsed,

            "Top_15_Features": ", ".join(top_features)

        })

        print("\nTop 10 features for this background:")

        for index in ranking[:10]:

            print(
                f"{feature_columns[index]}: "
                f"{signed_difference[index]:.6f}"
            )

        # ----------------------------------------------------
        # RELEASE LARGE TEMPORARY OBJECTS
        # ----------------------------------------------------

        del explainer
        del shap_array
        del raw_shap

    # --------------------------------------------------------
    # 7. COMBINE RESULTS
    # --------------------------------------------------------

    print("\nCombining background results...")

    feature_df = pd.DataFrame(feature_results)

    background_df = pd.DataFrame(background_results)

    shap_stack = np.stack(
        all_pairwise_shap,
        axis=0
    )

    # --------------------------------------------------------
    # 8. CALCULATE FEATURE STABILITY
    # --------------------------------------------------------

    stability_rows = []

    for feature in feature_columns:

        subset = feature_df[
            feature_df["Feature"] == feature
        ]

        differences = subset[
            "Signed_Difference_Error_Minus_Correct"
        ].to_numpy()

        ranks = subset[
            "Feature_Rank"
        ].to_numpy()

        signs = np.sign(differences)

        nonzero_signs = signs[signs != 0]

        if len(nonzero_signs) == 0:

            sign_consistency = 0.0

        else:

            sign_consistency = max(
                np.mean(nonzero_signs > 0),
                np.mean(nonzero_signs < 0)
            )

        stability_rows.append({

            "Feature": feature,

            "Mean_Signed_Difference":
                differences.mean(),

            "Std_Signed_Difference":
                differences.std(ddof=1),

            "Minimum_Signed_Difference":
                differences.min(),

            "Maximum_Signed_Difference":
                differences.max(),

            "Mean_Absolute_Signed_Difference":
                np.abs(differences).mean(),

            "Mean_Feature_Rank":
                ranks.mean(),

            "Best_Feature_Rank":
                ranks.min(),

            "Top_15_Background_Count":
                int(subset["In_Top_15"].sum()),

            "Sign_Consistency":
                sign_consistency

        })

    stability_df = pd.DataFrame(stability_rows)

    # --------------------------------------------------------
    # 9. CHECK THE PREVIOUS 12 FEATURES
    # --------------------------------------------------------

    stability_df["Previously_Robust_Feature"] = (
        stability_df["Feature"].isin(
            PREVIOUS_ROBUST_FEATURES
        )
    )

    # --------------------------------------------------------
    # 10. BACKGROUND RANK CORRELATION
    # --------------------------------------------------------

    rank_matrix = feature_df.pivot(
        index="Feature",
        columns="Seed",
        values="Feature_Rank"
    )

    correlation_rows = []

    for i, seed_a in enumerate(BACKGROUND_SEEDS):

        for seed_b in BACKGROUND_SEEDS[i + 1:]:

            correlation = spearmanr(
                rank_matrix[seed_a],
                rank_matrix[seed_b]
            ).statistic

            correlation_rows.append({

                "Seed_A": seed_a,

                "Seed_B": seed_b,

                "Spearman_Rank_Correlation": correlation

            })

    correlation_df = pd.DataFrame(correlation_rows)

    # --------------------------------------------------------
    # 11. FINAL FEATURE RANKING
    # --------------------------------------------------------

    stability_df = stability_df.sort_values(
        by=[
            "Top_15_Background_Count",
            "Mean_Feature_Rank"
        ],
        ascending=[False, True]
    )

    # --------------------------------------------------------
    # 12. SAVE OUTPUTS
    # --------------------------------------------------------

    feature_path = (
        OUTPUT_DIR /
        "xss_background_feature_results.csv"
    )

    stability_path = (
        OUTPUT_DIR /
        "xss_background_feature_stability.csv"
    )

    background_path = (
        OUTPUT_DIR /
        "xss_background_experiment_summary.csv"
    )

    correlation_path = (
        OUTPUT_DIR /
        "xss_background_rank_correlations.csv"
    )

    values_path = (
        OUTPUT_DIR /
        "xss_background_pairwise_shap_values.npz"
    )

    feature_df.to_csv(
        feature_path,
        index=False
    )

    stability_df.to_csv(
        stability_path,
        index=False
    )

    background_df.to_csv(
        background_path,
        index=False
    )

    correlation_df.to_csv(
        correlation_path,
        index=False
    )

    np.savez_compressed(
        values_path,

        pairwise_shap=shap_stack,

        seeds=np.array(BACKGROUND_SEEDS),

        feature_names=np.array(feature_columns),

        predictions=predictions,

        correct_mask=correct_mask,

        error_bf_mask=error_mask
    )

    # --------------------------------------------------------
    # 13. PRINT RESULTS
    # --------------------------------------------------------

    total_elapsed = time.time() - total_start

    print("\n" + "=" * 75)

    print("BACKGROUND SENSITIVITY RESULTS")

    print("=" * 75)

    print("\nBackground rank correlations:")

    print(
        correlation_df.to_string(index=False)
    )

    print("\nPrevious 12 features:")

    previous_df = stability_df[
        stability_df["Previously_Robust_Feature"]
    ]

    print(
        previous_df[
            [
                "Feature",
                "Mean_Signed_Difference",
                "Mean_Feature_Rank",
                "Top_15_Background_Count",
                "Sign_Consistency"
            ]
        ].to_string(index=False)
    )

    print("\nTop 20 features across backgrounds:")

    print(
        stability_df[
            [
                "Feature",
                "Mean_Feature_Rank",
                "Top_15_Background_Count",
                "Sign_Consistency"
            ]
        ].head(20).to_string(index=False)
    )

    # --------------------------------------------------------
    # 14. SAVE TEXT SUMMARY
    # --------------------------------------------------------

    summary_path = (
        OUTPUT_DIR /
        "xss_background_sensitivity_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "XSS SHAP BACKGROUND SENSITIVITY ANALYSIS\n"
        )

        file.write("=" * 65 + "\n")

        file.write(
            f"Actual XSS records: {len(X_xss)}\n"
        )

        file.write(
            f"Correct XSS: {int(correct_mask.sum())}\n"
        )

        file.write(
            f"XSS predicted as Brute Force: {int(error_mask.sum())}\n"
        )

        file.write(
            f"Features: {len(feature_columns)}\n"
        )

        file.write(
            f"Background size: {BACKGROUND_SIZE}\n"
        )

        file.write(
            f"Background seeds: {BACKGROUND_SEEDS}\n"
        )

        file.write(
            f"Total runtime seconds: {total_elapsed:.2f}\n\n"
        )

        file.write(
            "Previous 12 features:\n"
        )

        file.write(
            previous_df[
                [
                    "Feature",
                    "Mean_Feature_Rank",
                    "Top_15_Background_Count",
                    "Sign_Consistency"
                ]
            ].to_string(index=False)
        )

        file.write("\n\nRank correlations:\n")

        file.write(
            correlation_df.to_string(index=False)
        )

        file.write(
            "\n\nNote: Background sensitivity measures how "
            "SHAP contributions and feature rankings change "
            "under alternative reference samples. It does not "
            "establish causal validity or independent-dataset "
            "generalization.\n"
        )

    print("\nSaved output files:")

    print(feature_path)

    print(stability_path)

    print(background_path)

    print(correlation_path)

    print(values_path)

    print(summary_path)

    print("\nTotal runtime:", round(total_elapsed, 2), "seconds")

    print("\nBACKGROUND SENSITIVITY ANALYSIS COMPLETED")

if __name__ == "__main__":
    main()