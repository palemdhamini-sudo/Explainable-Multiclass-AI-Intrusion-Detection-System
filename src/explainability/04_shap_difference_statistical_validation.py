
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu, ttest_ind


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = (
    "outputs/reports/shap_xss_error_analysis/"
    "xss_pairwise_margin_shap_values.npz"
)

OUTPUT_DIR = "outputs/reports/shap_xss_error_analysis"
GRAPH_DIR = "outputs/graphs/shap_xss_error_analysis"

N_BOOTSTRAP = 5000
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


# ============================================================
# HELPER: BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)

    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]

    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)
    ranks = np.arange(1, m + 1)

    sorted_adjusted = sorted_p * m / ranks

    # Enforce monotonicity
    sorted_adjusted = np.minimum.accumulate(
        sorted_adjusted[::-1]
    )[::-1]

    sorted_adjusted = np.clip(sorted_adjusted, 0, 1)

    adjusted[valid_indices[order]] = sorted_adjusted

    return adjusted


# ============================================================
# HELPER: HEDGES' G
# ============================================================

def calculate_hedges_g(correct, errors):

    n1 = len(correct)
    n2 = len(errors)

    if n1 < 2 or n2 < 2:
        return np.nan

    var1 = np.var(correct, ddof=1)
    var2 = np.var(errors, ddof=1)

    degrees_freedom = n1 + n2 - 2

    pooled_variance = (
        ((n1 - 1) * var1 + (n2 - 1) * var2)
        / degrees_freedom
    )

    pooled_sd = np.sqrt(pooled_variance)

    if pooled_sd == 0:
        return np.nan

    cohens_d = (
        np.mean(errors) - np.mean(correct)
    ) / pooled_sd

    correction = 1 - (3 / (4 * degrees_freedom - 1))

    return correction * cohens_d


# ============================================================
# HELPER: BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_mean_difference(
    correct,
    errors,
    rng,
    n_bootstrap=5000
):

    correct = np.asarray(correct)
    errors = np.asarray(errors)

    correct_samples = rng.choice(
        correct,
        size=(n_bootstrap, len(correct)),
        replace=True
    )

    error_samples = rng.choice(
        errors,
        size=(n_bootstrap, len(errors)),
        replace=True
    )

    differences = (
        error_samples.mean(axis=1)
        - correct_samples.mean(axis=1)
    )

    lower = np.percentile(differences, 2.5)
    upper = np.percentile(differences, 97.5)

    return lower, upper


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("STATISTICAL VALIDATION OF XSS SHAP DIFFERENCES")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print("\nLoading saved pairwise SHAP values...")

    data = np.load(INPUT_PATH)

    shap_values = data["pairwise_shap"]
    feature_names = data["feature_names"]

    correct_mask = data["correct_mask"]
    error_mask = data["error_bf_mask"]

    correct_values = shap_values[correct_mask]
    error_values = shap_values[error_mask]

    print("SHAP shape:", shap_values.shape)
    print("Features:", len(feature_names))
    print("Correct XSS records:", len(correct_values))
    print("XSS predicted as Brute Force:", len(error_values))

    if len(correct_values) < 2 or len(error_values) < 2:
        raise ValueError("Insufficient records for statistical testing.")

    if not np.isfinite(shap_values).all():
        raise ValueError("SHAP array contains non-finite values.")

    rng = np.random.default_rng(RANDOM_STATE)

    # --------------------------------------------------------
    # FEATURE-WISE STATISTICAL ANALYSIS
    # --------------------------------------------------------

    results = []

    print("\nAnalyzing features...")

    for i, feature in enumerate(feature_names):

        correct = correct_values[:, i]
        errors = error_values[:, i]

        correct_mean = np.mean(correct)
        error_mean = np.mean(errors)

        correct_std = np.std(correct, ddof=1)
        error_std = np.std(errors, ddof=1)

        difference = error_mean - correct_mean

        # Welch's t-test
        welch_result = ttest_ind(
            errors,
            correct,
            equal_var=False,
            alternative="two-sided"
        )

        # Mann-Whitney U test
        mwu_result = mannwhitneyu(
            errors,
            correct,
            alternative="two-sided"
        )

        # Hedges' g
        effect_size = calculate_hedges_g(
            correct,
            errors
        )

        # Bootstrap confidence interval
        ci_lower, ci_upper = bootstrap_mean_difference(
            correct,
            errors,
            rng,
            N_BOOTSTRAP
        )

        results.append({

            "Feature": feature,

            "Correct_Mean": correct_mean,
            "Error_Mean": error_mean,

            "Correct_Std": correct_std,
            "Error_Std": error_std,

            "Mean_Difference_Error_Minus_Correct": difference,

            "Bootstrap_95CI_Lower": ci_lower,
            "Bootstrap_95CI_Upper": ci_upper,

            "Welch_P_Value": welch_result.pvalue,
            "Mann_Whitney_P_Value": mwu_result.pvalue,

            "Hedges_G": effect_size,

            "Correct_Median": np.median(correct),
            "Error_Median": np.median(errors)

        })

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # MULTIPLE TESTING CORRECTION
    # --------------------------------------------------------

    results_df["Mann_Whitney_BH_Q_Value"] = (
        benjamini_hochberg(
            results_df["Mann_Whitney_P_Value"].values
        )
    )

    results_df["Welch_BH_Q_Value"] = (
        benjamini_hochberg(
            results_df["Welch_P_Value"].values
        )
    )

    # --------------------------------------------------------
    # INTERPRETATION LABELS
    # --------------------------------------------------------

    results_df["Direction"] = np.where(
        results_df["Mean_Difference_Error_Minus_Correct"] > 0,
        "More positive in errors",
        np.where(
            results_df["Mean_Difference_Error_Minus_Correct"] < 0,
            "More negative in errors",
            "No mean difference"
        )
    )

    results_df["Bootstrap_CI_Excludes_Zero"] = (
        (results_df["Bootstrap_95CI_Lower"] > 0)
        |
        (results_df["Bootstrap_95CI_Upper"] < 0)
    )

    results_df["Significant_After_BH"] = (
        results_df["Mann_Whitney_BH_Q_Value"] < 0.05
    )

    results_df["Absolute_Hedges_G"] = (
        results_df["Hedges_G"].abs()
    )

    # Rank by adjusted statistical evidence,
    # then magnitude of the observed difference.
    results_df = results_df.sort_values(
        by=[
            "Mann_Whitney_BH_Q_Value",
            "Absolute_Hedges_G"
        ],
        ascending=[True, False]
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_csv = os.path.join(
        OUTPUT_DIR,
        "xss_shap_statistical_validation.csv"
    )

    results_df.to_csv(output_csv, index=False)

    print("\nSaved statistical report:")
    print(output_csv)

    # --------------------------------------------------------
    # PRINT TOP FEATURES
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TOP FEATURES BY ADJUSTED STATISTICAL SIGNIFICANCE")
    print("=" * 70)

    display_columns = [
        "Feature",
        "Mean_Difference_Error_Minus_Correct",
        "Bootstrap_95CI_Lower",
        "Bootstrap_95CI_Upper",
        "Mann_Whitney_BH_Q_Value",
        "Hedges_G"
    ]

    print(
        results_df[display_columns]
        .head(20)
        .to_string(index=False)
    )

    significant_count = results_df[
        "Significant_After_BH"
    ].sum()

    ci_count = results_df[
        "Bootstrap_CI_Excludes_Zero"
    ].sum()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("Total features tested:", len(results_df))

    print(
        "Features significant after BH correction:",
        significant_count
    )

    print(
        "Features with bootstrap CI excluding zero:",
        ci_count
    )

    # --------------------------------------------------------
    # PLOT TOP 15 FEATURES
    # --------------------------------------------------------

    plot_df = (
        results_df
        .assign(
            Absolute_Difference=lambda x:
            x["Mean_Difference_Error_Minus_Correct"].abs()
        )
        .sort_values(
            "Absolute_Difference",
            ascending=False
        )
        .head(15)
        .sort_values(
            "Mean_Difference_Error_Minus_Correct"
        )
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    y_positions = np.arange(len(plot_df))

    differences = plot_df[
        "Mean_Difference_Error_Minus_Correct"
    ].values

    lower_errors = (
        differences - plot_df["Bootstrap_95CI_Lower"].values
    )

    upper_errors = (
        plot_df["Bootstrap_95CI_Upper"].values - differences
    )

    ax.errorbar(
        differences,
        y_positions,
        xerr=np.vstack([lower_errors, upper_errors]),
        fmt="o",
        capsize=4
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(y_positions)

    ax.set_yticklabels(plot_df["Feature"])

    ax.set_xlabel(
        "Mean Pairwise SHAP Difference "
        "(Error Group - Correct Group)"
    )

    ax.set_ylabel("Feature")

    ax.set_title(
        "Top XSS SHAP Differences with Bootstrap 95% CI"
    )

    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()

    graph_path = os.path.join(
        GRAPH_DIR,
        "xss_shap_statistical_validation.png"
    )

    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSaved graph:")
    print(graph_path)

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    summary_path = os.path.join(
        OUTPUT_DIR,
        "xss_shap_statistical_validation_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as f:

        f.write("XSS SHAP STATISTICAL VALIDATION\n")
        f.write("=" * 60 + "\n")

        f.write(f"Correct XSS records: {len(correct_values)}\n")
        f.write(f"XSS-to-Brute-Force errors: {len(error_values)}\n")
        f.write(f"Features tested: {len(feature_names)}\n")
        f.write(f"Bootstrap repetitions: {N_BOOTSTRAP}\n")

        f.write(
            "Features significant after BH correction: "
            f"{significant_count}\n"
        )

        f.write(
            "Features with bootstrap CI excluding zero: "
            f"{ci_count}\n"
        )

        f.write(
            "\nNote: Bootstrap intervals are unadjusted "
            "95% intervals. Statistical tests compare "
            "the two observed record groups.\n"
        )

    print("\nSaved summary:")
    print(summary_path)

    print("\n" + "=" * 70)
    print("STATISTICAL VALIDATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
