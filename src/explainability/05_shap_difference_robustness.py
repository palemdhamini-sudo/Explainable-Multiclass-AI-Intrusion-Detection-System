
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = (
    "outputs/reports/shap_xss_error_analysis/"
    "xss_pairwise_margin_shap_values.npz"
)

OUTPUT_DIR = "outputs/reports/shap_xss_error_analysis"

N_PERMUTATIONS = 10000
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# MULTIPLE TESTING CORRECTIONS
# ============================================================

def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=float)
    result = np.full(len(p_values), np.nan)

    valid = np.isfinite(p_values)
    indices = np.where(valid)[0]

    if len(indices) == 0:
        return result

    p = p_values[indices]
    order = np.argsort(p)
    sorted_p = p[order]

    m = len(sorted_p)
    ranks = np.arange(1, m + 1)

    adjusted = sorted_p * m / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result[indices[order]] = adjusted
    return result


def benjamini_yekutieli(p_values):
    p_values = np.asarray(p_values, dtype=float)
    result = np.full(len(p_values), np.nan)

    valid = np.isfinite(p_values)
    indices = np.where(valid)[0]

    if len(indices) == 0:
        return result

    p = p_values[indices]
    order = np.argsort(p)
    sorted_p = p[order]

    m = len(sorted_p)
    harmonic_sum = np.sum(1 / np.arange(1, m + 1))
    ranks = np.arange(1, m + 1)

    adjusted = sorted_p * m * harmonic_sum / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result[indices[order]] = adjusted
    return result


# ============================================================
# PERMUTATION TEST
# ============================================================

def permutation_test(
    correct,
    errors,
    rng,
    n_permutations
):
    correct = np.asarray(correct, dtype=float)
    errors = np.asarray(errors, dtype=float)

    observed = errors.mean() - correct.mean()

    combined = np.concatenate([correct, errors])
    n_correct = len(correct)

    count = 0

    for _ in range(n_permutations):
        shuffled = rng.permutation(combined)

        perm_correct = shuffled[:n_correct]
        perm_errors = shuffled[n_correct:]

        perm_difference = (
            perm_errors.mean() - perm_correct.mean()
        )

        if abs(perm_difference) >= abs(observed):
            count += 1

    # Plus-one correction prevents zero p-values.
    p_value = (count + 1) / (n_permutations + 1)

    return observed, p_value


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SHAP DIFFERENCE ROBUSTNESS ANALYSIS")
    print("=" * 70)

    data = np.load(INPUT_PATH)

    shap_values = data["pairwise_shap"]
    feature_names = data["feature_names"]

    correct_mask = data["correct_mask"]
    error_mask = data["error_bf_mask"]

    correct_values = shap_values[correct_mask]
    error_values = shap_values[error_mask]

    print("\nLoaded SHAP values:", shap_values.shape)
    print("Correct XSS records:", len(correct_values))
    print("XSS predicted as Brute Force:", len(error_values))
    print("Features:", len(feature_names))

    if len(correct_values) < 2 or len(error_values) < 2:
        raise ValueError("Insufficient group sizes.")

    if not np.isfinite(shap_values).all():
        raise ValueError("Non-finite SHAP values detected.")

    rng = np.random.default_rng(RANDOM_STATE)

    results = []

    print("\nRunning feature-wise robustness tests...")

    for i, feature in enumerate(feature_names):

        correct = correct_values[:, i]
        errors = error_values[:, i]

        difference = errors.mean() - correct.mean()

        mwu = mannwhitneyu(
            errors,
            correct,
            alternative="two-sided",
            method="auto"
        )

        observed, permutation_p = permutation_test(
            correct,
            errors,
            rng,
            N_PERMUTATIONS
        )

        pooled = np.concatenate([correct, errors])

        results.append({
            "Feature": feature,
            "Correct_Mean": correct.mean(),
            "Error_Mean": errors.mean(),
            "Mean_Difference_Error_Minus_Correct": difference,
            "Correct_Std": correct.std(ddof=1),
            "Error_Std": errors.std(ddof=1),
            "Correct_Unique_Values": len(np.unique(correct)),
            "Error_Unique_Values": len(np.unique(errors)),
            "Pooled_Std": pooled.std(ddof=1),
            "Mann_Whitney_P_Value": mwu.pvalue,
            "Permutation_P_Value": permutation_p
        })

    df = pd.DataFrame(results)

    # Correct both sets of p-values across the 78 features.
    df["Mann_Whitney_BH_Q"] = benjamini_hochberg(
        df["Mann_Whitney_P_Value"].values
    )

    df["Mann_Whitney_BY_Q"] = benjamini_yekutieli(
        df["Mann_Whitney_P_Value"].values
    )

    df["Permutation_BH_Q"] = benjamini_hochberg(
        df["Permutation_P_Value"].values
    )

    df["Permutation_BY_Q"] = benjamini_yekutieli(
        df["Permutation_P_Value"].values
    )

    df["Near_Constant"] = (
        (df["Pooled_Std"] < 1e-12)
        |
        (
            (df["Correct_Unique_Values"] <= 1)
            |
            (df["Error_Unique_Values"] <= 1)
        )
    )

    df["Significant_MWU_BY"] = df["Mann_Whitney_BY_Q"] < 0.05
    df["Significant_Permutation_BY"] = (
        df["Permutation_BY_Q"] < 0.05
    )

    df["Robust_Agreement"] = (
        df["Significant_MWU_BY"]
        & df["Significant_Permutation_BY"]
        & (~df["Near_Constant"])
    )

    df = df.sort_values(
        by=[
            "Robust_Agreement",
            "Permutation_BY_Q",
            "Mann_Whitney_BY_Q"
        ],
        ascending=[False, True, True]
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "xss_shap_robustness_analysis.csv"
    )

    df.to_csv(output_path, index=False)

    # ========================================================
    # SUMMARY
    # ========================================================

    summary_path = os.path.join(
        OUTPUT_DIR,
        "xss_shap_robustness_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as f:

        f.write("SHAP DIFFERENCE ROBUSTNESS ANALYSIS\n")
        f.write("=" * 60 + "\n")

        f.write(f"Correct records: {len(correct_values)}\n")
        f.write(f"Error records: {len(error_values)}\n")
        f.write(f"Features tested: {len(feature_names)}\n")
        f.write(f"Permutations per feature: {N_PERMUTATIONS}\n\n")

        f.write(
            "Mann-Whitney significant after BY: "
            f"{df['Significant_MWU_BY'].sum()}\n"
        )

        f.write(
            "Permutation significant after BY: "
            f"{df['Significant_Permutation_BY'].sum()}\n"
        )

        f.write(
            "Near-constant features flagged: "
            f"{df['Near_Constant'].sum()}\n"
        )

        f.write(
            "Features with agreement across both BY-adjusted tests: "
            f"{df['Robust_Agreement'].sum()}\n"
        )

        f.write(
            "\nImportant: The permutation test assumes exchangeability "
            "of records between the two groups under the null. "
            "It does not account for capture/session clustering. "
            "These results are exploratory, not causal evidence.\n"
        )

    print("\n" + "=" * 70)
    print("ROBUSTNESS RESULTS")
    print("=" * 70)

    print(
        "Mann-Whitney significant after BY:",
        df["Significant_MWU_BY"].sum()
    )

    print(
        "Permutation significant after BY:",
        df["Significant_Permutation_BY"].sum()
    )

    print(
        "Near-constant features:",
        df["Near_Constant"].sum()
    )

    print(
        "Robust agreement features:",
        df["Robust_Agreement"].sum()
    )

    print("\nTop 15 features:")

    print(
        df[
            [
                "Feature",
                "Mean_Difference_Error_Minus_Correct",
                "Mann_Whitney_BY_Q",
                "Permutation_BY_Q",
                "Near_Constant",
                "Robust_Agreement"
            ]
        ].head(15).to_string(index=False)
    )

    print("\nSaved:")
    print(output_path)
    print(summary_path)

    print("\nROBUSTNESS ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
