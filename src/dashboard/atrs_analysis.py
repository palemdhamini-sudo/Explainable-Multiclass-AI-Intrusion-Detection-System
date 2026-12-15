
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
ATRS_DIR = ROOT / "outputs" / "reports" / "atrs_multiclass"

FINAL_DIR = ATRS_DIR / "final_risk_report"
TEST_DIR = ATRS_DIR / "test_threshold_evaluation"
VALIDATION_DIR = ATRS_DIR / "validation_threshold_analysis"
CALIBRATION_DIR = ATRS_DIR / "calibration"


@st.cache_data
def load_atrs_reports():
    required_files = [
        FINAL_DIR / "atrs_category_summary.csv",
        FINAL_DIR / "atrs_class_wise_summary.csv",
        FINAL_DIR / "atrs_category_by_actual_class.csv",
        FINAL_DIR / "atrs_alert_summary.csv",
        FINAL_DIR / "atrs_final_metrics.json",
        TEST_DIR / "test_threshold_comparison.csv",
        VALIDATION_DIR / "validation_threshold_comparison.csv",
        CALIBRATION_DIR / "calibration_bins.csv",
        CALIBRATION_DIR / "calibration_metrics.json",
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required ATRS report not found: {path}")

    category = pd.read_csv(FINAL_DIR / "atrs_category_summary.csv")
    class_summary = pd.read_csv(FINAL_DIR / "atrs_class_wise_summary.csv")
    category_by_class = pd.read_csv(
        FINAL_DIR / "atrs_category_by_actual_class.csv"
    )
    alert_summary = pd.read_csv(FINAL_DIR / "atrs_alert_summary.csv")

    with open(FINAL_DIR / "atrs_final_metrics.json", encoding="utf-8") as f:
        final_metrics = json.load(f)

    test_thresholds = pd.read_csv(
        TEST_DIR / "test_threshold_comparison.csv"
    )
    validation_thresholds = pd.read_csv(
        VALIDATION_DIR / "validation_threshold_comparison.csv"
    )
    calibration_bins = pd.read_csv(
        CALIBRATION_DIR / "calibration_bins.csv"
    )

    with open(CALIBRATION_DIR / "calibration_metrics.json", encoding="utf-8") as f:
        calibration_metrics = json.load(f)

    return (
        category,
        class_summary,
        category_by_class,
        alert_summary,
        final_metrics,
        test_thresholds,
        validation_thresholds,
        calibration_bins,
        calibration_metrics,
    )


def render_atrs_analysis_page():
    st.title("Adaptive Threat Risk Scoring (ATRS)")

    st.write(
        "Analysis of model-estimated attack likelihood, risk categories, "
        "alert decisions, threshold behaviour and probability calibration."
    )

    try:
        (
            category,
            class_summary,
            category_by_class,
            alert_summary,
            metrics,
            test_thresholds,
            validation_thresholds,
            calibration_bins,
            calibration_metrics,
        ) = load_atrs_reports()

        # --------------------------------------------------
        # 1. Overview
        # --------------------------------------------------
        st.subheader("ATRS Test-Set Overview")

        total = int(metrics["total_records"])
        attacks = int(metrics["actual_attack_records"])
        benign = int(metrics["actual_benign_records"])
        alerts = int(metrics["true_positive"] + metrics["false_positive"])

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Records", f"{total:,}")
        c2.metric("Actual Attacks", f"{attacks:,}")
        c3.metric("Actual Benign", f"{benign:,}")
        c4.metric("Attack Alerts", f"{alerts:,}")

        st.caption(
            f'Alert threshold: {metrics["attack_alert_threshold"]:.2f} '
            "| Evaluation: untouched CICIDS2017 test set"
        )

        st.divider()

        # --------------------------------------------------
        # 2. Alert performance
        # --------------------------------------------------
        st.subheader("Alert Detection Performance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Attack Precision",
            f'{metrics["attack_precision"] * 100:.4f}%'
        )
        c2.metric(
            "Attack Recall",
            f'{metrics["attack_recall"] * 100:.4f}%'
        )
        c3.metric(
            "Attack F1-score",
            f'{metrics["attack_f1"] * 100:.4f}%'
        )
        c4.metric(
            "Benign False-positive Rate",
            f'{metrics["benign_false_positive_rate"] * 100:.4f}%'
        )

        alert_confusion = pd.DataFrame(
            {
                "Predicted No Alert": [
                    metrics["true_negative"],
                    metrics["false_negative"],
                ],
                "Predicted Alert": [
                    metrics["false_positive"],
                    metrics["true_positive"],
                ],
            },
            index=["Actual Benign", "Actual Attack"],
        )

        st.write("Binary alert confusion matrix")

        st.dataframe(
            alert_confusion,
            width="stretch"
        )

        st.caption(
            "This matrix evaluates attack-versus-benign alerting. "
            "It is different from the 15-class traffic classification matrix."
        )

        st.divider()

        # --------------------------------------------------
        # 3. Risk category distribution
        # --------------------------------------------------
        st.subheader("Attack-Likelihood Risk Categories")

        category_order = ["Low", "Moderate", "High", "Critical"]
        category = category.set_index("AttackLikelihoodLevel").reindex(
            category_order
        ).reset_index()

        category_display = category[
            [
                "AttackLikelihoodLevel",
                "RecordCount",
                "RecordPercentage",
                "MeanAttackLikelihoodScore",
                "ActualAttackRecords",
                "ActualBenignRecords",
            ]
        ].copy()

        st.dataframe(
            category_display.style.format({
                "RecordCount": "{:,.0f}",
                "RecordPercentage": "{:.4f}%",
                "MeanAttackLikelihoodScore": "{:.4f}",
                "ActualAttackRecords": "{:,.0f}",
                "ActualBenignRecords": "{:,.0f}",
            }),
            width="stretch",
            hide_index=True
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            category["AttackLikelihoodLevel"],
            category["RecordCount"]
        )

        ax.set_title("Distribution of ATRS Risk Categories")
        ax.set_xlabel("Attack-likelihood category")
        ax.set_ylabel("Number of records")

        for index, row in category.iterrows():
            ax.text(
                index,
                row["RecordCount"],
                f'{row["RecordPercentage"]:.2f}%',
                ha="center",
                va="bottom"
            )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "Risk category definitions: Low = 0–25, Moderate = above 25–50, "
            "High = above 50–75, Critical = above 75–100. "
            "These categories represent model-estimated attack likelihood, "
            "not real-world attack severity."
        )

        st.divider()

        # --------------------------------------------------
        # 4. Class-wise risk scores
        # --------------------------------------------------
        st.subheader("Class-wise Attack-Likelihood Analysis")

        class_sorted = class_summary.sort_values(
            "MeanAttackLikelihoodScore",
            ascending=True
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            class_sorted["ActualClass"],
            class_sorted["MeanAttackLikelihoodScore"]
        )

        ax.set_xlabel("Mean attack-likelihood score")
        ax.set_ylabel("Actual traffic class")
        ax.set_title("Mean ATRS Score by Actual Traffic Class")
        ax.set_xlim(0, 105)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            class_summary[
                [
                    "ActualClass",
                    "RecordCount",
                    "MeanAttackLikelihoodScore",
                    "Alerts",
                    "AlertRecall",
                    "PredictionAccuracy",
                ]
            ].style.format({
                "RecordCount": "{:,.0f}",
                "MeanAttackLikelihoodScore": "{:.4f}",
                "Alerts": "{:,.0f}",
                "AlertRecall": "{:.4f}",
                "PredictionAccuracy": "{:.4f}",
            }),
            width="stretch",
            hide_index=True
        )

        st.warning(
            "A high attack-likelihood score does not mean that the model "
            "correctly identified the exact attack subtype. For example, "
            "Web Attack - XSS has a high mean attack-likelihood score, "
            "but its multiclass prediction accuracy is much lower."
        )

        with st.expander("View risk categories by actual traffic class"):
            st.dataframe(
                category_by_class,
                width="stretch",
                hide_index=True
            )

        st.divider()

        # --------------------------------------------------
        # 5. Threshold comparison
        # --------------------------------------------------
        st.subheader("Alert Threshold Analysis")

        st.write(
            "The validation results show how candidate thresholds behaved "
            "during threshold analysis. The test results show their "
            "performance on the untouched test set."
        )

        threshold_view = st.radio(
            "Select threshold evaluation split",
            ["Validation", "Test"],
            horizontal=True
        )

        if threshold_view == "Validation":
            threshold_df = validation_thresholds.copy()

            threshold_columns = {
                "Threshold": "Threshold",
                "AttackPrecision": "Attack Precision",
                "AttackRecall": "Attack Recall",
                "AttackF1": "Attack F1",
                "BenignFalsePositiveRate": "Benign FPR",
                "TotalAlerts": "Total Alerts",
                "BotAttackDetectionRecall": "Bot Alert Recall",
                "BotMulticlassRecall": "Bot Multiclass Recall",
            }

        else:
            threshold_df = test_thresholds.copy()

            threshold_columns = {
                "Threshold": "Threshold",
                "AttackPrecision": "Attack Precision",
                "AttackRecall": "Attack Recall",
                "AttackF1": "Attack F1",
                "BenignFPR": "Benign FPR",
                "TotalAlerts": "Total Alerts",
                "BotAttackDetectionRecall": "Bot Alert Recall",
                "BotMulticlassRecall": "Bot Multiclass Recall",
            }

        available_columns = [
            column for column in threshold_columns
            if column in threshold_df.columns
        ]

        threshold_display = threshold_df[available_columns].rename(
            columns=threshold_columns
        )

        st.dataframe(
            threshold_display.style.format({
                "Threshold": "{:.2f}",
                "Attack Precision": "{:.4%}",
                "Attack Recall": "{:.4%}",
                "Attack F1": "{:.4%}",
                "Benign FPR": "{:.4%}",
                "Total Alerts": "{:,.0f}",
                "Bot Alert Recall": "{:.4%}",
                "Bot Multiclass Recall": "{:.4%}",
            }),
            width="stretch",
            hide_index=True
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(
            threshold_df["Threshold"],
            threshold_df["AttackPrecision"] * 100,
            marker="o",
            label="Attack Precision"
        )

        ax.plot(
            threshold_df["Threshold"],
            threshold_df["AttackRecall"] * 100,
            marker="o",
            label="Attack Recall"
        )

        ax.plot(
            threshold_df["Threshold"],
            threshold_df["AttackF1"] * 100,
            marker="o",
            label="Attack F1"
        )

        ax.axvline(
            0.35,
            linestyle="--",
            label="Selected threshold: 0.35"
        )

        ax.set_xlabel("Alert threshold")
        ax.set_ylabel("Metric (%)")
        ax.set_title(f"{threshold_view} Threshold Performance")
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "The 0.35 threshold was selected from validation analysis. "
            "The test-set comparison is reported as an evaluation, "
            "not as a basis for further threshold tuning."
        )

        st.divider()

        # --------------------------------------------------
        # 6. Probability calibration
        # --------------------------------------------------
        st.subheader("Attack Probability Calibration")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "ROC-AUC",
            f'{calibration_metrics["roc_auc"]:.6f}'
        )

        c2.metric(
            "Average Precision",
            f'{calibration_metrics["average_precision"]:.6f}'
        )

        c3.metric(
            "Brier Score",
            f'{calibration_metrics["brier_score"]:.6f}'
        )

        st.caption(
            f'Expected Calibration Error (10 bins): '
            f'{calibration_metrics["expected_calibration_error_10_bins"]:.6f}'
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        ax.plot(
            calibration_bins["MeanPredictedProbability"],
            calibration_bins["ObservedAttackFrequency"],
            marker="o",
            label="Observed calibration"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect calibration"
        )

        ax.set_xlabel("Mean predicted attack probability")
        ax.set_ylabel("Observed attack frequency")
        ax.set_title("ATRS Probability Calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            calibration_bins,
            width="stretch",
            hide_index=True
        )

        st.warning(
            "The overall calibration error is small, but most records fall "
            "in the lowest or highest probability bins. Several intermediate "
            "bins contain relatively few records and show larger calibration "
            "errors. Therefore, the low overall ECE should not be interpreted "
            "as uniformly strong calibration across all probability ranges."
        )

        st.divider()

        # --------------------------------------------------
        # 7. Download summary reports
        # --------------------------------------------------
        st.subheader("Download ATRS Reports")

        download_files = [
            (
                "Category Summary",
                category,
                "atrs_category_summary.csv",
            ),
            (
                "Class-wise Summary",
                class_summary,
                "atrs_class_wise_summary.csv",
            ),
            (
                "Test Threshold Results",
                test_thresholds,
                "atrs_test_threshold_comparison.csv",
            ),
            (
                "Validation Threshold Results",
                validation_thresholds,
                "atrs_validation_threshold_comparison.csv",
            ),
            (
                "Calibration Bins",
                calibration_bins,
                "atrs_calibration_bins.csv",
            ),
        ]

        columns = st.columns(3)

        for index, (label, dataframe, filename) in enumerate(download_files):
            columns[index % 3].download_button(
                label=f"Download {label}",
                data=dataframe.to_csv(index=False).encode("utf-8"),
                file_name=filename,
                mime="text/csv",
                key=f"download_atrs_{index}",
            )

    except Exception as error:
        st.error(f"Unable to load ATRS analysis reports: {error}")
        st.exception(error)
