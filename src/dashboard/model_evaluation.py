
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "outputs" / "reports" / "multiclass_test"


@st.cache_data
def load_evaluation_reports():
    comparison_path = REPORT_DIR / "multiclass_test_model_comparison.csv"
    report_path = REPORT_DIR / "xgboost_weighted_test_report.csv"
    matrix_path = REPORT_DIR / "xgboost_weighted_test_confusion_matrix.csv"

    for path in [comparison_path, report_path, matrix_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required report not found: {path}")

    comparison = pd.read_csv(comparison_path)

    class_report = pd.read_csv(report_path)
    class_report = class_report.rename(
        columns={"Unnamed: 0": "Class"}
    )

    confusion = pd.read_csv(matrix_path)
    confusion = confusion.rename(
        columns={"Unnamed: 0": "Actual Class"}
    )

    # Remove aggregate rows from the per-class report.
    class_report["Class"] = class_report["Class"].astype(str)
    class_report = class_report[
        ~class_report["Class"].isin(
            ["accuracy", "macro avg", "weighted avg"]
        )
    ].copy()

    # Use the same class order for both axes of the confusion matrix.
    confusion = confusion.set_index("Actual Class")
    confusion = confusion.apply(pd.to_numeric, errors="coerce")

    return comparison, class_report, confusion


def render_model_evaluation_page():
    st.title("Model Evaluation")

    st.write(
        "Evaluation of the four trained models using the saved "
        "CICIDS2017 multiclass test-set results."
    )

    try:
        comparison, class_report, confusion = load_evaluation_reports()

        # --------------------------------------------------
        # 1. Selected model summary
        # --------------------------------------------------
        weighted = comparison[
            comparison["Model"] == "XGBoost_Weighted"
        ]

        if weighted.empty:
            raise ValueError(
                "XGBoost_Weighted was not found in the comparison report."
            )

        weighted = weighted.iloc[0]

        st.subheader("Weighted XGBoost — Test Performance")

        metric_columns = st.columns(4)

        metric_columns[0].metric(
            "Accuracy",
            f'{weighted["Accuracy"] * 100:.4f}%'
        )

        metric_columns[1].metric(
            "Macro Precision",
            f'{weighted["Macro_Precision"] * 100:.4f}%'
        )

        metric_columns[2].metric(
            "Macro Recall",
            f'{weighted["Macro_Recall"] * 100:.4f}%'
        )

        metric_columns[3].metric(
            "Macro F1-score",
            f'{weighted["Macro_F1"] * 100:.4f}%'
        )

        st.caption(
            "Test set: 378,120 records. These values come from the "
            "saved full test evaluation, not the dashboard sample."
        )

        st.divider()

        # --------------------------------------------------
        # 2. Model comparison
        # --------------------------------------------------
        st.subheader("Comparison of Trained Models")

        display_comparison = comparison.copy()

        percentage_columns = [
            "Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "Macro_F1",
            "Weighted_F1",
            "Balanced_Accuracy"
        ]

        for column in percentage_columns:
            display_comparison[column] = (
                display_comparison[column] * 100
            )

        display_comparison = display_comparison.sort_values(
            "Macro_F1",
            ascending=False
        )

        st.dataframe(
            display_comparison.style.format({
                column: "{:.4f}%"
                for column in percentage_columns
            }),
            width="stretch",
            hide_index=True
        )

        chart_data = comparison.set_index("Model")[
            ["Macro_F1", "Weighted_F1"]
        ] * 100

        st.write("Macro F1 and Weighted F1 comparison")

        fig, ax = plt.subplots(figsize=(10, 5))
        chart_data.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )
        ax.set_title("Model Performance Comparison")
        ax.set_xlabel("Model")
        ax.set_ylabel("F1-score (%)")
        ax.set_ylim(0, 105)
        ax.legend(["Macro F1", "Weighted F1"])
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # --------------------------------------------------
        # 3. Per-class classification report
        # --------------------------------------------------
        st.subheader("Weighted XGBoost — Per-Class Performance")

        display_report = class_report.copy()

        for column in ["precision", "recall", "f1-score"]:
            display_report[column] *= 100

        st.dataframe(
            display_report.style.format({
                "precision": "{:.2f}%",
                "recall": "{:.2f}%",
                "f1-score": "{:.2f}%",
                "support": "{:,.0f}"
            }),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Support is the number of actual test records for each class. "
            "Classes with very small support require cautious interpretation."
        )

        # --------------------------------------------------
        # 4. Per-class F1 chart
        # --------------------------------------------------
        st.subheader("F1-score by Traffic Class")

        f1_data = class_report.set_index("Class")["f1-score"] * 100
        f1_data = f1_data.sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(f1_data.index, f1_data.values)
        ax.set_xlabel("F1-score (%)")
        ax.set_ylabel("Traffic class")
        ax.set_title("Weighted XGBoost — Per-Class F1-score")
        ax.set_xlim(0, 105)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # --------------------------------------------------
        # 5. Confusion matrix
        # --------------------------------------------------
        st.subheader("Weighted XGBoost — Confusion Matrix")

        st.write(
            "Rows represent actual classes; columns represent "
            "predicted classes. The diagonal contains correct predictions."
        )

        matrix_mode = st.radio(
            "Confusion matrix display",
            ["Counts", "Normalized (%)"],
            horizontal=True
        )

        matrix_values = confusion.to_numpy(dtype=float)

        if matrix_mode == "Normalized (%)":
            row_totals = matrix_values.sum(axis=1, keepdims=True)
            matrix_values = np.divide(
                matrix_values,
                row_totals,
                out=np.zeros_like(matrix_values),
                where=row_totals != 0
            ) * 100

        fig, ax = plt.subplots(figsize=(14, 11))

        image = ax.imshow(
            matrix_values,
            interpolation="nearest",
            aspect="auto"
        )

        fig.colorbar(image, ax=ax)

        class_names = confusion.index.tolist()

        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))

        ax.set_xticklabels(
            class_names,
            rotation=90,
            fontsize=8
        )

        ax.set_yticklabels(
            class_names,
            fontsize=8
        )

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(f"Confusion Matrix — {matrix_mode}")

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("View confusion matrix as a table"):
            st.dataframe(
                confusion,
                width="stretch"
            )

        # --------------------------------------------------
        # 6. Important observations
        # --------------------------------------------------
        st.divider()
        st.subheader("Evaluation Observations")

        st.markdown(
            """
            - Weighted XGBoost achieved the highest macro F1-score
              among the four evaluated models.
            - Overall accuracy is very high, but macro metrics provide
              a more balanced view across traffic classes.
            - Web Attack - XSS remains a difficult class to identify.
            - Web Attack - Brute Force is also frequently confused with XSS.
            - Results for Heartbleed and SQL Injection are based on
              very small test supports and should not be generalized.
            """
        )

        # --------------------------------------------------
        # 7. Download reports
        # --------------------------------------------------
        st.subheader("Download Evaluation Reports")

        col1, col2, col3 = st.columns(3)

        col1.download_button(
            "Download Model Comparison",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

        col2.download_button(
            "Download Class Report",
            data=class_report.to_csv(index=False).encode("utf-8"),
            file_name="weighted_xgboost_class_report.csv",
            mime="text/csv"
        )

        col3.download_button(
            "Download Confusion Matrix",
            data=confusion.to_csv().encode("utf-8"),
            file_name="weighted_xgboost_confusion_matrix.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(f"Unable to load model evaluation reports: {error}")
        st.exception(error)
