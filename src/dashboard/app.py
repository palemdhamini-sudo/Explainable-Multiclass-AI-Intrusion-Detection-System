from prediction import (
    load_prediction_artifacts,
    prepare_uploaded_data,
    predict_traffic
)
from pathlib import Path
import json

import pandas as pd
import streamlit as st
from explainability import render_explainability_page
from model_evaluation import render_model_evaluation_page
from atrs_analysis import render_atrs_analysis_page


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    ROOT
    / "outputs"
    / "reports"
    / "atrs_multiclass"
    / "final_risk_report"
)

ATR_CATEGORY_FILE = REPORT_DIR / "atrs_category_summary.csv"
CLASS_SUMMARY_FILE = REPORT_DIR / "atrs_class_wise_summary.csv"
METRICS_FILE = REPORT_DIR / "atrs_final_metrics.json"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI-Based Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #9CA3AF;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 15px;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD REPORTS
# ============================================================

@st.cache_data
def load_reports():

    required_files = [
        ATR_CATEGORY_FILE,
        CLASS_SUMMARY_FILE,
        METRICS_FILE
    ]

    missing = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Required ATRS report files are missing:\n"
            + "\n".join(missing)
        )

    category_df = pd.read_csv(ATR_CATEGORY_FILE)
    class_df = pd.read_csv(CLASS_SUMMARY_FILE)

    with open(METRICS_FILE, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    return category_df, class_df, metrics


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🛡️ IDS Navigation")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Overview",
        "Traffic Prediction",
        "Explainability",
        "Model Evaluation",
        "ATRS Analysis"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "AI-Based Explainable Intrusion Detection System"
)

st.sidebar.caption(
    "Dataset: CICIDS2017"
)

st.sidebar.caption(
    "Model: Weighted XGBoost"
)

st.sidebar.caption(
    "Classes: 15"
)


# ============================================================
# LOAD DATA
# ============================================================

try:
    category_df, class_df, atrs_metrics = load_reports()

except Exception as error:
    st.error(f"Unable to load dashboard reports: {error}")
    st.stop()


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="main-title">'
        'AI-Based Intrusion Detection System'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Multiclass Network Traffic Classification '
        'with Explainable AI and Adaptive Threat Risk Scoring'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This dashboard presents the CICIDS2017 "
        "multiclass intrusion detection results, "
        "attack-likelihood analysis and explainability workflow."
    )

    # --------------------------------------------------------
    # PROJECT INFORMATION
    # --------------------------------------------------------

    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Dataset", "CICIDS2017")

    with col2:
        st.metric("Traffic Classes", "15")

    with col3:
        st.metric("Selected Model", "Weighted XGBoost")

    with col4:
        st.metric("Test Records", "378,120")

    st.markdown("---")

    # --------------------------------------------------------
    # MULTICLASS MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Multiclass Model Performance")

    st.caption(
        "Weighted XGBoost performance on the untouched "
        "CICIDS2017 test split."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Accuracy",
            "99.8850%"
        )

    with col2:
        st.metric(
            "Macro Precision",
            "92.4129%"
        )

    with col3:
        st.metric(
            "Macro Recall",
            "89.3805%"
        )

    with col4:
        st.metric(
            "Macro F1-Score",
            "90.2891%"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # ATRS PERFORMANCE
    # --------------------------------------------------------

    st.subheader("Adaptive Threat Risk Scoring")

    st.caption(
        "Binary attack-alert performance at the provisional "
        "validation-selected threshold of 0.35."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Attack Precision",
            f"{atrs_metrics['attack_precision'] * 100:.3f}%"
        )

    with col2:
        st.metric(
            "Attack Recall",
            f"{atrs_metrics['attack_recall'] * 100:.3f}%"
        )

    with col3:
        st.metric(
            "Attack F1-Score",
            f"{atrs_metrics['attack_f1'] * 100:.3f}%"
        )

    with col4:
        st.metric(
            "Benign FPR",
            f"{atrs_metrics['benign_false_positive_rate'] * 100:.4f}%"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # ATTACK-LIKELIHOOD CATEGORY DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("Attack-Likelihood Distribution")

    chart_col, table_col = st.columns([1.4, 1])

    with chart_col:

        chart_data = category_df.set_index(
            "AttackLikelihoodLevel"
        )["RecordCount"]

        st.bar_chart(
            chart_data,
            x_label="Attack-Likelihood Level",
            y_label="Number of Records"
        )

    with table_col:

        st.markdown("**Category Summary**")

        display_columns = [
            "AttackLikelihoodLevel",
            "RecordCount",
            "RecordPercentage",
            "ActualAttackRecords",
            "ActualBenignRecords"
        ]

        st.dataframe(
            category_df[display_columns],
            hide_index=True,
            width="stretch"
        )

    st.caption(
        "The likelihood categories represent model-estimated "
        "attack probability, not independently measured "
        "real-world attack severity."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # CLASS-WISE SUMMARY
    # --------------------------------------------------------

    st.subheader("Traffic Class Analysis")

    st.caption(
        "Mean attack-likelihood score for each actual traffic class."
    )

    plot_df = class_df[
        [
            "ActualClass",
            "MeanAttackLikelihoodScore"
        ]
    ].set_index("ActualClass")

    st.bar_chart(
        plot_df,
        horizontal=True,
        x_label="Mean Attack-Likelihood Score",
        y_label="Traffic Class"
    )

    st.markdown("---")

    st.success(
        "Dashboard overview loaded successfully."
    )


# ============================================================
# OTHER PAGES - TO BE IMPLEMENTED
# ============================================================


elif page == "Traffic Prediction":

    st.title("Network Traffic Prediction")

    st.write(
        "Upload a CSV containing network-flow records. "
        "The system will classify each record into one of "
        "15 traffic classes and calculate its ATRS score."
    )

    st.info(
        "Upload a cleaned CICIDS2017-compatible CSV containing "
        "all 78 numeric model features. An optional Label column "
        "will be ignored."
    )

    uploaded_file = st.file_uploader(
        "Upload network traffic CSV",
        type=["csv"],
        key="traffic_csv"
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write(
                f"Records: {len(uploaded_df):,} | "
                f"Columns: {len(uploaded_df.columns)}"
            )

            st.dataframe(
                uploaded_df.head(5),
                hide_index=True,
                width="stretch"
            )

            if len(uploaded_df) == 0:
                st.error("The uploaded CSV contains no records.")

            elif len(uploaded_df) > 100000:
                st.error(
                    "For this dashboard prototype, upload at most "
                    "100,000 records per file."
                )

            else:

                if st.button(
                    "Run Intrusion Detection",
                    type="primary"
                ):

                    with st.spinner(
                        "Loading model and analyzing network traffic..."
                    ):

                        model, encoder, features, benign_id = (
                            load_prediction_artifacts()
                        )

                        X = prepare_uploaded_data(
                            uploaded_df,
                            features
                        )

                        results = predict_traffic(
                            X,
                            model,
                            encoder,
                            benign_id
                        )
                        st.session_state["prediction_input"] = X.copy()
                        st.session_state["prediction_results"] = results.copy()

                    st.success(
                        "Traffic prediction completed successfully."
                    )

                    # --------------------------------------------
                    # SUMMARY METRICS
                    # --------------------------------------------

                    st.subheader("Prediction Summary")

                    total = len(results)

                    attack_count = int(
                        (results["AttackProbability"] >= 0.35).sum()
                    )

                    benign_count = total - attack_count

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric("Total Records", f"{total:,}")
                    col2.metric("Attack Alerts", f"{attack_count:,}")
                    col3.metric("No Alerts", f"{benign_count:,}")

                    col4.metric(
                        "Alert Threshold",
                        "0.35"
                    )

                    # --------------------------------------------
                    # CLASS DISTRIBUTION
                    # --------------------------------------------

                    st.subheader("Predicted Traffic Classes")

                    class_counts = (
                        results["PredictedClass"]
                        .value_counts()
                        .rename_axis("Traffic Class")
                        .reset_index(name="Records")
                    )

                    st.bar_chart(
                        class_counts.set_index("Traffic Class")
                    )

                    # --------------------------------------------
                    # RISK DISTRIBUTION
                    # --------------------------------------------

                    st.subheader("Attack-Likelihood Distribution")

                    risk_counts = (
                        results["AttackLikelihoodLevel"]
                        .value_counts()
                        .reindex(
                            ["Low", "Moderate", "High", "Critical"],
                            fill_value=0
                        )
                    )

                    st.bar_chart(risk_counts)

                    # --------------------------------------------
                    # PREDICTION TABLE
                    # --------------------------------------------

                    st.subheader("Individual Traffic Predictions")

                    st.dataframe(
                        results,
                        hide_index=True,
                        width="stretch"
                    )

                    # --------------------------------------------
                    # DOWNLOAD RESULTS
                    # --------------------------------------------

                    output = pd.concat(
                        [
                            uploaded_df.reset_index(drop=True),
                            results.reset_index(drop=True)
                        ],
                        axis=1
                    )

                    csv_data = output.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="ids_prediction_results.csv",
                        mime="text/csv"
                    )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


elif page == "Explainability":
    render_explainability_page()


elif page == "Model Evaluation":
    render_model_evaluation_page()


elif page == "ATRS Analysis":
    render_atrs_analysis_page()

# ============================================================
# FOOTER
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Research Prototype | CICIDS2017"
)

st.sidebar.caption(
    "Explainable AI + Multiclass IDS + ATRS"
)
