
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap

from prediction import load_prediction_artifacts


@st.cache_resource
def load_shap_explainer():
    model, encoder, feature_columns, benign_id = load_prediction_artifacts()
    explainer = shap.TreeExplainer(model)
    return explainer, model, feature_columns


def extract_class_shap_values(shap_values, class_index, n_features, n_classes):
    """Handle different SHAP output formats for multiclass models."""

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[class_index])

        if values.ndim == 2:
            return values[0]

        return values.reshape(-1)[:n_features]

    values = np.asarray(shap_values)

    if values.ndim == 2:
        return values[0]

    if values.ndim == 3:
        if values.shape == (1, n_features, n_classes):
            return values[0, :, class_index]

        if values.shape == (1, n_classes, n_features):
            return values[0, class_index, :]

        if values.shape == (n_classes, 1, n_features):
            return values[class_index, 0, :]

    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )


def render_explainability_page():
    st.title("SHAP Explainability")
    st.write(
        "Understand which network traffic features influenced "
        "the model's predicted traffic class."
    )

    if (
        "prediction_input" not in st.session_state
        or "prediction_results" not in st.session_state
    ):
        st.warning(
            "First open Traffic Prediction, upload a CSV, "
            "and run the prediction."
        )
        return

    X = st.session_state["prediction_input"]
    results = st.session_state["prediction_results"]

    if len(X) == 0:
        st.info("No prediction records are available.")
        return

    selected_record = st.selectbox(
        "Select a traffic record",
        options=list(range(len(X))),
        format_func=lambda i: f"Record {i + 1}",
    )

    row = X.iloc[[selected_record]].copy()
    prediction = results.iloc[selected_record]

    st.subheader("Selected Record Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Class",
        str(prediction["PredictedClass"])
    )

    col2.metric(
        "Attack Likelihood",
        f'{prediction["AttackLikelihoodScore"]:.2f}%'
    )

    col3.metric(
        "Prediction Confidence",
        f'{prediction["PredictionConfidence"] * 100:.2f}%'
    )

    st.divider()
    st.subheader("Calculating SHAP Contributions")

    try:
        with st.spinner("Calculating SHAP values for this record..."):
            explainer, model, feature_columns = load_shap_explainer()

            row = row.loc[:, feature_columns].astype(np.float32)

            shap_values = explainer.shap_values(
                row,
                check_additivity=False
            )

            model_classes = np.asarray(model.classes_)
            predicted_id = int(prediction["PredictedClassID"])

            matching_positions = np.where(
                model_classes == predicted_id
            )[0]

            if len(matching_positions) == 0:
                raise ValueError(
                    "Predicted class was not found in model classes."
                )

            class_index = int(matching_positions[0])

            contributions = extract_class_shap_values(
                shap_values,
                class_index,
                len(feature_columns),
                len(model_classes)
            )

        explanation_df = pd.DataFrame({
            "Feature": feature_columns,
            "Feature Value": row.iloc[0].values,
            "SHAP Contribution": contributions
        })

        explanation_df["Absolute Contribution"] = (
            explanation_df["SHAP Contribution"].abs()
        )

        explanation_df = explanation_df.sort_values(
            "Absolute Contribution",
            ascending=False
        )

        st.success("SHAP explanation generated successfully.")

        st.subheader("Top 15 Influential Features")

        top_features = explanation_df.head(15).sort_values(
            "SHAP Contribution"
        )

        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            top_features["Feature"],
            top_features["SHAP Contribution"]
        )

        ax.axvline(0, linewidth=1)
        ax.set_xlabel("SHAP contribution (raw model output)")
        ax.set_ylabel("Network feature")
        ax.set_title(
            f'Feature Contributions for {prediction["PredictedClass"]}'
        )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Feature Contribution Details")

        st.dataframe(
            explanation_df[
                [
                    "Feature",
                    "Feature Value",
                    "SHAP Contribution"
                ]
            ].head(15),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download SHAP Explanation",
            data=explanation_df.to_csv(index=False).encode("utf-8"),
            file_name=f"shap_record_{selected_record + 1}.csv",
            mime="text/csv"
        )

        st.info(
            "Interpretation: a positive SHAP contribution increases "
            "the selected class's raw model output, while a negative "
            "contribution decreases it. These are not direct probability "
            "changes and do not establish causal relationships."
        )

    except Exception as error:
        st.error(f"Could not generate the SHAP explanation: {error}")
        st.exception(error)
