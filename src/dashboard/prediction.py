
from pathlib import Path
import pickle
import zlib

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "outputs/models/xgboost_weighted_multiclass.pkl"
ENCODER_PATH = ROOT / "outputs/models/cicids2017_label_encoder.pkl"
FEATURE_PATH = ROOT / "outputs/models/cicids2017_feature_columns.pkl"

BENIGN_LABEL = "BENIGN"
ALERT_THRESHOLD = 0.35


@st.cache_resource
def load_prediction_artifacts():

    for path in [MODEL_PATH, ENCODER_PATH, FEATURE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Artifact not found: {path}")

    # Model is stored as a zlib-compressed pickle.
    model_bytes = zlib.decompress(MODEL_PATH.read_bytes())
    model = pickle.loads(model_bytes)

    # Encoder is a Joblib artifact.
    encoder = joblib.load(ENCODER_PATH)

    # Feature list is a standard pickle.
    with open(FEATURE_PATH, "rb") as file:
        feature_columns = pickle.load(file)

    if len(feature_columns) != 78:
        raise ValueError(
            f"Expected 78 features, found {len(feature_columns)}"
        )

    benign_id = int(encoder.transform([BENIGN_LABEL])[0])

    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support predict_proba.")

    if model.n_features_in_ != len(feature_columns):
        raise ValueError(
            "Model feature count does not match feature-column artifact."
        )

    return model, encoder, feature_columns, benign_id


def prepare_uploaded_data(uploaded_df, feature_columns):

    df = uploaded_df.copy()

    # Remove whitespace around column names.
    df.columns = df.columns.astype(str).str.strip()

    # Remove duplicate columns created by whitespace normalization.
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"Duplicate columns after trimming spaces: {duplicates}"
        )

    # Label is not a model input.
    df = df.drop(columns=["Label"], errors="ignore")

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing {len(missing_features)} required features: "
            + ", ".join(missing_features[:15])
        )

    # Select features in the exact order used during training.
    X = df.loc[:, feature_columns].copy()

    # Convert every feature to numeric.
    for col in feature_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    invalid_columns = X.columns[X.isna().any()].tolist()

    if invalid_columns:
        raise ValueError(
            "Missing or non-numeric values detected in: "
            + ", ".join(invalid_columns[:15])
            + ". Please upload a cleaned numeric CSV."
        )

    values = X.to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError(
            "Infinite or non-finite feature values detected. "
            "Please clean the uploaded CSV."
        )

    return X


def predict_traffic(X, model, encoder, benign_id):

    probabilities = model.predict_proba(X)

    model_classes = np.asarray(model.classes_)

    benign_positions = np.where(model_classes == benign_id)[0]

    if len(benign_positions) != 1:
        raise ValueError(
            "Could not identify the BENIGN probability column."
        )

    benign_probability = probabilities[:, benign_positions[0]]

    attack_probability = 1.0 - benign_probability

    predicted_positions = np.argmax(probabilities, axis=1)
    predicted_ids = model_classes[predicted_positions].astype(int)

    predicted_labels = encoder.inverse_transform(predicted_ids)

    confidence = probabilities[
        np.arange(len(probabilities)),
        predicted_positions
    ]

    scores = attack_probability * 100

    risk_levels = pd.cut(
        scores,
        bins=[-0.001, 25, 50, 75, 100],
        labels=["Low", "Moderate", "High", "Critical"],
        right=True
    )

    results = pd.DataFrame({
        "PredictedClassID": predicted_ids,
        "PredictedClass": predicted_labels,
        "PredictionConfidence": confidence,
        "BenignProbability": benign_probability,
        "AttackProbability": attack_probability,
        "AttackLikelihoodScore": scores,
        "AttackLikelihoodLevel": risk_levels.astype(str),
        "AlertDecision": np.where(
            attack_probability >= ALERT_THRESHOLD,
            "Alert",
            "No Alert"
        )
    })

    return results
