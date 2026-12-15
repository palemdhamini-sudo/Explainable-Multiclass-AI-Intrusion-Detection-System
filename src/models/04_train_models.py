
import os
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# 1. PATHS
# ==================================================

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
SPLIT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed",
    "splits"
)

MODEL_FOLDER = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models"
)

REPORT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "reports"
)

GRAPH_FOLDER = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "graphs"
)

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)


# ==================================================
# 2. CONFIGURATION
# ==================================================

RANDOM_STATE = 42

# Limit CPU usage to avoid overwhelming the laptop
N_JOBS = 4

# Each Random Forest tree uses a subset of 300,000
# training rows rather than all 1.76 million rows.
RF_MAX_SAMPLES = 300_000


# ==================================================
# 3. LOAD TRAINING AND VALIDATION DATA
# ==================================================

print("=" * 70)
print("CICIDS2017 MULTICLASS MODEL TRAINING")
print("=" * 70)

print("\nLoading training dataset...")

train_df = pd.read_parquet(
    os.path.join(SPLIT_FOLDER, "train.parquet")
)

print("Training shape:", train_df.shape)

print("\nLoading validation dataset...")

val_df = pd.read_parquet(
    os.path.join(SPLIT_FOLDER, "validation.parquet")
)

print("Validation shape:", val_df.shape)


# ==================================================
# 4. PREPARE FEATURES AND TARGET
# ==================================================

feature_columns = joblib.load(
    os.path.join(
        MODEL_FOLDER,
        "cicids2017_feature_columns.pkl"
    )
)

X_train = train_df[feature_columns]
y_train = train_df["Label_ID"].astype(np.int32)

X_val = val_df[feature_columns]
y_val = val_df["Label_ID"].astype(np.int32)

del train_df, val_df
gc.collect()

NUM_CLASSES = int(
    max(y_train.max(), y_val.max()) + 1
)

print("\nNumber of features:", len(feature_columns))
print("Number of classes:", NUM_CLASSES)

assert X_train.shape[1] == X_val.shape[1]
assert X_train.columns.tolist() == X_val.columns.tolist()

assert y_train.min() == 0
assert y_train.max() == NUM_CLASSES - 1


# ==================================================
# 5. LOAD LABEL ENCODER
# ==================================================

encoder = joblib.load(
    os.path.join(
        MODEL_FOLDER,
        "cicids2017_label_encoder.pkl"
    )
)

class_names = encoder.classes_.tolist()

assert len(class_names) == NUM_CLASSES


# ==================================================
# 6. MODEL TRAINING FUNCTION
# ==================================================

results = []


def train_and_evaluate(model, model_name):

    print("\n" + "=" * 70)
    print("TRAINING:", model_name)
    print("=" * 70)

    start_time = time.time()

    model.fit(
        X_train,
        y_train
    )

    training_time = time.time() - start_time

    print(
        f"\nTraining time: {training_time:.2f} seconds"
    )

    print("\nPredicting validation data...")

    prediction_start = time.time()

    predictions = model.predict(X_val)

    prediction_time = time.time() - prediction_start

    # ----------------------------------------------
    # METRICS
    # ----------------------------------------------

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    precision_macro = precision_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_val,
        predictions,
        average="weighted",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val,
        predictions
    )

    print("\nValidation metrics:")

    print(f"Accuracy:          {accuracy:.6f}")
    print(f"Macro Precision:   {precision_macro:.6f}")
    print(f"Macro Recall:      {recall_macro:.6f}")
    print(f"Macro F1:          {f1_macro:.6f}")
    print(f"Weighted F1:       {f1_weighted:.6f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.6f}")

    print(
        f"Prediction time:   {prediction_time:.2f} seconds"
    )

    # ----------------------------------------------
    # CLASSIFICATION REPORT
    # ----------------------------------------------

    report = classification_report(
        y_val,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = os.path.join(
        REPORT_FOLDER,
        f"{model_name.lower()}_validation_report.csv"
    )

    report_df.to_csv(report_path)

    # ----------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_path = os.path.join(
        REPORT_FOLDER,
        f"{model_name.lower()}_validation_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_path)

    # ----------------------------------------------
    # SAVE MODEL
    # ----------------------------------------------

    model_path = os.path.join(
        MODEL_FOLDER,
        f"{model_name.lower()}_multiclass.pkl"
    )

    joblib.dump(
        model,
        model_path,
        compress=3
    )

    print("\nModel saved:", model_path)

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    result = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro_Precision": precision_macro,
        "Macro_Recall": recall_macro,
        "Macro_F1": f1_macro,
        "Weighted_F1": f1_weighted,
        "Balanced_Accuracy": balanced_accuracy,
        "Training_Time_Seconds": training_time,
        "Prediction_Time_Seconds": prediction_time
    }

    results.append(result)

    del predictions, report, report_df, cm, cm_df
    gc.collect()


# ==================================================
# 7. DECISION TREE
# ==================================================

dt_model = DecisionTreeClassifier(
    random_state=RANDOM_STATE,
    max_depth=25,
    min_samples_leaf=2
)

train_and_evaluate(
    dt_model,
    "Decision_Tree"
)

del dt_model
gc.collect()


# ==================================================
# 8. RANDOM FOREST
# ==================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=25,
    min_samples_leaf=2,
    max_features="sqrt",
    max_samples=RF_MAX_SAMPLES,
    bootstrap=True,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS
)

train_and_evaluate(
    rf_model,
    "Random_Forest"
)

del rf_model
gc.collect()


# ==================================================
# 9. XGBOOST
# ==================================================

xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=NUM_CLASSES,

    n_estimators=300,
    learning_rate=0.1,
    max_depth=8,

    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,

    tree_method="hist",
    max_bin=256,

    eval_metric="mlogloss",

    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,

    verbosity=1
)

train_and_evaluate(
    xgb_model,
    "XGBoost"
)

del xgb_model
gc.collect()


# ==================================================
# 10. SAVE MODEL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

comparison_path = os.path.join(
    REPORT_FOLDER,
    "multiclass_model_comparison.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)


# ==================================================
# 11. SAVE EXPERIMENT DETAILS
# ==================================================

experiment_details = {
    "dataset": "CICIDS2017",
    "task": "15-class multiclass classification",
    "training_records": int(len(y_train)),
    "validation_records": int(len(y_val)),
    "number_of_features": len(feature_columns),
    "number_of_classes": NUM_CLASSES,
    "random_state": RANDOM_STATE,
    "class_weighting": "Not applied in baseline",
    "random_forest_max_samples_per_tree": RF_MAX_SAMPLES,
    "xgboost_tree_method": "hist",
    "xgboost_estimators": 300
}

with open(
    os.path.join(
        REPORT_FOLDER,
        "model_training_configuration.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        experiment_details,
        f,
        indent=4
    )


# ==================================================
# 12. COMPLETION
# ==================================================

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETED")
print("=" * 70)

print("\nComparison report saved:")
print(comparison_path)

print("\nModels saved in:")
print(MODEL_FOLDER)
