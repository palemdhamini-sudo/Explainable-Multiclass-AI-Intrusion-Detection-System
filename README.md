# AI-Based Intrusion Detection System

An explainable, machine-learning-based Intrusion Detection System (IDS) developed as a final-year major project. The system combines multiclass traffic classification, SHAP-based explanations, Adaptive Threat Risk Scoring (ATRS), and Explanation Stability Analysis (ESA).

## Project Overview

This project explores a multiclass approach to network intrusion detection. It identifies different categories of network traffic and provides model explanations and risk-oriented summaries.

Main components:

- Multiclass network traffic classification.
- Class-weighted XGBoost to address class imbalance.
- SHAP-based global and class-specific feature explanations.
- Analysis of Web Attack classification errors, particularly XSS and Brute Force.
- Explanation Stability Analysis (ESA).
- Adaptive Threat Risk Scoring (ATRS).
- Streamlit dashboard for prediction, explainability, model evaluation, and risk analysis.

## Dataset

Experiments use the **CICIDS2017** dataset.

The processed dataset contains:

- **Records:** 2,520,798
- **Features:** 78
- **Target:** `Label`
- **Classes:** 15

The dataset is not included in this repository. Download it from the Canadian Institute for Cybersecurity:

https://www.unb.ca/cic/datasets/ids-2017.html

Place the extracted original CSV files under:

`dataset/MachineLearningCVE/`

The preprocessing scripts generate the cleaned dataset and train, validation, and test splits under `dataset/processed/`.

## Methodology

### 1. Data preprocessing

The preprocessing pipeline includes:

- Reading the CICIDS2017 CSV files.
- Cleaning column names and converting feature columns to numeric values.
- Handling infinite and invalid values.
- Normalizing malformed Web Attack label representations.
- Removing duplicate records.
- Encoding target labels.
- Creating stratified train, validation, and test splits.

The processed dataset contains 2,520,798 records after duplicate removal.

| Split | Records | Proportion |
|---|---:|---:|
| Training | 1,764,558 | 70% |
| Validation | 378,120 | 15% |
| Test | 378,120 | 15% |

The split uses `random_state=42`. Tree-based models are trained without feature scaling.

### 2. Multiclass model training

The project evaluates Decision Tree, Random Forest, baseline XGBoost, and class-weighted XGBoost models.

The weighted XGBoost implementation uses class-dependent sample weights to give greater importance to underrepresented classes. The weight calculation is based on:

`weight_c = sqrt(N / (K * n_c))`

where `N` is the number of training records, `K` is the number of classes, and `n_c` is the number of training records in class `c`. The calculated weights are capped and normalized before training.

### 3. Explainable AI using SHAP

SHAP (SHapley Additive exPlanations) is used to examine feature contributions to model predictions.

The explainability experiments include:

- Global feature importance.
- Class-specific feature importance.
- SHAP summary visualizations.
- Analysis of XSS records misclassified as Web Attack - Brute Force.
- Pairwise SHAP margin analysis.
- Statistical and background-sensitivity analysis.

SHAP values describe model output contributions. They should not be interpreted as proof of causality.

### 4. Explanation Stability Analysis

Explanation Stability Analysis investigates whether selected feature explanations remain consistent when the SHAP background sample changes.

The three-background experiment produced the following rank correlations:

- 0.997623
- 0.998634
- 0.995321

These results indicate high ranking agreement in the tested experiment. They do not establish stability across all datasets, environments, or sampling strategies.

### 5. Adaptive Threat Risk Scoring

ATRS converts multiclass model probabilities into an attack-likelihood score:

`AttackLikelihoodScore = 100 * (1 - P(BENIGN))`

The score ranges from 0 to 100.

| Score range | Category |
|---|---|
| 0–25 | Low |
| >25–50 | Moderate |
| >50–75 | High |
| >75–100 | Critical |

These categories represent model-estimated attack likelihood, not verified real-world threat severity.

A threshold of **0.35** was selected using validation data for binary alert generation.

## Experimental Results

### Multiclass test performance

The following results were obtained on the held-out CICIDS2017 test split.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Decision Tree | 99.8310% | 0.871276 |
| Random Forest | 99.8241% | 0.695371 |
| Baseline XGBoost | 99.8828% | 0.898922 |
| Weighted XGBoost | **99.8850%** | **0.902891** |

Weighted XGBoost test metrics:

| Metric | Result |
|---|---:|
| Accuracy | 99.8850% |
| Macro Precision | 0.924129 |
| Macro Recall | 0.893805 |
| Macro F1-score | 0.902891 |
| Weighted F1-score | 0.998857 |

The weighted model improves macro F1 over baseline XGBoost by approximately 0.40 percentage points. High accuracy and weighted F1 should be considered alongside macro metrics because the dataset is highly imbalanced.

### ATRS alert evaluation

At the validation-selected threshold of 0.35, the test-set alert evaluation produced:

| Metric | Result |
|---|---:|
| Precision | 99.5400% |
| Recall | 99.9702% |
| F1-score | 99.7547% |
| Benign false-positive rate | 0.0939% |

These are binary alert-generation metrics derived from the multiclass model's benign probability. They are not equivalent to multiclass attack-subtype classification performance.

### Important class-level observation

The test set contains 98 XSS records. The model correctly classified 32, while 65 were classified as Web Attack - Brute Force and one as another class.

This illustrates why high overall accuracy and attack-alert recall do not necessarily imply equally strong performance for every attack subtype.

## Streamlit Dashboard

The dashboard includes:

- **Overview:** Model and project performance summary.
- **Traffic Prediction:** Upload traffic data and generate predictions.
- **Explainability:** Inspect SHAP-based explanations.
- **Model Evaluation:** Compare models and inspect classification metrics.
- **ATRS Analysis:** Explore risk categories, thresholds, calibration, and alert performance.

## Project Structure

```text
AI-Based-Intrusion-Detection-System/
│
├── notebooks/
│   └── github_clean/
│       ├── 01_Data_Exploration.ipynb
│       ├── 02_Data_Preprocessing.ipynb
│       ├── 03_Model_Training.ipynb
│       ├── 04_Model_Optimization.ipynb
│       ├── 05_Final_Model.ipynb
│       └── 06_Explainable_AI.ipynb
│
├── outputs/
│   ├── graphs/
│   ├── models/
│   └── reports/
│
├── results/
│   ├── explanation_stability.csv
│   └── figures/
│       └── explanation_stability.png
│
├── src/
│   ├── dashboard/
│   ├── data/
│   ├── explainability/
│   └── models/
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/palemdhamini-sudo/Explainable-Multiclass-AI-Intrusion-Detection-System.git
cd Explainable-Multiclass-AI-Intrusion-Detection-System
```

Replace the URL with the actual repository URL after publication.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download CICIDS2017 and place its original CSV files in:

`dataset/MachineLearningCVE/`

Run the preprocessing scripts in order:

```bash
python src/data/01_inspect_dataset.py
python src/data/02_clean_dataset.py
python src/data/03_split_preprocess.py
```

### 5. Train and evaluate the models

```bash
python src/models/04_train_models.py
python src/models/04b_train_weighted_xgboost.py
python src/models/05_evaluate_multiclass_test.py
```

### 6. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

The dashboard should open in your browser at the local Streamlit address.

### Using the included model artifacts

The repository includes the weighted XGBoost model and its feature-column and label-encoder artifacts for dashboard use.

The dataset is not distributed with the repository. Reproducing the full experiments requires downloading CICIDS2017 and running the relevant preprocessing and analysis steps.

## Limitations

- CICIDS2017 has substantial class imbalance, and some attack classes have very few records.
- Results for extremely rare classes should not be treated as conclusive.
- The random stratified split may place related traffic records or capture-period patterns in different splits, potentially producing optimistic estimates.
- Web Attack label normalization cannot recover information already corrupted in the original labels.
- Strong binary alert performance does not guarantee accurate identification of individual attack categories.
- SHAP explanations describe model behavior and do not establish causal relationships.
- ESA experiments cover selected background samples and do not establish universal explanation stability.
- Cross-dataset evaluation using CICIDS2018 has not yet been completed.

## Future Work

- Evaluate generalization using an independent dataset such as CICIDS2018.
- Investigate capture-aware and time-aware evaluation splits.
- Improve recognition of rare attack classes.
- Extend explanation stability experiments across datasets and sampling strategies.
- Further evaluate probability calibration and risk-threshold selection.
- Investigate deployment considerations for real-time network traffic.

## Disclaimer

This project is an academic research prototype. Its predictions and risk scores should not be treated as definitive security assessments or used as the sole basis for operational security decisions.

## License

See the [LICENSE](LICENSE) file for licensing information.
