# Income Prediction on Census Data: An End-to-End Machine Learning Pipeline

**Course:** Tools and Techniques for Data Science
**Team:** Maryam Zafar (2604851), Emaan Aqeel (2604852)
**Instructor:** Sir Danish

## Problem

Predict whether an individual earns more than 50,000 dollars per year, using census attributes.
This is a binary classification task on an imbalanced dataset (23.9% positive class).

## Dataset

- **Name:** Adult (Census Income), UCI Machine Learning Repository
- **Access:** through `sklearn.datasets.fetch_openml(data_id=1590)` (OpenML 1590). No manual download is needed.
- **Size:** 48,842 raw records, 14 features (6 numeric, 8 categorical)
- **Known issues:** missing values encoded as `?` in workclass, occupation and native-country; 57 duplicate rows.
- The dataset is not redistributed in this repository. It is downloaded automatically by the notebooks.

## Workflow

| Notebook | Purpose |
|---|---|
| `notebooks/01_eda.ipynb` | Loading, missing values, class distribution, correlation analysis |
| `notebooks/02_preprocessing.ipynb` | Duplicate removal, feature engineering, stratified split, preprocessing pipeline |
| `notebooks/03_model_training.ipynb` | 5-fold CV of three models, RandomizedSearchCV tuning, out-of-fold threshold selection |
| `notebooks/04_evaluation.ipynb` | Test evaluation, confusion matrix, permutation importance, fairness audit, calibration |

Run the notebooks in the order above. Each notebook is self-contained and reloads the data.

## Key results (test set)

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.910 | 0.773 |
| Random Forest | 0.921 | 0.814 |
| HistGradientBoosting (tuned) | 0.927 | 0.824 |

- Threshold 0.66 (chosen on training out-of-fold predictions): precision 0.697, recall 0.753, F1 0.724, accuracy 0.862.
- Fairness audit: false positive rate 0.145 (male) vs 0.038 (female) at threshold 0.66.

## Environment

- Google Colab, CPU runtime (no GPU required)
- Python 3.13, see `requirements.txt` for library versions
- Random seed: 42

## How to run

1. Open the notebooks in Google Colab (File > Upload notebook) or on a local machine.
2. Install dependencies if running locally: `pip install -r requirements.txt`
3. Run the notebooks in order from top to bottom.

## Repository structure

```
project-repository/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── figures/          (plots used in the report and slides)
└── results/          (CSV result tables and the saved model)
```
