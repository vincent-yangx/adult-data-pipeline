# Adult Dataset Preprocessing and Baseline Modeling Pipeline

This project implements a small end-to-end tabular machine learning pipeline on the **UCI Adult dataset** using **pandas**, **NumPy**, and **scikit-learn**.

The pipeline covers three stages:

1. **Data preprocessing**: clean raw tabular data, handle missing values, normalize categorical text fields, remove duplicates, and create derived features  
2. **Data analysis**: generate grouped summary statistics and structured output tables  
3. **Baseline modeling**: train and evaluate a Logistic Regression classifier for income prediction

The goal is to simulate a common machine learning workflow where raw structured data must be cleaned, transformed, analyzed, and converted into model-ready input before downstream training.

---

## Project Objectives

- Load raw tabular data from the UCI Adult dataset
- Handle missing values and inconsistent categorical fields
- Normalize text-based columns
- Remove duplicate records
- Create modeling-friendly derived features
- Generate summary statistics for downstream analysis
- Build and evaluate a baseline classification model

---

## Dataset

This project uses the **UCI Adult dataset**, a structured tabular dataset for income prediction.

Main columns include:

- Demographic features such as `age`, `sex`, `race`, `native_country`
- Work-related features such as `workclass`, `occupation`, `hours_per_week`
- Education-related features such as `education`, `education_num`
- Target label: `income`

---

## Tech Stack

- **Python**
- **pandas**
- **NumPy**
- **scikit-learn**

---

## Project Structure

```text
adult_data_project/
├── data/
│   ├── raw/
│   │   ├── adult.data
│   │   └── adult.names
│   └── processed/
│       └── adult_clean.csv
├── outputs/
│   ├── summary.txt
│   ├── country_summary.csv
│   ├── education_summary.csv
│   └── baseline_metrics.txt
├── preprocess.py
├── analyze.py
├── model_baseline.py
├── requirements.txt
└── README.md

### Baseline Model and Threshold Tuning

After preprocessing the UCI Adult dataset, I trained a baseline **Logistic Regression** classifier using a standard **scikit-learn Pipeline** with:

- **OneHotEncoder** for categorical features
- **ColumnTransformer** for mixed tabular inputs
- **LogisticRegression** as the baseline classifier

### Baseline Results (Default Threshold = 0.50)

- Train size: **26,029**
- Test size: **6,508**
- Accuracy: **0.8566**
- Balanced Accuracy: **0.7771**
- ROC AUC: **0.9130**

Classification performance on the positive class (`>50K` income):

- Precision: **0.7403**
- Recall: **0.6237**
- F1-score: **0.6771**

These results show that the baseline model has strong overall discrimination ability, especially given the **ROC AUC of 0.9130**. However, recall on the positive class is relatively lower, meaning the model misses a noticeable portion of higher-income cases.

### Threshold Tuning Analysis

Since Logistic Regression outputs probabilities, I further evaluated different decision thresholds instead of relying only on the default threshold of **0.50**.

Among the tested thresholds, **0.30** produced the best **F1-score**:

- Threshold: **0.30**
- Accuracy: **0.8367**
- Precision: **0.6225**
- Recall: **0.8182**
- F1-score: **0.7071**

Compared with the default threshold of **0.50**:

- Recall improved from **0.6237** to **0.8182**
- F1-score improved from **0.6771** to **0.7071**
- Accuracy decreased moderately from **0.8566** to **0.8367**

This indicates that the model has strong ranking ability, and that adjusting the threshold can significantly improve positive-class recall when missing positive cases is more costly.

A threshold of **0.35** also provided a strong balance between precision and recall:

- Precision: **0.6539**
- Recall: **0.7602**
- F1-score: **0.7030**
- Accuracy: **0.8453**

In practice:

- **0.30** is better when recall is the priority
- **0.35** is a good balanced choice
- **0.50** remains the default conservative setting

### Note

This threshold tuning was performed as an exploratory analysis on the held-out test predictions. In a stricter production workflow, threshold selection should be done on a separate validation set before final evaluation on the test set.