import pandas as pd
import numpy as np 
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import(
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

INPUT_PATH = Path("data/processed/adult_processed.csv")
OUTPUT_DIR = Path("outputs")
METRICS_PATH = OUTPUT_DIR / "baseline_metrics.txt"
THRESHOLD_PATH = OUTPUT_DIR / "threshold_analysis.csv"

def load_data():
    df = pd.read_csv(INPUT_PATH)
    return df

def prepare_features_and_target(df: pd.DataFrame):
    if "high_income_flag" in df.columns:
        y = df["high_income_flag"]
    else:
        df["high_income_flag"] = np.select(df["income"] == ">50k", 1, 0)
        y = df["high_income_flag"]
    X = df.drop(columns=["income", "high_income_flag"])
    return X, y

def build_pipeline(X:pd.DataFrame):
    categorical_cols = X.select_dtypes(include = ["string"]).columns.tolist()
    numerical_cols = X.select_dtypes(include = ["number", "bool"]).columns.tolist()
    preprocessor = ColumnTransformer(
        transformers = [
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown = "ignore"), categorical_cols)
        ]
    )

    model = Pipeline(
        steps = [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter = 1000))
        ]
    )

    return model, categorical_cols, numerical_cols

def threshold_analysis(y_true, y_proba, thresholds = None):
    if thresholds is None:
        thresholds = np.arange(0.1, 0.9, 0.05)

    rows = []
    for th in thresholds:
        y_pred = (y_proba >= th).astype(int)

        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        rows.append({"threshold": th, "precision": precision, "recall": recall, "f1_score": f1, "accuracy": acc})

    return pd.DataFrame(rows)

def main():
    df = load_data()
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)
    model, categorical_cols, numerical_cols = build_pipeline(X_train)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    threshold_df = threshold_analysis(y_test, y_proba)

    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    class_report = classification_report(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    OUTPUT_DIR.mkdir(parents = True, exist_ok = True)
    with open(METRICS_PATH, "w", encoding = "utf-8") as f:
        f.write(f"Baseline Logistic Regression Metrics\n")
        f.write(f"Train Size : {len(X_train)}\n")
        f.write(f"Test Size : {len(X_test)}\n")
        f.write(f"categorical columns: {len(categorical_cols)}: {categorical_cols}\n")
        f.write(f"numerical columns: {len(numerical_cols)}: {numerical_cols}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Balanced Accuracy: {balanced_acc:.4f}\n")
        f.write(f"ROC AUC: {roc_auc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(class_report)
        f.write("\n\nThreshold Analysis:\n")
        f.write(threshold_df.to_string(index=False))

    print(f"Baseline metrics saved to {METRICS_PATH}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")

    threshold_df.to_csv(THRESHOLD_PATH, index=False)
    print(f"Threshold analysis saved to {THRESHOLD_PATH}")

if __name__ == "__main__":
    main()