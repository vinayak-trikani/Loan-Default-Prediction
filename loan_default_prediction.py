"""
Loan Default Prediction using Logistic Regression
=================================================
Predicts whether a loan applicant will default (1) or repay (0).

HOW TO RUN
----------
1) With a real dataset (recommended for your resume):
   - Download a loan dataset from Kaggle (search "loan default prediction"
     or "credit risk dataset"), save it as a CSV file.
   - Run:  python loan_default_prediction.py --csv loans.csv --target loan_status
     (replace "loan_status" with the name of the target column in YOUR file;
      the target must be 0/1, or text like Yes/No, Default/Paid, etc.)

2) Demo mode (synthetic data, only to see how the code works):
   python loan_default_prediction.py --demo

All outputs (charts + metrics) are saved in the "outputs_loan" folder.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # lets the script save charts without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT_DIR = "outputs_loan"
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# STEP 1: Load data
# ----------------------------------------------------------------------
def make_demo_data(n=3000, seed=RANDOM_STATE):
    """Synthetic data ONLY for testing the code. Not real customers."""
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 65, n)
    income = rng.normal(55000, 20000, n).clip(12000, None)
    loan_amount = rng.normal(15000, 8000, n).clip(1000, None)
    existing_loans = rng.integers(0, 6, n)
    employed = rng.choice(["Employed", "Self-employed", "Unemployed"], n, p=[0.7, 0.2, 0.1])

    # Risk rises with big loans, many loans, low income, no job
    score = (
        -1.0
        + 1.2 * (loan_amount / income)
        + 0.35 * existing_loans
        - 0.012 * (age - 40)
        + 1.2 * (employed == "Unemployed")
        + rng.normal(0, 0.8, n)
    )
    default = (score > 0.9).astype(int)

    df = pd.DataFrame({
        "age": age, "income": income.round(0), "loan_amount": loan_amount.round(0),
        "existing_loans": existing_loans, "employment_status": employed,
        "default": default,
    })
    # Add a few missing values so we can practise cleaning
    for col in ["income", "age"]:
        df.loc[rng.choice(n, 60, replace=False), col] = np.nan
    return df


def load_data(args):
    if args.demo:
        print("[INFO] Running in DEMO mode with synthetic data.")
        return make_demo_data(), "default"
    if not args.csv or not args.target:
        raise SystemExit("Provide --csv <file> and --target <column>, or use --demo")
    df = pd.read_csv(args.csv)
    if args.target not in df.columns:
        raise SystemExit(f"Target column '{args.target}' not found. Columns: {list(df.columns)}")
    return df, args.target


# ----------------------------------------------------------------------
# STEP 2: Clean target column
# ----------------------------------------------------------------------
def clean_target(y):
    """Convert the target column into 0/1."""
    if pd.api.types.is_numeric_dtype(y):
        vals = sorted(y.dropna().unique())
        if set(vals) <= {0, 1}:
            return y.astype(int)
        raise SystemExit(f"Numeric target has values {vals[:10]}; expected only 0 and 1.")
    text = y.astype(str).str.strip().str.lower()
    bad = {"1", "yes", "y", "default", "defaulted", "charged off", "charged_off",
           "bad", "true", "fully default", "late"}
    return text.isin(bad).astype(int)


# ----------------------------------------------------------------------
# STEP 3: Build, train and evaluate the model
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Path to loan dataset CSV")
    ap.add_argument("--target", help="Name of the column that says default or not")
    ap.add_argument("--demo", action="store_true", help="Use synthetic demo data")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    df, target = load_data(args)

    print("\n=== DATA OVERVIEW ===")
    print("Rows, columns:", df.shape)
    print("Missing values per column:\n", df.isna().sum()[df.isna().sum() > 0].to_string() or "none")

    # Drop rows where the target is missing, drop ID-like columns
    df = df.dropna(subset=[target]).copy()
    y = clean_target(df[target])
    X = df.drop(columns=[target])
    id_like = [c for c in X.columns
               if X[c].nunique() == len(X) and not pd.api.types.is_float_dtype(X[c])]
    if id_like:
        print("Dropping ID-like columns:", id_like)
        X = X.drop(columns=id_like)

    print(f"\nDefault rate: {y.mean():.1%}  (1 = default, 0 = repaid)")
    if y.mean() < 0.05 or y.mean() > 0.95:
        print("[WARN] Classes are very imbalanced; accuracy alone can be misleading. "
              "Look at recall, precision and ROC-AUC.")

    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    # Cleaning + encoding pipeline:
    #  - numbers: fill missing with median, then scale
    #  - text categories: fill missing with most frequent, then one-hot encode
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    model = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ])

    # Train / test split (80/20), keeping the same default rate in both
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Baseline: always predict the most common class
    baseline_acc = max(y_test.mean(), 1 - y_test.mean())

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Baseline accuracy (always predict majority)": baseline_acc,
    }

    print("\n=== RESULTS ON TEST DATA (never seen during training) ===")
    for k, v in metrics.items():
        print(f"{k:45s}: {v:.3f}")
    print("\nConfusion matrix [rows=actual, cols=predicted]:")
    print(confusion_matrix(y_test, y_pred))
    print("\n", classification_report(y_test, y_pred, target_names=["Repaid", "Default"]))

    # ---- Which factors matter most? (model coefficients) ----
    feat_names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    coef_df = (pd.DataFrame({"feature": feat_names, "coefficient": coefs})
               .assign(abs_coef=lambda d: d.coefficient.abs())
               .sort_values("abs_coef", ascending=False).drop(columns="abs_coef"))
    coef_df.to_csv(f"{OUT_DIR}/feature_coefficients.csv", index=False)
    print("Top factors (positive = raises default risk, negative = lowers it):")
    print(coef_df.head(8).to_string(index=False))

    # ---- Charts ----
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Repaid", "Default"], cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix (test data)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random guess")
    ax.set_title(f"ROC Curve (AUC = {metrics['ROC-AUC']:.2f})"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/roc_curve.png", dpi=150); plt.close(fig)

    top = coef_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top.feature, top.coefficient,
            color=["#c0392b" if c > 0 else "#2e75b6" for c in top.coefficient])
    ax.set_title("Top factors: red raises default risk, blue lowers it")
    ax.set_xlabel("Logistic Regression coefficient")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/top_factors.png", dpi=150); plt.close(fig)

    pd.Series(metrics).to_csv(f"{OUT_DIR}/metrics.csv", header=["value"])
    print(f"\n[DONE] Charts and metrics saved in ./{OUT_DIR}/")
    if args.demo:
        print("[NOTE] These numbers come from SYNTHETIC data. Do NOT put them on your resume. "
              "Run again with your real Kaggle CSV.")


if __name__ == "__main__":
    main()
