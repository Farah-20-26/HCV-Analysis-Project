"""
HCV Data Analysis
==================
Data preparation, baseline classification models (Task 5), and testing
three data-level improvements (Task 6) on the UCI Hepatitis C Virus
(HCV) dataset.

Pipeline overview:
1. Load data and inspect class distribution / missing values.
2. Preprocess: median imputation, RobustScaler, one-hot encoding for Sex.
   All steps are wrapped in a scikit-learn Pipeline so that every
   transformation is fitted on training data only within each
   cross-validation fold.
3. Train and evaluate three baseline models (Random Forest, SVM,
   Logistic Regression) with Stratified 5-Fold Cross-Validation, using
   F1-macro (equal weight per class) as the primary metric, since the
   dataset is heavily imbalanced.
4. Test three data-level improvements: feature engineering (AST/ALT
   ratio), oversampling the minority classes with SMOTE, and outlier
   handling via IQR winsorizing (capping instead of deleting rows).
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.base import BaseEstimator, TransformerMixin

# SMOTE is applied through imblearn's Pipeline so that resampling only
# happens on the training fold during cross-validation, never on the
# validation/test fold.
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# 1) Load the data
# --------------------------------------------------------------------------
df = pd.read_csv("hcvdat0.csv", index_col=0)  # index_col=0 drops the non-predictive ID column

y = df["Category"]
X = df.drop(columns=["Category"])

NUM_COLS = ["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]
CAT_COLS = ["Sex"]

print("Number of records:", len(df))
print("\nClass distribution:\n", y.value_counts())
print("\nMissing values per column:\n", X.isna().sum()[X.isna().sum() > 0])

# --------------------------------------------------------------------------
# 2) Preprocessing pipeline: median imputation -> RobustScaler for numeric
#    columns, one-hot encoding for Sex.
# --------------------------------------------------------------------------
preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
    ]), NUM_COLS),
    ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
])

models = {
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=300,
                                             class_weight="balanced"),
    "SVM": SVC(random_state=RANDOM_STATE, class_weight="balanced"),
    "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=2000,
                                               class_weight="balanced"),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# --------------------------------------------------------------------------
# 3) Baseline models - Task 5
#    Reporting both F1-weighted and F1-macro; F1-macro is used as the main
#    metric since it weights every class equally, which is appropriate for
#    an imbalanced target variable.
# --------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Baseline models - Stratified 5-Fold Cross-Validation")
print("=" * 70)
baseline_scores = {}
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocess), ("clf", clf)])
    f1_weighted = cross_val_score(pipe, X, y, cv=cv, scoring="f1_weighted").mean()
    f1_macro = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro").mean()
    baseline_scores[name] = f1_macro
    print(f"{name:<22} F1-weighted: {f1_weighted:.4f}   F1-macro: {f1_macro:.4f}")


def evaluate_pipeline(pipe, X_data, y_data, cv_splitter):
    """Evaluate a pipeline with cross-validation, return mean F1-macro."""
    return cross_val_score(pipe, X_data, y_data, cv=cv_splitter, scoring="f1_macro").mean()


# Random Forest is used as the base model for testing the improvements below.
base_clf = RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=300,
                                   class_weight="balanced")
base_pipe = Pipeline([("prep", preprocess), ("clf", base_clf)])
base_f1_macro = evaluate_pipeline(base_pipe, X, y, cv)
print(f"\nBaseline F1-macro (Random Forest) = {base_f1_macro:.4f}")

# --------------------------------------------------------------------------
# 4) Improvement 1: Feature engineering - AST/ALT ratio
# --------------------------------------------------------------------------
X_fe = X.copy()
X_fe["AST_ALT_Ratio"] = X_fe["AST"] / X_fe["ALT"].replace(0, np.nan)
X_fe["AST_ALT_Ratio"] = X_fe["AST_ALT_Ratio"].fillna(X_fe["AST_ALT_Ratio"].median())

preprocess_fe = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())]),
     NUM_COLS + ["AST_ALT_Ratio"]),
    ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
])
pipe_fe = Pipeline([("prep", preprocess_fe), ("clf", RandomForestClassifier(
    random_state=RANDOM_STATE, n_estimators=300, class_weight="balanced"))])
f1_fe = evaluate_pipeline(pipe_fe, X_fe, y, cv)
print(f"\nF1-macro after adding AST/ALT ratio: {f1_fe:.4f} (change: {f1_fe - base_f1_macro:+.4f})")

# --------------------------------------------------------------------------
# 5) Improvement 2: SMOTE oversampling, applied within training folds only
#    k_neighbors=2 is used because the smallest class has very few members
#    per training fold, which would otherwise cause SMOTE to fail when
#    looking for its default 5 nearest neighbors.
# --------------------------------------------------------------------------
pipe_smote = ImbPipeline([
    ("prep", preprocess),
    ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=2)),
    ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=300)),
])
f1_smote = cross_val_score(pipe_smote, X, y, cv=cv, scoring="f1_macro").mean()
print(f"F1-macro after SMOTE: {f1_smote:.4f} (change: {f1_smote - base_f1_macro:+.4f})")


# --------------------------------------------------------------------------
# 6) Improvement 3: Outlier handling via IQR winsorizing (capping values
#    instead of deleting records). IQR bounds are learned from training
#    data only.
# --------------------------------------------------------------------------
class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Clips values at IQR bounds (learned from training data) instead of
    deleting rows."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.clip(lower=self.lower_, upper=self.upper_, axis=1).values


preprocess_winsor = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", IQRWinsorizer(factor=1.5)),
        ("scale", RobustScaler()),
    ]), NUM_COLS),
    ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
])
pipe_winsor = Pipeline([("prep", preprocess_winsor), ("clf", RandomForestClassifier(
    random_state=RANDOM_STATE, n_estimators=300, class_weight="balanced"))])
f1_winsor = evaluate_pipeline(pipe_winsor, X, y, cv)
print(f"F1-macro after IQR winsorizing: {f1_winsor:.4f} (change: {f1_winsor - base_f1_macro:+.4f})")

# --------------------------------------------------------------------------
# 7) Summary
# --------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Summary of improvements (F1-macro, model: Random Forest)")
print("=" * 70)
summary = pd.DataFrame({
    "Improvement": ["Baseline", "Feature engineering (AST/ALT Ratio)", "SMOTE",
                     "Outlier winsorizing (IQR)"],
    "F1-macro": [base_f1_macro, f1_fe, f1_smote, f1_winsor],
})
summary["Change vs baseline"] = summary["F1-macro"] - base_f1_macro
print(summary.to_string(index=False))
