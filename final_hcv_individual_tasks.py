"""
Individual Tasks (Task 7)
============================
Task assignment (based on each student's ID, following the assignment's
digit-sum rule):
  - Student ID 331219 -> Task A (compare missing-value treatments)
  - Student ID 226455 -> Task C (all features vs a selected feature set)

Task A: compares mean vs. median imputation for missing lab values.
Task C: compares using all 12 lab/demographic features vs. the top 5
        features selected with a univariate statistical test
        (SelectKBest / ANOVA F-test).

Both comparisons use the same model (Random Forest), the same
Stratified 5-Fold Cross-Validation setup, and F1-macro as the
evaluation metric, so the two conditions in each task are compared
fairly. All preprocessing steps are built inside a scikit-learn
Pipeline so they are fitted on training data only within each fold.
"""

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

RANDOM_STATE = 42
df = pd.read_csv("hcvdat0.csv", index_col=0)
y = df["Category"]
X = df.drop(columns=["Category"])

NUM_COLS = ["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]
CAT_COLS = ["Sex"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
clf = RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=300, class_weight="balanced")

# --------------------------------------------------------------------------
# Task A: Mean vs. Median imputation
# --------------------------------------------------------------------------
print("=== Task A: comparing missing-value imputation methods ===")
for strategy in ["mean", "median"]:
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy=strategy)), ("scale", RobustScaler())]),
         NUM_COLS),
        ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
    ])
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro").mean()
    print(f"  {strategy} imputation: F1-macro = {f1:.4f}")

# --------------------------------------------------------------------------
# Task C: All features vs. a selected feature subset
# --------------------------------------------------------------------------
print("\n=== Task C: all features vs a selected feature subset ===")

prep_all = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())]),
     NUM_COLS),
    ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
])
pipe_all = Pipeline([("prep", prep_all), ("clf", clf)])
f1_all = cross_val_score(pipe_all, X, y, cv=cv, scoring="f1_macro").mean()
print(f"  All features (12 features):        F1-macro = {f1_all:.4f}")

prep_selected = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", RobustScaler()),
        ("select", SelectKBest(f_classif, k=5)),
    ]), NUM_COLS),
    ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
])
pipe_selected = Pipeline([("prep", prep_selected), ("clf", clf)])
f1_selected = cross_val_score(pipe_selected, X, y, cv=cv, scoring="f1_macro").mean()
print(f"  Top 5 lab features (SelectKBest):  F1-macro = {f1_selected:.4f}")
print(f"  Difference: {f1_selected - f1_all:+.4f}")
