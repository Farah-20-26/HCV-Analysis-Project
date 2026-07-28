"""
Association Rules Analysis - Task 8
=====================================
Steps:
1. Load the data and impute missing values (median).
2. Discretize each numeric lab variable into 3 equal-frequency bins
   (Low / Medium / High), then one-hot encode all categorical columns
   (lab bins, Sex, Category) so each transaction is a set of items.
3. Run the Apriori algorithm to find frequent itemsets, then extract
   association rules using support, confidence, and lift.
4. Report the strongest rules that predict each diagnostic category.
"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# --------------------------------------------------------------------------
# 1) Load data and impute missing values
# --------------------------------------------------------------------------
df = pd.read_csv("hcvdat0.csv", index_col=0)
NUM_COLS = ["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"]
df[NUM_COLS] = df[NUM_COLS].apply(lambda s: s.fillna(s.median()))

# --------------------------------------------------------------------------
# 2) Discretize numeric variables into Low / Medium / High categories
# --------------------------------------------------------------------------
df_ar = pd.DataFrame(index=df.index)
for col in NUM_COLS:
    df_ar[col] = pd.qcut(df[col], 3, labels=["Low", "Med", "High"], duplicates="drop")

df_ar["Sex"] = df["Sex"]
df_ar["Category"] = df["Category"]

transactions = pd.get_dummies(df_ar, columns=NUM_COLS + ["Sex", "Category"])

# --------------------------------------------------------------------------
# 3) Apriori + association rules
# --------------------------------------------------------------------------
frequent_itemsets = apriori(transactions, min_support=0.03, use_colnames=True, max_len=3)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)

print(f"Number of frequent itemsets: {len(frequent_itemsets)}")
print(f"Total number of association rules: {len(rules)}")

# --------------------------------------------------------------------------
# 4) Strongest rules predicting each diagnostic category
# --------------------------------------------------------------------------


def format_itemset(s):
    return " AND ".join(sorted(str(i) for i in s))


for disease in ["Category_1=Hepatitis", "Category_2=Fibrosis", "Category_3=Cirrhosis"]:
    sub = rules[rules["consequents"].apply(lambda s: disease in s)]
    sub = sub[sub["confidence"] >= 0.15].sort_values("lift", ascending=False).head(5)
    if len(sub) == 0:
        continue
    print(f"\n=== Strongest rules predicting {disease} ===")
    for _, r in sub.iterrows():
        print(f"  {format_itemset(r['antecedents'])}  ->  {disease}   "
              f"(support={r['support']:.3f}, confidence={r['confidence']:.3f}, "
              f"lift={r['lift']:.2f})")
