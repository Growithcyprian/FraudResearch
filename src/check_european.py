"""Check the European cardholder dataset against Table 2 of the paper.

Run from the project folder:
    python src\\check_european.py
"""
import pandas as pd

PATH = "data/european/creditcard.csv"

df = pd.read_csv(PATH)
n = len(df)
frauds = int(df["Class"].sum())

print("=== European cardholder dataset ===")
print(f"Rows (transactions)      : {n:,}")
print(f"Columns                  : {df.shape[1]}")
print(f"Frauds (Class = 1)       : {frauds:,}")
print(f"Fraud rate               : {frauds / n:.4%}")
print(f"Missing values           : {int(df.isna().sum().sum())}")

# Time is seconds since the first transaction.
hours = df["Time"].max() / 3600
print(f"Time span                : {hours:.1f} hours ({hours / 24:.2f} days)")
day1 = df["Time"] < 86400
print(f"Day 1 rows / frauds      : {int(day1.sum()):,} / {int(df.loc[day1, 'Class'].sum())}")
print(f"Day 2 rows / frauds      : {int((~day1).sum()):,} / {int(df.loc[~day1, 'Class'].sum())}")

# Duplicates matter for condition L3 in E1.
dup_all = df.duplicated(keep="first")
print(f"Exact duplicate rows     : {int(dup_all.sum()):,}")
print(f"  of which frauds        : {int(df.loc[dup_all, 'Class'].sum())}")

features = [c for c in df.columns if c != "Class"]
dup_feat = df.duplicated(subset=features, keep=False)
labels_per_group = df[dup_feat].groupby(features)["Class"].nunique()
print(f"Same features, both labels: {int((labels_per_group > 1).sum())}")

clean = df.drop_duplicates()
print(
    f"After removing duplicates: {len(clean):,} rows, "
    f"{int(clean['Class'].sum())} frauds ({clean['Class'].mean():.4%})"
)

print(
    f"\nAmount: min {df['Amount'].min():.2f}, "
    f"median {df['Amount'].median():.2f}, max {df['Amount'].max():.2f}"
)