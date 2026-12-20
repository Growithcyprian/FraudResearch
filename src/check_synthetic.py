r"""Check the BankSim and Sparkov datasets (facts for Table 2 and S1 Table).

Run from the project folder:
    python src\check_synthetic.py
"""
import pandas as pd

BANKSIM = "data/banksim/bs140513_032310.csv"
SPARKOV = ["data/sparkov/fraudTrain.csv", "data/sparkov/fraudTest.csv"]


def banksim():
    df = pd.read_csv(BANKSIM)
    # Text columns are stored with single quotes, e.g. 'es_food'
    for c in ["customer", "age", "gender", "zipcodeOri", "merchant",
              "zipMerchant", "category"]:
        df[c] = df[c].astype(str).str.strip("'")
    n, f = len(df), int(df.fraud.sum())
    print("=== BankSim ===")
    print(f"Rows: {n:,}   Frauds: {f:,} ({f / n:.3%})")
    print(f"Steps (days): {df.step.min()} to {df.step.max()} "
          f"({df.step.nunique()} distinct)")
    print(f"Customers: {df.customer.nunique():,}   Merchants: {df.merchant.nunique():,}")
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")
    print(f"Amount: median {df.amount.median():.2f}, max {df.amount.max():,.2f}")
    half = df.step.max() / 2
    for name, part in [("First half of steps", df[df.step <= half]),
                       ("Second half of steps", df[df.step > half])]:
        print(f"  {name}: {len(part):,} rows, fraud rate {part.fraud.mean():.3%}")
    cats = df.groupby("category").fraud.agg(["size", "mean"]) \
        .sort_values("size", ascending=False)
    cats.columns = ["rows", "fraud rate"]
    cats["fraud rate"] = cats["fraud rate"].map(lambda x: f"{x:.2%}")
    print("Categories:")
    print(cats.to_string())


def sparkov():
    cols = ["trans_date_trans_time", "cc_num", "merchant", "category", "amt",
            "trans_num", "is_fraud"]
    parts = [pd.read_csv(p, usecols=cols) for p in SPARKOV]
    print("\n=== Sparkov ===")
    for p, part in zip(SPARKOV, parts):
        print(f"{p}: {len(part):,} rows")
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df.trans_date_trans_time)
    n, f = len(df), int(df.is_fraud.sum())
    print(f"Rows: {n:,}   Frauds: {f:,} ({f / n:.3%})")
    print(f"Dates: {df.time.min()} to {df.time.max()}")
    print(f"Cards: {df.cc_num.nunique():,}   Merchants: {df.merchant.nunique():,}")
    print(f"Duplicate transaction IDs: {df.trans_num.duplicated().sum():,}")
    print(f"Amount: median {df.amt.median():.2f}, max {df.amt.max():,.2f}")
    for year, part in df.groupby(df.time.dt.year):
        print(f"  {year}: {len(part):,} rows, {int(part.is_fraud.sum()):,} frauds "
              f"({part.is_fraud.mean():.3%})")
    cats = df.groupby("category").is_fraud.agg(["size", "mean"]) \
        .sort_values("size", ascending=False)
    cats.columns = ["rows", "fraud rate"]
    cats["fraud rate"] = cats["fraud rate"].map(lambda x: f"{x:.2%}")
    print("Categories:")
    print(cats.to_string())


if __name__ == "__main__":
    banksim()
    sparkov()