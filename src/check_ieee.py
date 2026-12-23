r"""Check the IEEE-CIS data (facts for Table 2 and the E2 split).

TransactionDT is a time offset in seconds from an undisclosed start date,
so periods are reported in days from the first transaction.

Run from the project folder:
    python src\check_ieee.py
"""
import pandas as pd

TRAIN = "data/ieee/train_transaction.csv"
IDENT = "data/ieee/train_identity.csv"


def main():
    header = pd.read_csv(TRAIN, nrows=0).columns
    groups = {}
    for c in header:
        key = c.rstrip("0123456789") if c[-1].isdigit() else c
        groups.setdefault(key, []).append(c)
    print("Columns in train_transaction:", len(header))
    print("  " + ", ".join(f"{k} ({len(v)})" if len(v) > 1 else k
                           for k, v in groups.items()))

    base = [c for c in header if not c.startswith("V")]
    df = pd.read_csv(TRAIN, usecols=base)
    n, f = len(df), int(df.isFraud.sum())
    days = (df.TransactionDT - df.TransactionDT.min()) / 86400
    print(f"\nRows: {n:,}   Frauds: {f:,} ({f / n:.3%})")
    print(f"Duplicate TransactionIDs: {df.TransactionID.duplicated().sum():,}")
    print(f"Time span: {days.max():.1f} days")
    print(f"Amount: median {df.TransactionAmt.median():.2f}, "
          f"max {df.TransactionAmt.max():,.2f}")

    ident = pd.read_csv(IDENT, usecols=["TransactionID"])
    share = df.TransactionID.isin(ident.TransactionID).mean()
    print(f"Rows with identity data: {share:.1%}")

    df = df.sort_values("TransactionDT")
    half = n // 2
    for name, part in [("First half (by time)", df.iloc[:half]),
                       ("Second half (by time)", df.iloc[half:])]:
        d = (part.TransactionDT - df.TransactionDT.min()) / 86400
        print(f"  {name}: {len(part):,} rows, days {d.min():.0f} to {d.max():.0f}, "
              f"fraud rate {part.isFraud.mean():.3%}")

    month = (days // 30).astype(int)
    print("\nBy 30-day block:")
    print(df.assign(block=month).groupby("block").isFraud
          .agg(rows="size", fraud_rate="mean")
          .assign(fraud_rate=lambda t: t.fraud_rate.map("{:.2%}".format))
          .to_string())

    print("\nProduct code:")
    print(df.groupby("ProductCD").isFraud.agg(rows="size", fraud_rate="mean")
          .assign(fraud_rate=lambda t: t.fraud_rate.map("{:.2%}".format))
          .to_string())

    miss = df.isna().mean().sort_values(ascending=False)
    print(f"\nColumns (excluding V) more than half empty: {(miss > 0.5).sum()} of {len(miss)}")


if __name__ == "__main__":
    main()