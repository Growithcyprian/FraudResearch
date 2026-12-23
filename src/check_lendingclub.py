r"""Check the Lending Club data (facts for Table 2 and the E2 vintages).

A loan is "matured" when its full term has ended by the end of the data
(December 2018): 36-month loans issued up to December 2015, 60-month loans
issued up to December 2013. Only matured loans have a final outcome for
everyone, so only they are used for E2.

Run from the project folder:
    python src\check_lendingclub.py
"""
import pandas as pd

PATH = "data/lendingclub/accepted_2007_to_2018Q4.csv.gz"
BAD = {"Charged Off", "Default",
       "Does not meet the credit policy. Status:Charged Off"}
GOOD = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}
END = pd.Timestamp("2018-12-01")


def main():
    df = pd.read_csv(PATH, usecols=["issue_d", "loan_status", "term"],
                     low_memory=False)
    print(f"Rows in file: {len(df):,}")
    df = df.dropna(subset=["issue_d"])          # the file ends with summary lines
    df["issued"] = pd.to_datetime(df.issue_d, format="%b-%Y")
    df["months"] = df.term.str.extract(r"(\d+)", expand=False).astype(int)
    print(f"Loans: {len(df):,}   Issued {df.issued.min():%b %Y} to {df.issued.max():%b %Y}")

    print("\nLoan status:")
    print(df.loan_status.value_counts().to_string())

    df["resolved"] = df.loan_status.isin(BAD | GOOD)
    df["default"] = df.loan_status.isin(BAD).astype(int)
    # last payment month = issue month + term; it must be December 2018 or earlier
    df["matured"] = (df.issued.dt.year * 12 + df.issued.dt.month + df.months
                     <= END.year * 12 + END.month)
    m = df[df.resolved & df.matured]
    print(f"\nMatured and resolved loans: {len(m):,}   defaults: {m.default.sum():,} "
          f"({m.default.mean():.2%})")

    year = df.issued.dt.year
    t = pd.DataFrame({
        "all loans": df.groupby(year).size(),
        "matured+resolved": m.groupby(m.issued.dt.year).size().map("{:,}".format),
        "default rate": m.groupby(m.issued.dt.year).default.mean().map(lambda x: f"{x:.1%}"),
        "share 60-month": m.groupby(m.issued.dt.year).months.apply(lambda s: f"{(s == 60).mean():.0%}"),
    }).fillna("")
    print("\nBy issue year:")
    print(t.to_string())


if __name__ == "__main__":
    main()