r"""E2 on IEEE-CIS and Lending Club: transfer across time.

Same design as e2_time.py and e2_sparkov.py:
  - transfer model: trained on the first 70% of the source period,
    threshold chosen on the next 10% of the source period;
  - in-period model: trained on the first 70% of the target period,
    threshold chosen on the next 10% of the target period;
  - both are scored on the SAME rows: the last 20% of the target period.

Periods
  IEEE-CIS:     first and second half of the 182 days (equal row counts).
  Lending Club: loans issued 2007-2013 ("early") and 2014-2015 ("late");
                matured 36-month loans with a final outcome only.

Missing values: a 0/1 "was missing" column is added for every feature that
has gaps, and the gaps are filled with the median of the TRAINING rows of
each run, so nothing from validation or test rows is used.

Results are appended to results/e2_<dataset>_runs.csv after every run, so
if the window closes you can run the same command again and it continues.

Run from the project folder:
    python src\e2_more.py --dataset ieee --seeds 0
    python src\e2_more.py --dataset lendingclub --seeds 0
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from e2_time import MODELS, STRATEGIES, best_threshold, fit

TARGET = "y"
PERIODS = {"ieee": ("first", "second"), "lendingclub": ("early", "late")}


# ---------- IEEE-CIS ----------
def load_ieee():
    path = "data/ieee/train_transaction.csv"
    cols = [c for c in pd.read_csv(path, nrows=0).columns if not c.startswith("V")]
    df = pd.read_csv(path, usecols=cols)
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    out = pd.DataFrame({
        "log_amt": np.log1p(df.TransactionAmt),
        "hour": (df.TransactionDT // 3600) % 24,
        "weekday": (df.TransactionDT // 86400) % 7,
    })
    numeric = [c for c in cols if c.startswith(("card", "addr", "dist", "C", "D"))
               and c not in ("card4", "card6") and pd.api.types.is_numeric_dtype(df[c])]
    out[numeric] = df[numeric]
    for c in [f"M{i}" for i in range(1, 10) if i != 4]:          # T / F / missing
        out[c] = df[c].map({"T": 1.0, "F": 0.0})
    for c in ["P_emaildomain", "R_emaildomain"]:                  # fixed alphabetical codes
        codes = df[c].astype("category").cat.codes.astype(float)
        out[c] = codes.where(codes >= 0)
    dummies = pd.get_dummies(df[["ProductCD", "card4", "card6", "M4"]],
                             dtype=float, dummy_na=False)
    out = pd.concat([out, dummies], axis=1)
    out[TARGET] = df.isFraud.to_numpy()
    half = len(df) // 2
    period = np.where(np.arange(len(df)) < half, "first", "second")
    return out, period


# ---------- Lending Club ----------
LC_COLS = ["issue_d", "term", "loan_status", "loan_amnt", "int_rate", "installment",
           "grade", "sub_grade", "emp_length", "home_ownership", "annual_inc",
           "verification_status", "purpose", "dti", "delinq_2yrs", "earliest_cr_line",
           "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec",
           "revol_bal", "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
           "application_type"]
BAD = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
GOOD = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}


def num(s):
    return pd.to_numeric(s.astype(str).str.rstrip("%").str.strip(), errors="coerce")


def load_lendingclub():
    parts = []
    # read in chunks and keep only the loans we use, to save memory
    for chunk in pd.read_csv("data/lendingclub/accepted_2007_to_2018Q4.csv.gz",
                             usecols=LC_COLS, low_memory=False, chunksize=200_000):
        chunk = chunk.dropna(subset=["issue_d"])
        issued = pd.to_datetime(chunk.issue_d, format="%b-%Y")
        months = chunk.term.str.extract(r"(\d+)", expand=False).astype(int)
        keep = ((months == 36) & chunk.loan_status.isin(BAD | GOOD)
                & (issued.dt.year <= 2015))              # 36-month loans matured by 2018
        parts.append(chunk[keep].assign(issued=issued[keep]))
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("issued", kind="stable").reset_index(drop=True)

    grades = {g: i for i, g in enumerate("ABCDEFG")}
    out = pd.DataFrame({
        "loan_amnt": num(df.loan_amnt),
        "int_rate": num(df.int_rate),
        "installment": num(df.installment),
        "grade": df.grade.map(grades),
        "sub_grade": df.sub_grade.str[0].map(grades) * 5 + num(df.sub_grade.str[1]),
        "emp_years": num(df.emp_length.str.replace("< 1", "0").str.extract(r"(\d+)", expand=False)),
        "log_income": np.log1p(num(df.annual_inc)),
        "dti": num(df.dti),
        "delinq_2yrs": num(df.delinq_2yrs),
        "credit_years": (df.issued - pd.to_datetime(df.earliest_cr_line, format="%b-%Y",
                                                    errors="coerce")).dt.days / 365.25,
        "fico": (num(df.fico_range_low) + num(df.fico_range_high)) / 2,
        "inq_last_6mths": num(df.inq_last_6mths),
        "open_acc": num(df.open_acc),
        "pub_rec": num(df.pub_rec),
        "log_revol_bal": np.log1p(num(df.revol_bal)),
        "revol_util": num(df.revol_util),
        "total_acc": num(df.total_acc),
        "mort_acc": num(df.mort_acc),
        "pub_rec_bankruptcies": num(df.pub_rec_bankruptcies),
        "joint": (df.application_type.astype(str).str.lower().str.startswith("joint")).astype(float),
    })
    dummies = pd.get_dummies(df[["home_ownership", "verification_status", "purpose"]],
                             dtype=float)
    out = pd.concat([out, dummies], axis=1)
    out[TARGET] = df.loan_status.isin(BAD).astype(int).to_numpy()
    period = np.where(df.issued.dt.year <= 2013, "early", "late")
    return out, period


# ---------- shared ----------
def add_missing_flags(out):
    feats = [c for c in out.columns if c != TARGET]
    gaps = [c for c in feats if out[c].isna().any()]
    flags = out[gaps].isna().astype(float).add_suffix("_missing")
    return pd.concat([out, flags], axis=1)


def time_split(df):
    n = len(df)
    a, b = int(n * 0.70), int(n * 0.80)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def load_splits(dataset):
    """Return (splits by period, feature list, label column)."""
    out, period = load_ieee() if dataset == "ieee" else load_lendingclub()
    out = add_missing_flags(out).astype("float32")
    out[TARGET] = out[TARGET].astype(int)
    features = [c for c in out.columns if c != TARGET]
    splits = {p: time_split(out[period == p]) for p in PERIODS[dataset]}
    return splits, features, TARGET


def filled(train, *others, features):
    """Fill gaps with the training rows' medians (0 if a column is empty there)."""
    med = train[features].median().fillna(0)
    return [d[features].fillna(med) for d in (train, *others)]


def score(y_val, s_val, y, s):
    thr = best_threshold(y_val, s_val)
    pred = (s >= thr).astype(int)
    return {
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(PERIODS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = ap.parse_args()
    out_file = f"results/e2_{args.dataset}_runs.csv"

    splits, features, target = load_splits(args.dataset)
    print(f"{len(features)} features")
    for k, (tr, va, te) in splits.items():
        print(f"{k}: train {len(tr):,} ({int(tr[target].sum()):,} positives), "
              f"val {len(va):,} ({int(va[target].sum()):,}), "
              f"test {len(te):,} ({int(te[target].sum()):,})")

    done = set()
    if os.path.exists(out_file):
        old = pd.read_csv(out_file)
        done = set(zip(old.source, old.target, old.model, old.strategy, old.seed))

    early, late = PERIODS[args.dataset]
    directions = [(early, late), (late, early), (early, early), (late, late)]
    for seed in args.seeds:
        for model in args.models:
            for strat in args.strategies:
                for src, tgt in directions:
                    if (src, tgt, model, strat, seed) in done:
                        continue
                    t0 = time.time()
                    s_tr, s_va, _ = splits[src]
                    test = splits[tgt][2]
                    X_tr, X_va, X_te = filled(s_tr, s_va, test, features=features)
                    pipe = fit(model, strat, seed, X_tr, s_tr[target])
                    row = {"source": src, "target": tgt, "model": model,
                           "strategy": strat, "seed": seed,
                           **score(s_va[target], pipe.predict_proba(X_va)[:, 1],
                                   test[target].to_numpy(), pipe.predict_proba(X_te)[:, 1]),
                           "seconds": round(time.time() - t0, 1)}
                    pd.DataFrame([row]).to_csv(out_file, mode="a", index=False,
                                               header=not os.path.exists(out_file))
                    kind = "in-period" if src == tgt else "transfer "
                    print(f"seed {seed} {model:<5}{strat:<8}{kind} {src}->{tgt}  "
                          f"PR-AUC {row['pr_auc']:.3f}  ({row['seconds']}s)",
                          flush=True)
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()