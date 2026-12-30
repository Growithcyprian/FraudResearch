r"""E3 (credit pair): transfer between Lending Club and Home Credit, both directions.

Data
  Lending Club: matured loans with a final outcome (36-month loans issued up
                to 2015, 60-month loans up to 2013); split by issue date:
                earliest 70% train, next 10% validation, last 20% test.
  Home Credit:  cash loans from application_train.csv (revolving loans are
                left out, as Lending Club has none). The file has no dates and
                one row per applicant, so it is split at random (stratified,
                fixed seed 0) into 70/10/20.

Harmonised features (Table 4), unit-free so that currency does not matter:
  loan amount / annual income; instalment / monthly income;
  implied term = loan amount / instalment (computed the same way in both);
  employment length in years; owns home (own or mortgage / owns realty).

Every model is fitted once per training set and scored on its own test set
(in-domain) and the other dataset's test set (cross-dataset); the threshold
comes from the SOURCE validation rows. A "full" fit per dataset uses all its
own application-time features and is scored in-domain only.

Results are appended to results/e3_credit_runs.csv after every fit, so if
the window closes you can run the same command again and it continues.

Run from the project folder:
    python src\e3_credit.py --seeds 0
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from e2_more import BAD, GOOD, LC_COLS, add_missing_flags, filled, num, score
from e2_time import MODELS, STRATEGIES, fit

OUT = "results/e3_credit_runs.csv"
TARGET = "y"
HARMONISED = ["loan_to_income", "instalment_to_income", "implied_term",
              "emp_years", "owns_home"]


def load_lendingclub():
    parts = []
    for chunk in pd.read_csv("data/lendingclub/accepted_2007_to_2018Q4.csv.gz",
                             usecols=LC_COLS, low_memory=False, chunksize=200_000):
        chunk = chunk.dropna(subset=["issue_d"])
        issued = pd.to_datetime(chunk.issue_d, format="%b-%Y")
        months = chunk.term.str.extract(r"(\d+)", expand=False).astype(int)
        matured = (issued.dt.year * 12 + issued.dt.month + months) <= 2018 * 12 + 12
        keep = matured & chunk.loan_status.isin(BAD | GOOD)
        parts.append(chunk[keep].assign(issued=issued[keep], months=months[keep]))
    df = pd.concat(parts, ignore_index=True).sort_values("issued", kind="stable")
    df = df.reset_index(drop=True)

    income = num(df.annual_inc)
    amount, inst = num(df.loan_amnt), num(df.installment)
    grades = {g: i for i, g in enumerate("ABCDEFG")}
    out = pd.DataFrame({
        # harmonised
        "loan_to_income": amount / income.where(income > 0),
        "instalment_to_income": inst / (income.where(income > 0) / 12),
        "implied_term": amount / inst.where(inst > 0),
        "emp_years": num(df.emp_length.str.replace("< 1", "0")
                         .str.extract(r"(\d+)", expand=False)),
        "owns_home": df.home_ownership.isin(["OWN", "MORTGAGE"]).astype(float),
        # Lending Club only (full)
        "term_months": df.months.astype(float),
        "int_rate": num(df.int_rate), "grade": df.grade.map(grades),
        "sub_grade": df.sub_grade.str[0].map(grades) * 5 + num(df.sub_grade.str[1]),
        "log_income": np.log1p(income), "log_amount": np.log1p(amount),
        "dti": num(df.dti), "delinq_2yrs": num(df.delinq_2yrs),
        "fico": (num(df.fico_range_low) + num(df.fico_range_high)) / 2,
        "inq_last_6mths": num(df.inq_last_6mths), "open_acc": num(df.open_acc),
        "pub_rec": num(df.pub_rec), "log_revol_bal": np.log1p(num(df.revol_bal)),
        "revol_util": num(df.revol_util), "total_acc": num(df.total_acc),
        "mort_acc": num(df.mort_acc), "pub_rec_bankruptcies": num(df.pub_rec_bankruptcies),
        "credit_years": (df.issued - pd.to_datetime(df.earliest_cr_line, format="%b-%Y",
                                                    errors="coerce")).dt.days / 365.25,
    })
    out = pd.concat([out, pd.get_dummies(df[["verification_status", "purpose"]],
                                         dtype=float)], axis=1)
    out[TARGET] = df.loan_status.isin(BAD).astype(int).to_numpy()
    n = len(out)
    a, b = int(n * 0.70), int(n * 0.80)
    return out, (np.arange(n) < a), ((np.arange(n) >= a) & (np.arange(n) < b)), (np.arange(n) >= b)


def load_homecredit():
    df = pd.read_csv("data/homecredit/application_train.csv")
    df = df[df.NAME_CONTRACT_TYPE == "Cash loans"].reset_index(drop=True)
    income = df.AMT_INCOME_TOTAL.where(df.AMT_INCOME_TOTAL > 0)
    annuity = df.AMT_ANNUITY.where(df.AMT_ANNUITY > 0)
    days_emp = df.DAYS_EMPLOYED.where(df.DAYS_EMPLOYED != 365243)   # sentinel = not employed
    out = pd.DataFrame({
        "loan_to_income": df.AMT_CREDIT / income,
        "instalment_to_income": df.AMT_ANNUITY / (income / 12),
        "implied_term": df.AMT_CREDIT / annuity,
        "emp_years": (-days_emp / 365).clip(lower=0),
        "owns_home": (df.FLAG_OWN_REALTY == "Y").astype(float),
    })
    skip = {"SK_ID_CURR", "TARGET", "DAYS_EMPLOYED"}
    numeric = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    extra = df[numeric].copy()
    extra["DAYS_EMPLOYED_CLEAN"] = days_emp
    cats = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    cats = [c for c in cats if c != "NAME_CONTRACT_TYPE" and df[c].nunique() <= 20]
    out = pd.concat([out, extra, pd.get_dummies(df[cats], prefix=cats, dtype=float)], axis=1)
    out[TARGET] = df.TARGET.to_numpy()
    idx = np.arange(len(out))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=out[TARGET], random_state=0)
    va, te = train_test_split(rest, test_size=2 / 3, stratify=out[TARGET].iloc[rest],
                              random_state=0)
    mask = lambda ix: np.isin(idx, ix)
    return out, mask(tr), mask(va), mask(te)


def prepare(loader):
    out, tr, va, te = loader()
    out = add_missing_flags(out).astype("float32")
    out[TARGET] = out[TARGET].astype(int)
    return out[tr], out[va], out[te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = ap.parse_args()

    splits = {"lendingclub": prepare(load_lendingclub), "homecredit": prepare(load_homecredit)}
    harm = HARMONISED + [f"{c}_missing" for c in HARMONISED]
    for k, parts in splits.items():           # same flag columns in both datasets
        for p in parts:
            for c in HARMONISED:
                if f"{c}_missing" not in p:
                    p[f"{c}_missing"] = np.float32(0)
    full = {k: [c for c in v[0].columns if c != TARGET] for k, v in splits.items()}
    for k, (tr, va, te) in splits.items():
        print(f"{k}: train {len(tr):,} ({int(tr[TARGET].sum()):,} defaults, "
              f"{tr[TARGET].mean():.1%}), val {len(va):,}, test {len(te):,} "
              f"({int(te[TARGET].sum()):,}); {len(harm)} harmonised / {len(full[k])} full features")

    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        done = set(zip(old.source, old.features, old.model, old.strategy, old.seed))

    for seed in args.seeds:
        for model in args.models:
            for strat in args.strategies:
                for src in ["lendingclub", "homecredit"]:
                    other = "homecredit" if src == "lendingclub" else "lendingclub"
                    for feat_set, feats in [("harmonised", harm), ("full", full[src])]:
                        if (src, feat_set, model, strat, seed) in done:
                            continue
                        t0 = time.time()
                        tr, va, te = splits[src]
                        targets = [(src, te)] + ([(other, splits[other][2])]
                                                 if feat_set == "harmonised" else [])
                        X = filled(tr, va, *[t for _, t in targets], features=feats)
                        pipe = fit(model, strat, seed, X[0], tr[TARGET])
                        s_val = pipe.predict_proba(X[1])[:, 1]
                        rows = [{"source": src, "target": tgt, "features": feat_set,
                                 "model": model, "strategy": strat, "seed": seed,
                                 **score(va[TARGET], s_val, test[TARGET].to_numpy(),
                                         pipe.predict_proba(X_te)[:, 1])}
                                for (tgt, test), X_te in zip(targets, X[2:])]
                        secs = round(time.time() - t0, 1)
                        for r in rows:
                            r["seconds"] = secs
                        pd.DataFrame(rows).to_csv(OUT, mode="a", index=False,
                                                  header=not os.path.exists(OUT))
                        print(f"seed {seed} {model:<5}{strat:<8}{feat_set:<11}{src:<12} -> "
                              + "  ".join(f"{r['target']} {r['pr_auc']:.3f}" for r in rows)
                              + f"  ({secs}s)", flush=True)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()