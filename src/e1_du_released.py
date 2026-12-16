r"""Du et al. [7]: run the released evaluation as written, then score the same
model on the real (not oversampled) test set.

Run from the project folder:
    python src\e1_du_released.py
Writes results\e1_du_released.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, matthews_corrcoef,
)
from sklearn.model_selection import train_test_split

from e1_conditions import PATH
from e1_neural import DuAELightGBM

OUT = "results/e1_du_released.csv"


def prepare(df):
    df = df.copy()
    df["Time"] = df["Time"] / 3600 % 24
    df["Amount"] = np.log(df["Amount"] + 1)
    return df.drop(columns="Class").to_numpy(np.float32), df["Class"].to_numpy()


def scores_at(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "mcc": matthews_corrcoef(y, pred),
            "tpr": tp / (tp + fn), "tnr": tn / (tn + fp)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    os.makedirs("results", exist_ok=True)

    raw = pd.read_csv(PATH)
    train, test = train_test_split(raw, train_size=0.8, random_state=0)
    train, val = train_test_split(train, train_size=0.8, random_state=0)
    Xtr, ytr = prepare(train)
    Xva, yva = prepare(val)
    Xte, yte = prepare(test)
    Xte_res, yte_res = SMOTE(random_state=2).fit_resample(Xte, yte)
    print(f"Real test set: {len(yte):,} rows, {yte.sum()} frauds | "
          f"oversampled test set: {len(yte_res):,} rows, {yte_res.sum():,} frauds")

    for seed in args.seeds:
        model = DuAELightGBM(seed=seed).fit(Xtr, ytr)
        pva = model.predict_proba(Xva)[:, 1]
        grid = np.round(np.arange(0.05, 1.0, 0.05), 2)
        t = float(grid[np.argmax([matthews_corrcoef(yva, (pva >= g).astype(int)) for g in grid])])

        rows = []
        for name, X, y in [("as released (oversampled test)", Xte_res, yte_res),
                           ("real test set", Xte, yte)]:
            p = model.predict_proba(X)[:, 1]
            for thr in sorted({t, 0.35}):
                r = {"seed": seed, "test_set": name, "threshold": thr,
                     "pr_auc": average_precision_score(y, p)}
                r.update(scores_at(y, p, thr))
                rows.append(r)
        out = pd.DataFrame(rows)
        out.to_csv(OUT, mode="a", index=False, header=not os.path.exists(OUT))
        print(f"\nseed {seed}: threshold chosen on validation = {t}")
        print(out.drop(columns="seed").round(4).to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()