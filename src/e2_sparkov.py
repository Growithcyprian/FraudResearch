r"""E2 on Sparkov: transfer across time, 2019 <-> 2020.

Same design as e2_time.py (European data):
  - transfer model: trained on the first 70% of the source year,
    threshold chosen on the next 10% of the source year;
  - in-period model: trained on the first 70% of the target year,
    threshold chosen on the next 10% of the target year;
  - both are scored on the SAME rows: the last 20% of the target year.

Features are built from each transaction alone (no card history), so
nothing from the future can leak into a row: amount, spending category,
hour, day of week, customer age and gender, city population, and the
distance between customer and merchant.

Results are appended to results/e2_sparkov_runs.csv after every run, so if
the window closes you can run the same command again and it continues.

Run from the project folder:
    python src\e2_sparkov.py --seeds 0
    python src\e2_sparkov.py --seeds 1 2 3 4
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from e2_time import MODELS, STRATEGIES, best_threshold, fit

FILES = ["data/sparkov/fraudTrain.csv", "data/sparkov/fraudTest.csv"]
OUT = "results/e2_sparkov_runs.csv"
TARGET = "is_fraud"
COLS = ["trans_date_trans_time", "category", "amt", "gender", "lat", "long",
        "city_pop", "dob", "merch_lat", "merch_long", TARGET]


def load():
    df = pd.concat([pd.read_csv(f, usecols=COLS) for f in FILES], ignore_index=True)
    t = pd.to_datetime(df.trans_date_trans_time)
    dob = pd.to_datetime(df.dob)
    out = pd.DataFrame({
        "log_amt": np.log1p(df.amt),
        "hour": t.dt.hour,
        "weekday": t.dt.day_of_week,
        "age": (t - dob).dt.days / 365.25,
        "male": (df.gender == "M").astype(int),
        "log_city_pop": np.log1p(df.city_pop),
        # straight-line distance in km (good enough at this scale)
        "distance_km": 111.0 * np.hypot(
            df.lat - df.merch_lat,
            (df.long - df.merch_long) * np.cos(np.radians(df.lat))),
    })
    cats = pd.get_dummies(df.category, prefix="cat", dtype=int)
    out = pd.concat([out, cats], axis=1)
    out["time"] = t
    out[TARGET] = df[TARGET].to_numpy()
    out = out.sort_values("time", kind="stable").reset_index(drop=True)
    features = [c for c in out.columns if c not in ("time", TARGET)]
    return out, features


def time_split(df):
    n = len(df)
    a, b = int(n * 0.70), int(n * 0.80)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def score(pipe, val, test, features):
    thr = best_threshold(val[TARGET], pipe.predict_proba(val[features])[:, 1])
    s = pipe.predict_proba(test[features])[:, 1]
    y = test[TARGET].to_numpy()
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES)
    args = ap.parse_args()

    df, features = load()
    years = {"2019": df[df.time.dt.year == 2019], "2020": df[df.time.dt.year == 2020]}
    splits = {k: time_split(v) for k, v in years.items()}
    print(f"{len(features)} features")
    for k, (tr, va, te) in splits.items():
        print(f"{k}: train {len(tr):,} ({tr[TARGET].sum():,} frauds), "
              f"val {len(va):,} ({va[TARGET].sum()}), "
              f"test {len(te):,} ({te[TARGET].sum()})")

    done = set()
    if os.path.exists(OUT):
        old = pd.read_csv(OUT, dtype={"source": str, "target": str})
        done = set(zip(old.source, old.target, old.model, old.strategy, old.seed))

    directions = [("2019", "2020"), ("2020", "2019"),   # transfer
                  ("2019", "2019"), ("2020", "2020")]   # in-period
    for seed in args.seeds:
        for model in args.models:
            for strat in args.strategies:
                for src, tgt in directions:
                    if (src, tgt, model, strat, seed) in done:
                        continue
                    t0 = time.time()
                    s_tr, s_va, _ = splits[src]
                    test = splits[tgt][2]
                    pipe = fit(model, strat, seed, s_tr[features], s_tr[TARGET])
                    row = {"source": src, "target": tgt, "model": model,
                           "strategy": strat, "seed": seed,
                           **score(pipe, s_va, test, features),
                           "seconds": round(time.time() - t0, 1)}
                    pd.DataFrame([row]).to_csv(OUT, mode="a", index=False,
                                               header=not os.path.exists(OUT))
                    kind = "in-period" if src == tgt else "transfer "
                    print(f"seed {seed} {model:<5}{strat:<8}{kind} {src}->{tgt}  "
                          f"PR-AUC {row['pr_auc']:.3f}  ({row['seconds']}s)",
                          flush=True)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
    